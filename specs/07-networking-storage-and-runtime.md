# 07. Networking, Storage, and Runtime

## Networking scope

The active networking scope is authoritative multiplayer on a **single-node server**. Distributed multi-node clustering is deferred as a future research direction.

## World ownership and the no-shared-mutex rule

`VoxelWorld` is owned by exactly one thread — the **game thread**. There is no `Arc<RwLock<VoxelWorld>>` and no `Arc<Mutex<VoxelWorld>>` anywhere in the architecture. This is a hard rule (see `CLAUDE.md`).

Other consumers (render, audio, script, network, IO) obtain world state through typed channels:

- **Render thread** receives a `RenderSnapshot` per frame: dirty chunk handles + camera state. The snapshot uses copy-on-write of just the chunks that changed; unchanged chunks are referenced by handle, not cloned.
- **Audio thread** receives an `AudioSnapshot` per audio tick: nearby sound sources + listener position + medium classification.
- **Script thread pool** receives per-processor `ScriptInputFrame`s describing the API call results the processor needs (sensor readings, mailbox messages); writes back via a single command queue drained on the game thread.
- **Network thread pool** receives `BroadcastBatch` — per-client outgoing packet bundles — and forwards `ClientPacketBatch` back through a flume channel.
- **IO thread pool** receives `PersistencePacket` (dirty chunks + event log entries) for batched redb writes.

All snapshots are immutable from the consumer's point of view. The game thread holds the only mutable handle to `VoxelWorld` and applies all writes itself. This eliminates the lock-contention failure mode that ruled out global RwLock.

## Server modes

The client binary contains a complete embedded server, enabling three runtime modes. None of them share `VoxelWorld` through a lock:

```rust
pub enum ServerMode {
    /// Singleplayer: the embedded server's game thread owns `VoxelWorld`.
    /// The client's render/audio/script/network workers consume snapshots.
    Singleplayer { server: EmbeddedServer },

    /// Host: same as Singleplayer, plus a quinn listener accepting remote clients.
    Host { server: EmbeddedServer, listener: quinn::Endpoint },

    /// Pure client: connects to a remote server. No local world.
    Client { endpoint: quinn::Endpoint },
}
```

**Singleplayer**: the local client is just one of the `EmbeddedServer`'s consumers. Render/audio/script use snapshot channels, exactly as a remote client would — except the channel is in-process and zero-copy where possible.

**Host** (LAN-style): the player clicks "Invite Friends" → `Singleplayer` seamlessly upgrades to `Host`. The existing `EmbeddedServer` starts a quinn listener. Friends connect via QUIC. The local player keeps using the in-process snapshot path; remote players use QUIC. The world does not interrupt or reload.

```rust
impl EmbeddedServer {
    fn open_to_network(&mut self, port: u16) -> Result<SocketAddr, ServerError> {
        let endpoint = quinn::Endpoint::server(config, addr)?;
        let connections = self.spawn_accept_loop(endpoint.clone());
        self.network_router.attach_remote(connections);
        Ok(endpoint.local_addr()?)
    }
}
```

**Client**: pure remote connection to a dedicated server or another player's hosted game.

The `server/` crate exists separately only for headless dedicated server deployment (24/7 cloud servers, no rendering/audio/egui).

## Protocol definition

`cosmos-net` defines two packet enums serialised with bitcode.

### Client → Server

```
ClientPacket {
    Input,
    PlaceVoxel,
    RemoveVoxel,
    ChatSend { content: String },
    ScriptSave {
        id: ScriptId,
        pos: WorldPos,
        editor_buffer: String,
        program: ScriptProgram,
    },
    ScriptRun { pos: WorldPos },
    ScriptStop { pos: WorldPos },
    VoiceFrame { opus_data: Vec<u8> },
}
```

`ScriptSave` always carries an `editor_buffer` for player-facing editing and auditability, with the executable payload explicit in `program`. Python uses `ScriptProgram::Python { source_text }`. Wasm uses `ScriptProgram::Wasm { component_bytes }`. The server does not care which upstream language produced the Wasm component as long as it satisfies the processor WIT world (spec 08).

### Server → Client

```
ServerPacket {
    ChunkData(lz4-compressed),
    EntityUpdate,
    CreatureSpawn { def_id: u16, creature_id: u64, pos: WorldPos, variation: BodyVariation },
    CreatureDeath { creature_id: u64, drops: Vec<DropEntry> },
    CreatureUpdate {
        creature_id: u64,
        pos: WorldPos,
        rotation: Quat,
        part_health: [f32; BodyPart::COUNT],   // ordered by `BodyPart::iter()` — never an unordered Vec
    },
    VoxelChange,
    PlayerJoined / PlayerLeft,
    ChatBroadcast { sender_name: String, content: String },
    ScriptOutput { pos: WorldPos, text: String },
    ScriptError { pos: WorldPos, error: String },
    ScriptData {
        pos: WorldPos,
        chip: ComputeChip,
        running: bool,
        editor_buffer: String,
        program: ScriptProgram,
    },
    VoiceFrame { sender: PlayerId, opus_data: Vec<u8>, position_m: Vec3 },
    AchievementUnlock { achievement_id: String },
    TimeSync { server_tick: u64, server_unix_ms: u64 },
}
```

## Transport model

The project uses **Quinn** (QUIC) with three stream classes:

| Stream | Delivery | Use cases |
|---|---|---|
| 0: Reliable ordered | Guaranteed, in-order | Chat, voxel operations, script commands, achievements, time sync |
| 1: Reliable unordered | Guaranteed, any-order | Chunk data streaming |
| 2: Unreliable | Best-effort | Entity position updates, voice frames |

TLS certificates are generated at runtime using `rcgen` (self-signed). Player identity is enforced inside the encrypted tunnel via ed25519 challenge–response (spec 09).

### Per-tick packet coalescing

Each server tick, all pending updates for a given client (chunk deltas, entity updates, voxel changes) are collected into a single frame message (`Vec<ServerPacket>`), bitcode-serialised as one unit, and sent as a single QUIC message. This eliminates per-packet syscall overhead and protocol header repetition. The client deserialises the frame and dispatches individual packets internally. Voice frames remain on their own unreliable stream (latency-sensitive, independent cadence).

## Prediction and authority

- **Client prediction**: the client runs at 60 Hz and predicts player movement locally for responsive feel.
- **Server authority**: the server runs at 20 Hz and is the single source of truth.
- **Correction**: when server state diverges from client prediction, the client applies rollback/replay recovery.
- **Interest management**: the server only sends chunk and entity updates relevant to each client's spatial region.

The codebase includes `PredictionHistory` with `PredictedInput`, `PredictedState`, and `rollback_to` support.

### Tick rate relationship

- Server authoritative tick: 20 Hz (50 ms interval).
- Client prediction tick: 60 Hz.
- Every 3 client prediction ticks correspond to 1 server tick.
- Server snapshots correct client drift.

## Multiplayer time and growth catch-up

The game world has a global tick counter `world_tick` owned by the server. Every connected client receives `TimeSync` packets at 1 Hz:

```
TimeSync { server_tick: u64, server_unix_ms: u64 }
```

The client maintains a smoothed offset between its predicted tick and the server tick; when the offset drifts beyond ±2 ticks, the prediction history is rewound and replayed. This keeps day/night, weather, and scripted events globally consistent.

**Catch-up on chunk reload**: when a chunk is loaded from disk after being offline for `N` ticks (player returned to a base after exploring), affected subsystems get a single fast-forward call rather than ticking N times:

- Agriculture: each `CropState` advances by `min(N, time_to_next_stage)` and accumulates light/water deficit averaged over the offline period (the cached environment summary is stored alongside the crop state).
- Vegetation growth: same as agriculture but on `TreeGrowthStage`.
- Power generators with stored fuel: integrate the fuel-burn equation analytically rather than tick by tick.

Subsystems that cannot be analytically fast-forwarded (active fire, fluid flow, creature behaviour) are simply paused while the chunk is unloaded and resume from their persisted state on reload.

## Server game loop

Driven by `tokio::time::interval(Duration::from_millis(50))` (not `thread::sleep`):

```
1. .tick().await — yield to tokio, allow network receive tasks to progress
2. Drain input channel (tokio::sync::mpsc::Receiver) into the game thread
3. Validate + apply inputs
4. Simulation step (rayon dispatch)
5. Physics step (rayon parallel VoxelBody integration)
6. Script execution (independent script thread pool)
7. Achievement detection
8. Build snapshots: render snapshot, audio snapshot, persistence packet, broadcast batch
9. Hand snapshots to consumer channels (overlap with next tick's input collection)
```

### Tick pipelining

Tick N-1's serialisation and network transmission overlap with tick N's simulation. Step 9 hands snapshots to consumer threads via flume channels and the game thread continues immediately to the next `interval.tick().await`. Snapshots use double buffering so the producer can start writing tick N+1 while consumers still hold tick N.

## Client world streaming

- Client requests chunks within view distance → server streams via QUIC reliable-unordered (lz4-compressed).
- Client decompresses and inserts into local `VoxelWorld`.
- Priority queue: closer chunks are sent first.

## Anti-cheat

Server-side validation:

- Speed, distance, and frequency caps.
- Resource validation.
- Anomaly statistics tracking.

Anti-cheat is reactive — there is no client-side enforcement that the server trusts. The server runs the same simulation either way and rejects any client packet that would violate physics or inventory accounting.

## Persistence

The storage crate (`cosmos-storage`) provides a redb-backed persistence layer.

### Storage tables

| Table | Key | Value | Purpose |
|---|---|---|---|
| `META_TABLE` | `b"schema_version"` | `u32` (LE) | Schema version of this database. Always written first. |
| `CHUNK_TABLE` | `[u8; 12]` (ChunkCoord) | `Vec<u8>` (zstd-compressed `ChunkData`) | World voxel persistence. |
| `SCRIPT_TABLE` | `[u8; 12]` (WorldPos) | `Vec<u8>` (bitcode `ScriptRecord`) | Script chip + editor buffer + executable program + optional compiled cache. |
| `CHAT_TABLE` | `u64` (timestamp) | `Vec<u8>` (bitcode `ChatRecord`) | Chat history. |
| `CREATURE_TABLE` | `u64` (creature id) | `Vec<u8>` (bitcode `CreatureState`) | Creature position, health, needs, behaviour state. |
| `EVENT_TABLE` | `u64` (sequence) | `Vec<u8>` (bitcode `WorldEvent`) | Append-only world event log for crash recovery. |
| `PLAYER_TABLE` | `[u8; 32]` (ed25519 public key) | `Vec<u8>` (bitcode `PlayerRecord`) | Position, inventory, stats, blueprints, tech progress, achievements. |

### ScriptRecord

```
ScriptRecord {
    chip: ComputeChip,
    editor_buffer: Vec<u8>,             // UTF-8 editable text shown in the in-game editor
    program: ScriptProgram,             // Python source or Wasm component bytes
    compiled_cache: Option<Vec<u8>>,
    running: bool,
}
```

### Save schema versioning

Every database is written with a `META_TABLE.schema_version` entry (`u32`). The current schema version is a constant in `cosmos-storage`, bumped whenever a stored type changes layout.

On open:

```
match db.read_schema_version() {
    Some(v) if v == CURRENT_VERSION => proceed,
    Some(v) if v < CURRENT_VERSION  => migrate_in_place(v, CURRENT_VERSION)?,
    Some(v) /* v > CURRENT */       => Err(SchemaTooNew { found: v, supported: CURRENT_VERSION }),
    None                            => Err(SchemaMissing),
}
```

Migration steps live in `cosmos-storage::migrations` as a sequence of named functions `migrate_v{N}_to_v{N+1}`. The migration runner walks the chain from `v` to `CURRENT_VERSION`, opening a write transaction per step. Unrecognised schema versions or migration failures abort startup with a typed `SchemaError` (no silent fallback, per `CLAUDE.md`'s fast-fail rule).

There is no schema-rollback path: once a save is upgraded, it is upgraded.

### Chunk persistence flow

The primary world state lives in memory (`VoxelWorld`). redb serves as a **checkpoint store**, not the runtime data source:

- During active play, all reads/writes go to the in-memory `VoxelWorld` — zero disk IO on the hot path.
- Dirty chunks are sent via `tokio::sync::mpsc` channel to a dedicated IO task.
- The IO task batch-receives and writes to redb inside `spawn_blocking` (redb is synchronous API).
- Batch strategy: every 5 seconds or 100 accumulated dirty chunks, whichever comes first.
- **RLE pre-pass**: before zstd compression, voxel material arrays are run-length encoded. Adjacent voxels overwhelmingly share the same material (solid rock, air, ocean); RLE exploits this spatial coherence so that uniform chunks compress to a handful of bytes. The RLE output is then fed to zstd for final compression. The same pre-pass is applied before lz4 for network transfer.

### Event sourcing

- `WorldEvent` entries are sent via channel to an IO pool task.
- The task appends to `EVENT_TABLE` inside `spawn_blocking`.
- Every 5 minutes: the game thread takes a lightweight snapshot (clone dirty chunk set + metadata) → handed to IO pool for async write.
- Crash recovery: load most recent snapshot + replay event log forward to the most recent persisted tick.

### Chat persistence

Ring buffer retention: keep most recent N messages (default 100 000). Oldest messages are pruned when the limit is exceeded. Server restart allows scrolling through chat history.

### Script persistence

- Written on player save together with the installed chip and editable buffer.
- Server restart: Python programs reload `ScriptProgram::Python` into RustPython; Wasm programs reload `ScriptProgram::Wasm` component bytes into Wasmtime, validate, and restore compiled cache when available.
- Script deletion (block destroyed) → remove from table.

### Player data

`PLAYER_TABLE` stores per-player:

- Position, rotation.
- Inventory.
- Stats (health, hunger, oxygen, body temperature in K, radiation dose in Sv).
- Blueprints.
- Technology tree progress.
- `achievements: FxHashSet<AchievementId>` — unlocked achievements.
- `achievement_progress: FxHashMap<AchievementId, u64>` — cumulative progress for counting-type achievements.

## Runtime decomposition

The active plan decomposes runtime execution into six execution resources:

### Game thread (main)

- Owns `VoxelWorld`.
- Runs fixed-tick simulation.
- Drives phase barriers / task graph / frame authority.
- Synchronous loop driven by `tokio::time::interval` from the IO runtime, not async itself.

### Simulation thread pool (rayon)

- Heat, fluid, granular, burning, signal, agriculture.
- Checkerboard grouping for parallel safety + local pipeline + NUMA-aware memory pools.

### Script thread pool (dedicated)

- Wasmtime Store/Instance execution and RustPython `Interpreter` execution, independent from simulation pool.
- Prevents long-running scripts from stealing physics/simulation budget.

### Render thread

- Reads committed world state via `RenderSnapshot` channel.
- Builds GPU command buffers, submits to wgpu.
- Communicates with game thread via flume channel (frame sync).

### IO thread pool (tokio runtime)

- Network IO (client↔server QUIC).
- Disk IO (redb via `spawn_blocking`).
- Chunk generation (rayon via `spawn_blocking` + oneshot bridge).
- Optional Wasm compilation / validation (`spawn_blocking`).
- Blueprint save/load (`tokio::fs`).

### Audio thread (kira internal)

- Game thread sends commands via `AudioManager` handle through a flume channel.

## Channel strategy

| Channel type | Use case | Context |
|---|---|---|
| **flume** | Game thread ↔ render/audio thread | Both sides synchronous; also used within rayon pipeline internals |
| **tokio::sync::mpsc / oneshot** | IO thread pool ↔ game thread | IO side is async |

## Async boundaries

| Operation | Mechanism | Thread |
|---|---|---|
| Chunk load from redb | `tokio::task::spawn_blocking` wrapping redb read | IO pool |
| Batch chunk generation | `rayon::spawn` + `tokio::sync::oneshot` bridge | rayon → IO pool |
| Server game loop | `tokio::time::interval(50ms)` driving tick | tokio |
| Client network receive | `quinn::RecvStream` (natively async) | IO pool |
| World event persistence | game thread → channel → IO task batch write | IO pool |
| Blueprint save/load | `tokio::fs` or `spawn_blocking` | IO pool |
| Script compilation / validation | `spawn_blocking` (Wasm build/validation may be slow) | IO pool |
| Chunk GPU upload | `queue.write_buffer` synchronous call (actually non-blocking) | Render thread |

## GPU async compute

All GPU work is built as independent `CommandEncoder` submissions:

- **Transfer submission**: chunk S64 data from staging ring buffer.
- **Compute submission**: ray march, shading, GI, denoise, etc.
- Both as independent `queue.submit()` calls, allowing driver-level overlapped execution.
- `device.poll(Maintain::Wait)` only after final composite + egui.

The architecture is prepared for future wgpu multi-queue support.

## Multi-core parallel workloads

| Workload | Parallel strategy |
|---|---|
| Simulation (heat/fluid/granular/burning) | Checkerboard spatial grouping; `rayon::par_iter` within groups, inter-group dependency ordering |
| Simulation stage pipeline | Chunks that finish heat can immediately enter phase change/fluid, no global barrier needed |
| Batch chunk generation | `rayon::par_iter` over pending coordinate list |
| S64 tree rebuild | `rayon::par_iter` over dirty chunks |
| Mass property computation | `rayon::par_iter` over VoxelBody chunks |
| Multi-VoxelBody integration | `rayon::par_iter` over all bodies (mechanically independent) |
| Script execution | Dedicated script thread pool, not shared with simulation workers; hosts both RustPython and Wasmtime workloads |
| Signal BFS propagation | `rayon::par_iter` over disconnected signal subgraphs |
| Server tick pipeline | Tick N simulation overlaps with tick N-1 serialisation/transmission |
| NUMA / memory locality | Contiguous chunk memory pools (Vec/slab + index table), spatially sorted, reducing cross-NUMA access on 96-192 core machines |

## Future: distributed architecture (deferred)

Distributed execution is explicitly deferred. If single-machine multi-threaded + NUMA + contiguous memory pools + GPU/IO pipelining proves insufficient at target scale, the following mechanisms may be evaluated:

- Hilbert curve spatial partitioning.
- Transparent chunk migration between nodes.
- Boundary proxy synchronisation.
- Gossip membership discovery.
- Cross-node physics authority transfer.

These are not current-phase commitments or acceptance criteria.
