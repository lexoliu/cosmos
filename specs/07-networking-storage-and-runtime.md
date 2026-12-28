# 07. Networking, Storage, and Runtime

## Networking scope

The active networking scope is authoritative multiplayer on a **single-node server**. Distributed multi-node clustering is deferred as a future research direction.

## World ownership and the no-shared-mutex rule

`VoxelWorld` is owned by exactly one thread — `cosmos-engine`'s **authoritative game thread**. There is no `Arc<RwLock<VoxelWorld>>` and no `Arc<Mutex<VoxelWorld>>` anywhere in the workspace (`AGENTS.md`), and client/server crates never maintain separate copies of the world loop.

Other consumers (render, audio, script workers, network IO, disk IO) obtain world state exclusively through bounded typed channels:

- **Render thread** receives a `RenderSnapshot` per frame: dirty chunk handles (`Arc` copy-on-write over `ChunkData` so unchanged chunks cost zero cloning), dynamic `VoxelBody` transforms, weather state, and camera pose.
- **Audio worker** receives an `AudioSnapshot` per audio tick: nearby sound sources + velocities + listener pose + pressure-based medium classification.
- **Script worker pool** receives immutable `ScriptInputFrame`s (sensor readings, radio/container snapshots) and returns side effects through a deterministic command buffer applied on the game thread.
- **Network IO tasks** receive per-client spatially filtered `OutboundNetBatch` bundles and push validated `ClientCommand`s into the game thread's bounded input channel.
- **Storage worker** receives `PersistenceBatch` payloads (dirty chunk snapshots + `WorldEvent` WAL records) executed inside `tokio::task::spawn_blocking`.

## Runtime modes (`ServerMode`)

`cosmos-engine` powers every runtime mode. The client binary embeds `cosmos-engine` directly, eliminating duplicated singleplayer/multiplayer simulation code:

```rust
pub enum ServerMode {
    /// Singleplayer: local cosmos-engine game thread owns VoxelWorld.
    /// Client render/audio/UI consume in-process flume snapshots directly.
    Singleplayer { engine: EngineHandle },

    /// Host: the exact same live EngineHandle, plus a quinn listener bound to
    /// 0.0.0.0 / [::] accepting remote peers over QUIC.
    Host { engine: EngineHandle, listener: quinn::Endpoint },

    /// Pure remote client: connects to a remote Host or dedicated cosmos-server.
    Client { endpoint: quinn::Endpoint },
}
```

**Singleplayer**: the local player is an in-process consumer of `EngineHandle` with zero socket or loopback serialization overhead, running the full 20 Hz authoritative simulation/physics tick and 60 Hz continuous `PlayerBody` prediction.

**Host** (in-place upgrade): clicking "Open to Network" attaches a `quinn::Endpoint` (`0.0.0.0:<port>`) to the running `EngineHandle` **in place** — no disk reload, no session wipe, and no `127.0.0.1` loopback self-connection. The local player stays on the in-process snapshot channel while remote peers stream over QUIC.

**Dedicated server** (`server/`): a thin headless binary wrapping `cosmos-engine` + `cosmos-net` + `cosmos-storage` without linking `cosmos-render`, `cosmos-audio`, or `egui`.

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
    Terrain { edits, spawned, moved, settled },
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

Protocol version 2 carries moving terrain over the reliable ordered voxel stream. A join or detachment sends each shape once with its id, full cells, centre of mass and motion. Subsequent ticks send poses. A landing retires the id together with the final grid writes. Client input is unchanged.

## Transport model (QUIC streams + RFC 9221 Datagrams)

The project uses **Quinn** (QUIC) mapped cleanly onto native QUIC primitives so chunk transfers, control events, and real-time voice/positions never head-of-line-block one another:

| Channel | QUIC Primitive | Delivery | Use cases |
|---|---|---|---|
| **Control & Events** | Single bidirectional stream (`Stream 0`) | Reliable, ordered | Handshake, chat, voxel edit commands, script commands, achievements, 1 Hz `TimeSync`, coalesced reliable tick events (`VoxelChange`, `Terrain`, `CreatureSpawn`, `CreatureDeath`) |
| **Chunk Streaming** | One server→client unidirectional stream **per chunk** | Reliable across stream, unordered between chunks | Distance-prioritised `ChunkData` payloads (RLE pre-pass + `lz4_flex`) |
| **Real-time State & Voice** | **RFC 9221 QUIC Unreliable Datagrams** | Unreliable, zero head-of-line blocking, MTU-sized | High-rate `EntityUpdate` / `CreatureUpdate` poses and 20 ms `VoiceFrame` Opus packets |

TLS 1.3 certificates are generated at runtime via `rcgen`. Player identity is verified inside the encrypted tunnel via Ed25519 challenge–response over `(challenge_nonce, timestamp_unix_ms)` with strict timestamp freshness checks and full 32-byte public-key authorization (spec 09).

### Frame safety & reliable event coalescing

- **Bounded frame headers**: stream frame readers enforce `MAX_PREAUTH_FRAME_BYTES` (4 KiB) prior to authentication and `MAX_STREAM_FRAME_BYTES` (4 MiB) after authentication **before** allocating buffers. Malformed packets, unexpected handshake messages, or duplicate session claims close the offending connection with a typed transport error — client input can **never** trigger a `panic!` or unbounded allocation on the server.
- **Control-stream coalescing**: per server tick, only reliable ordered events for a client (`VoxelChange`, `ChatBroadcast`, `ScriptOutput`, `TimeSync`) coalesce into one `ControlFrame` on Stream 0. Chunk streams and unreliable datagrams remain completely independent so a large chunk burst never stalls movement updates or voice.

## Prediction and authority

- **Client prediction**: the client runs at 60 Hz and predicts player movement locally for responsive feel.
- **Server authority**: the server runs at 20 Hz and is the single source of truth.
- **Correction**: when server state diverges from client prediction, the client applies rollback/replay recovery.
- **Interest management**: the server only sends chunk and entity updates relevant to each client's spatial region.

The client, replay and server resolve each cardinal input against the same resident terrain in `cosmos-engine`. A walking step needs foot and head clearance and a floor, or enough liquid to swim. A bank or drop can change footing by one metre along the dominant radial axis. Clear the head over both sides of a bank before climbing. Vertical strokes stay in liquid. Blocked inputs still consume a tick and receive the unchanged authoritative position. The wire input remains a tick and a direction.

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

## Authoritative game loop (`cosmos-engine`)

`cosmos-engine` runs a dedicated synchronous **game thread** paced at 50 ms (20 Hz) via a monotonic tick deadline, bridged to async Tokio network/disk workers through bounded channels:

```
1. Wait until next 50 ms monotonic tick deadline
2. Drain bounded client/local command channel into the game thread
3. Validate reach, speed, inventory, and permissions + apply authoritative inputs
4. Simulation step (rayon checkerboard Morton dispatch via cosmos-simulate)
5. Physics step (rayon 60 Hz 3-substep VoxelBody + PlayerBody integration via cosmos-physics)
6. Script step (dispatch ScriptInputFrames to dedicated script pool, apply deterministic effects)
7. Industry & achievement step (signals, power, logistics, machines, agriculture)
8. Build immutable snapshots: CoW RenderSnapshot, AudioSnapshot, PersistenceBatch, per-client spatially filtered OutboundNetBatch
9. Non-blocking send to consumer channels (overlapping serialization/network/render with tick N+1)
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
| `META_TABLE` | `&str` (`"schema_version"`, `"world_tick"`, `"next_chat_seq"`, `"next_event_seq"`, `"last_falling_id"`) | `[u8; 8]` (LE `u32`/`u64`) | Database schema version and monotonic global counters. Written atomically with checkpoints. |
| `CHUNK_TABLE` | `[u8; 12]` (`ChunkCoord`: 3 × `i32` LE) | `Vec<u8>` (RLE + `zstd`-compressed `ChunkRecord`) | `ChunkData`, `ChunkExtData`, `latent_heat_j`, `ChunkBlockEntities`, and `ChunkAgriData`. |
| `PLACED_VOXEL_TABLE` | `[u8; 24]` (world position) | Presence flag | Player-placed cells on the static grid. |
| `FALLING_TABLE` | `u64` (body id) | bitcode `FallingBody` | Local cells with full voxel state, latent heat and placement, source origin, centre of mass, previous and current position, and velocity. |
| `SCRIPT_TABLE` | `[u8; 24]` (`WorldPos`: 3 × `i64` LE) | `Vec<u8>` (bitcode `ScriptRecord`) | Installed `ComputeChip`, UTF-8 `editor_buffer`, executable `ScriptProgram` (`Python` source or `Wasm` component bytes), and `running` state. |
| `CHAT_TABLE` | `u64` (monotonic sequence ID from `next_chat_seq`) | `Vec<u8>` (bitcode `ChatRecord`) | Chat history (carrying `unix_ms`, sender pubkey, text); concurrent messages in the same millisecond never collide. |
| `CREATURE_TABLE` | `u64` (`creature_id`) | `Vec<u8>` (bitcode `CreatureState`) | Frozen/persisted multi-voxel creature pose, body-part health, needs, and behaviour state. |
| `EVENT_TABLE` | `u64` (monotonic sequence ID from `next_event_seq`) | `Vec<u8>` (bitcode `WorldEvent`) | Append-only write-ahead world event log replayed after unclean shutdown. |
| `PLAYER_TABLE` | `[u8; 32]` (full Ed25519 public key) | `Vec<u8>` (bitcode `PlayerRecord`) | Pose, inventory, 5-slot equipment, SI `f32` survival stats, blueprints, tech progress, and achievements. |

### ScriptRecord

```
ScriptRecord {
    chip: ComputeChip,
    editor_buffer: Vec<u8>,             // UTF-8 editable text shown in the in-game editor
    program: ScriptProgram,             // Python source or validated Wasm component bytes (never native machine code)
    running: bool,
}
```

Native Wasmtime AOT artifacts are **never** stored inside `world.redb` or exported save archives (see spec 08).

### Save schema versioning

Version 4 checkpoints the world tick, dirty chunks, placement flags, moving bodies and last assigned body id in a single transaction. Migration from version 3 creates an empty motion table and starts the id counter at zero. An invalid record is a load error.

Every database carries `META_TABLE["schema_version"]` (`u32`), bumped whenever a persisted layout changes.

On open:

```
match db.read_schema_version() {
    Some(v) if v == CURRENT_VERSION => proceed,
    Some(v) if v < CURRENT_VERSION  => migrate_in_place(v, CURRENT_VERSION)?,
    Some(v) /* v > CURRENT */       => Err(SchemaError::TooNew { found: v, supported: CURRENT_VERSION }),
    None                            => Err(SchemaError::Missing),
}
```

Migration steps live in `cosmos_storage::migrations` as `migrate_v{N}_to_v{N+1}`, advancing inside one `redb` write transaction per version step. Unrecognised versions or failed migrations fail fast with a typed `SchemaError` (`AGENTS.md`).

There is no schema-rollback path: once a save is upgraded, it is upgraded.

### Chunk persistence flow

The primary world state lives in memory (`VoxelWorld`). redb serves as a **checkpoint store**, not the runtime data source:

- During active play, all reads/writes go to the in-memory `VoxelWorld` — zero disk IO on the hot path.
- The storage batch shares immutable resident snapshots and packed snapshots of unloaded edits. The latter store material, fluid, temperature and pressure runs plus sparse latent heat and block entities. Only the current version of a coordinate enters a checkpoint. If the writer is busy, keep pending changes until it accepts them.
- A lookup, including an edit ahead of the streamer, restores a packed chunk into pooled arrays. Checksum input uses the same coordinate order and physical fields regardless of residency.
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

### Game thread (`cosmos-engine`)

- Owns `VoxelWorld` and `BodyRegistry`.
- Runs deterministic 20 Hz fixed-tick authority loop.
- Synchronous dedicated thread communicating with async IO and client presentation solely through bounded channels.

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
