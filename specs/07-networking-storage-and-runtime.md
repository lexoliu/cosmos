# 07. Networking, Storage, and Runtime

## Networking scope

The active networking scope is authoritative multiplayer on a **single-node server**. Distributed multi-node clustering is deferred as a future research direction.

## Server modes

The client binary contains a complete embedded server, enabling three runtime modes:

```rust
pub enum ServerMode {
    /// Singleplayer: embedded server, shared memory, no network
    Singleplayer { world: Arc<RwLock<VoxelWorld>> },

    /// Host mode: embedded server + QUIC listener open
    Host { world: Arc<RwLock<VoxelWorld>>, listener: quinn::Endpoint },

    /// Pure client: connects to remote server
    Client { endpoint: quinn::Endpoint },
}
```

**Singleplayer**: the client and embedded server share `VoxelWorld` via `Arc<RwLock>`. Zero network overhead.

**Host** (LAN-style): the player clicks "Invite Friends" → `Singleplayer` seamlessly upgrades to `Host`. The existing `EmbeddedServer` starts a quinn listener. Friends connect via QUIC. The host player continues using shared memory (zero overhead); remote players use QUIC. The world does not interrupt or reload.

```rust
impl EmbeddedServer {
    fn open_to_network(&mut self, port: u16) -> Result<SocketAddr> {
        let endpoint = quinn::Endpoint::server(config, addr)?;
        tokio::spawn(accept_connections(endpoint, self.world.clone()));
        Ok(addr)
    }
}
```

**Client**: pure remote connection to a dedicated server or another player's hosted game.

The `server/` crate exists separately only for headless dedicated server deployment (24/7 cloud servers, no rendering/audio/egui).

## Protocol definition

`cosmos-net` defines two packet enums serialized with bitcode:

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

Note: `ScriptSave` always carries an `editor_buffer` for player-facing editing and auditability, but the executable payload is explicit in `program`. Python uses `ScriptProgram::Python { source_text }`. Wasm uses `ScriptProgram::Wasm { component_bytes }`. The server does not care which upstream language produced the Wasm component as long as it satisfies the processor WIT world.

### Server → Client

```
ServerPacket {
    ChunkData(lz4-compressed),
    EntityUpdate,
    CreatureSpawn { def_id: u16, creature_id: u64, pos: WorldPos, variation: BodyVariation },
    CreatureDeath { creature_id: u64, drops: Vec<DropEntry> },
    CreatureUpdate { creature_id: u64, pos: WorldPos, rotation: Quat, part_health: Vec<f32> },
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
    VoiceFrame { sender: PlayerId, opus_data: Vec<u8>, position: Vec3 },
    AchievementUnlock { achievement_id: String },
}
```

## Transport model

The project uses **Quinn** (QUIC) with three stream classes:

| Stream | Delivery | Use cases |
|--------|----------|-----------|
| 0: Reliable ordered | Guaranteed, in-order | Chat, voxel operations, script commands, achievements |
| 1: Reliable unordered | Guaranteed, any-order | Chunk data streaming |
| 2: Unreliable | Best-effort | Entity position updates, voice frames |

TLS certificates are generated at runtime using `rcgen` (self-signed).

### Per-tick packet coalescing

Each server tick, all pending updates for a given client (chunk deltas, entity updates, voxel changes) are collected into a single frame message (`Vec<ServerPacket>`), bitcode-serialized as one unit, and sent as a single QUIC message. This eliminates per-packet syscall overhead and protocol header repetition. The client deserializes the frame and dispatches individual packets internally. Voice frames remain on their own unreliable stream (latency-sensitive, independent cadence).

## Prediction and authority

- **Client prediction**: the client runs at 60 Hz and predicts player movement locally for responsive feel
- **Server authority**: the server runs at 20 Hz and is the single source of truth
- **Correction**: when server state diverges from client prediction, the client applies rollback/replay recovery
- **Interest management**: the server only sends chunk and entity updates relevant to each client's spatial region

The codebase includes `PredictionHistory` with `PredictedInput`, `PredictedState`, and `rollback_to` support.

### Tick rate relationship

- Server authoritative tick: 20 Hz (50 ms interval)
- Client prediction tick: 60 Hz
- Every 3 client prediction ticks corresponds to 1 server tick
- Server snapshots correct client drift

## Server game loop

Driven by `tokio::time::interval(Duration::from_millis(50))` (not `thread::sleep`):

```
1. .tick().await — yield to tokio, allow network receive tasks to progress
2. Drain input channel (tokio::sync::mpsc::Receiver)
3. Validate + apply inputs
4. Simulation step (dispatch to rayon for parallel execution)
5. Physics step (rayon parallel VoxelBody integration)
6. Script execution (independent script thread pool)
7. Achievement detection
8. Collect dirty data → serialize (can overlap with next tick's input collection)
9. Broadcast to connected clients
```

### Tick pipelining

Tick N-1's serialization and network transmission overlap with tick N's simulation. Step 8 completion spawns a tokio task for serialization + broadcast while the main tick loop continues to the next `interval.tick().await`. Dirty data snapshots use double buffering.

## Client world streaming

- Client requests chunks within view distance → server streams via QUIC reliable-unordered (lz4-compressed)
- Client decompresses and inserts into local `VoxelWorld`
- Priority queue: closer chunks are sent first

## Anti-cheat

Server-side validation:

- Speed, distance, and frequency caps
- Resource validation
- Anomaly statistics tracking

## Persistence

The storage crate (`cosmos-storage`) provides a redb-backed persistence layer.

### Storage tables

| Table | Key | Value | Purpose |
|-------|-----|-------|---------|
| `CHUNK_TABLE` | `[u8; 12]` (ChunkCoord) | `Vec<u8>` (zstd-compressed ChunkData) | World voxel persistence |
| `SCRIPT_TABLE` | `[u8; 12]` (WorldPos) | `Vec<u8>` (bitcode ScriptRecord) | Script chip + editor buffer + executable program + optional compiled cache |
| `CHAT_TABLE` | `u64` (timestamp) | `Vec<u8>` (bitcode ChatRecord) | Chat history |
| `CREATURE_TABLE` | `u64` (creature id) | `Vec<u8>` (bitcode CreatureState) | Creature position, health, needs, behavior state |
| `EVENT_TABLE` | — | — | World event log |
| `PLAYER_TABLE` | — | — | Player position, inventory, stats, blueprints, tech progress, achievements |

### ScriptRecord

```
ScriptRecord {
    chip: ComputeChip,
    editor_buffer: Vec<u8>,       // UTF-8 editable text shown in the in-game editor
    program: ScriptProgram,       // Python source or Wasm component bytes
    compiled_cache: Option<Vec<u8>>,
    running: bool,
}
```

### Chunk persistence flow

The primary world state lives in memory (`VoxelWorld`). redb serves as a **checkpoint store**, not the runtime data source:

- During active play, all reads/writes go to the in-memory `VoxelWorld` — zero disk IO on the hot path
- Dirty chunks are sent via `tokio::sync::mpsc` channel to a dedicated IO task
- The IO task batch-receives and writes to redb inside `spawn_blocking` (redb is synchronous API)
- Batch strategy: every 5 seconds or 100 accumulated dirty chunks, whichever comes first
- **RLE pre-pass**: before zstd compression, voxel material arrays are run-length encoded. Adjacent voxels overwhelmingly share the same material (solid rock, air, ocean); RLE exploits this spatial coherence so that uniform chunks compress to a handful of bytes. The RLE output is then fed to zstd for final compression. The same pre-pass is applied before lz4 for network transfer.

### Event sourcing

- `WorldEvent` entries are sent via channel to an IO pool task
- The task appends to an event log inside `spawn_blocking`
- Every 5 minutes: the game thread takes a lightweight snapshot (clone dirty chunk set + metadata) → handed to IO pool for async write
- Crash recovery: load most recent snapshot + replay event log

### Chat persistence

Ring buffer retention: keep most recent N messages (default 100,000). Oldest messages are pruned when the limit is exceeded. Server restart allows scrolling through chat history.

### Script persistence

- Written on player save together with the installed chip and editable buffer
- Server restart: Python programs reload `ScriptProgram::Python` into RustPython; Wasm programs reload `ScriptProgram::Wasm` component bytes into Wasmtime, validate, and restore compiled cache when available
- Script deletion (block destroyed) → remove from table

### Player data

`PLAYER_TABLE` stores per-player:

- Position, rotation
- Inventory
- Stats (health, hunger, oxygen, temperature, radiation)
- Blueprints
- Technology tree progress
- `achievements: FxHashSet<AchievementId>` — unlocked achievements
- `achievement_progress: FxHashMap<AchievementId, u64>` — cumulative progress for counting-type achievements

## Runtime decomposition

The active plan decomposes runtime execution into six execution resources:

### Game thread (main)

- Owns `VoxelWorld`
- Runs fixed-tick simulation
- Drives phase barriers / task graph / frame authority
- NOT async — synchronous loop driven by timer

### Simulation thread pool (rayon)

- Heat, fluid, granular, burning, signal, agriculture
- Checkerboard grouping for parallel safety + local pipeline + NUMA-aware memory pools

### Script thread pool (dedicated)

- Wasmtime Store/Instance execution, independent from simulation pool
- Prevents long-running scripts from stealing physics/simulation budget

### Render thread

- Reads committed world state
- Builds GPU command buffers, submits to wgpu
- Communicates with game thread via flume channel (frame sync)

### IO thread pool (tokio runtime)

- Network I/O (client↔server QUIC)
- Disk I/O (redb via `spawn_blocking`)
- Chunk generation (rayon via `spawn_blocking` + oneshot bridge)
- Optional Wasm compilation / validation (`spawn_blocking`)
- Blueprint save/load (`tokio::fs`)

### Audio thread (kira internal)

- Game thread sends commands via `AudioManager` handle

## Channel strategy

| Channel type | Use case | Context |
|-------------|----------|---------|
| **flume** | Game thread ↔ render thread | Both sides synchronous; also used within rayon pipeline internals |
| **tokio::sync::mpsc / oneshot** | IO thread pool ↔ game thread | IO side is async |

## Async boundaries

| Operation | Mechanism | Thread |
|-----------|-----------|--------|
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

- **Transfer submission**: chunk S64 data from staging ring buffer
- **Compute submission**: ray march, shading, GI, denoise, etc.
- Both as independent `queue.submit()` calls, allowing driver-level overlapped execution
- `device.poll(Maintain::Wait)` only after final composite + egui

The architecture is prepared for future wgpu multi-queue support.

## Multi-core parallel workloads

| Workload | Parallel strategy |
|----------|-------------------|
| Simulation (heat/fluid/granular/burning) | Checkerboard spatial grouping; `rayon::par_iter` within groups, inter-group dependency ordering |
| Simulation stage pipeline | Chunks that finish heat can immediately enter phase change/fluid, no global barrier needed |
| Batch chunk generation | `rayon::par_iter` over pending coordinate list |
| S64 tree rebuild | `rayon::par_iter` over dirty chunks |
| Mass property computation | `rayon::par_iter` over VoxelBody chunks |
| Multi-VoxelBody integration | `rayon::par_iter` over all bodies (mechanically independent) |
| Script execution | Dedicated script thread pool, not shared with simulation workers; hosts both RustPython and Wasmtime workloads |
| Signal BFS propagation | `rayon::par_iter` over disconnected signal subgraphs |
| Server tick pipeline | Tick N simulation overlaps with tick N-1 serialization/transmission |
| NUMA / memory locality | Contiguous chunk memory pools (Vec/slab + index table), spatially sorted, reducing cross-NUMA access on 96-192 core machines |

## Future: distributed architecture (deferred)

Distributed execution is explicitly deferred. If single-machine multi-threaded + NUMA + contiguous memory pools + GPU/IO pipelining proves insufficient at target scale, the following mechanisms may be evaluated:

- Hilbert curve spatial partitioning
- Transparent chunk migration between nodes
- Boundary proxy synchronization
- Gossip membership discovery
- Cross-node physics authority transfer

These are not current-phase commitments or acceptance criteria.
