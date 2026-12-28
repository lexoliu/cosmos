//! Bounded channel protocol between `cosmos-engine`'s single authoritative game thread
//! and external consumers (render, audio, network IO, and persistence workers).

use std::net::SocketAddr;
use std::sync::Arc;

use bitcode::{Decode, Encode};
use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::terrain::{FallingBody, FallingTerrain};
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_industry::{GeneratorState, MachineState, PowerConsumer};
use cosmos_net::{PlayerId, SubscribeRegion, VoxelChange};
use cosmos_physics::VoxelBody;
use cosmos_script::{ComputeChip, ProcessorId, ScriptModule, ScriptSource};
use cosmos_simulate::SimKind;
use cosmos_storage::{CreatureRecord, ScriptRecord};
use cosmos_voxel::{ChunkData, L1DirtyMask};
use glam::{DQuat, DVec3, Vec3};
use serde::{Deserialize, Serialize};

use crate::checksum::WorldDigest;
pub use crate::power_net::{
    PowerBlockRole, PowerGeneratorSnapshot, PowerGridSnapshot, PowerGridSummary,
    PowerMaterialBindings, PowerNetworkSnapshot,
};

/// Inbound commands accepted by the authoritative `cosmos-engine` game thread over a bounded
/// channel.
#[derive(Debug)]
pub enum EngineCommand {
    /// Registers a local or remote player in the authoritative world.
    RegisterPlayer {
        /// Unique authoritative player identifier.
        player_id: PlayerId,
        /// Display name associated with the player.
        name: String,
        /// Initial spawn position in world voxel coordinates.
        position: WorldPos,
    },
    /// Removes a player from the authoritative world.
    UnregisterPlayer {
        /// Player identifier to remove.
        player_id: PlayerId,
    },
    /// Updates a player's authoritative movement pose and velocity (SI `m/s`).
    MovePlayer {
        /// Target player identifier.
        player_id: PlayerId,
        /// Authoritative world voxel position.
        position: WorldPos,
        /// Linear velocity in SI `m/s`.
        velocity: Vec3,
        /// Camera yaw in radians.
        yaw: f32,
        /// Camera pitch in radians.
        pitch: f32,
    },
    /// Updates the local camera pose reported in `RenderSnapshot` and `AudioSnapshot`.
    SetCameraPose {
        /// Player owning the camera.
        player_id: PlayerId,
        /// Camera world position in SI metres (`i64`-compatible double precision).
        position: DVec3,
        /// Normalized forward view vector.
        forward: Vec3,
        /// Normalized local up vector (aligned with planetary radial vertical).
        up: Vec3,
    },
    /// Sets a voxel directly (used by authoritative tools, world scripts, and deterministic tests).
    SetVoxel {
        /// Optional actor attributing the mutation (bypasses reach validation when `None`).
        actor: Option<PlayerId>,
        /// Target world voxel coordinate.
        pos: WorldPos,
        /// New voxel payload.
        voxel: Voxel,
    },
    /// Places a solid material voxel on behalf of a player after reach validation.
    PlaceVoxel {
        /// Player performing the placement.
        player_id: PlayerId,
        /// Target world voxel coordinate.
        pos: WorldPos,
        /// Material to place.
        material: MaterialId,
    },
    /// Removes a voxel (sets to vacuum) on behalf of a player after reach validation.
    RemoveVoxel {
        /// Player performing the removal.
        player_id: PlayerId,
        /// Target world voxel coordinate.
        pos: WorldPos,
    },
    /// Spawns a dynamic multi-voxel rigid body into `BodyRegistry`.
    SpawnBody {
        /// Rigid body owned exclusively by the game thread after submission.
        body: Box<VoxelBody>,
    },
    /// Despawns a dynamic body by its identifier.
    DespawnBody {
        /// Identifier of the body to remove.
        body_id: u64,
    },
    /// Applies a linear impulse (SI `N·s`) to an active `VoxelBody`.
    ApplyBodyImpulse {
        /// Target body identifier.
        body_id: u64,
        /// Linear impulse vector in SI `N·s`.
        impulse: DVec3,
    },
    /// Sets a dynamic body's linear (`m/s`) and angular (`rad/s`) velocities directly.
    SetBodyVelocity {
        /// Target body identifier.
        body_id: u64,
        /// Linear velocity in SI `m/s`.
        velocity: DVec3,
        /// Angular velocity in SI `rad/s`.
        angular_velocity: DVec3,
    },
    /// Requests chunk streaming centered on `center` with spherical chunk radius `radius`.
    UpdateStreamCenter {
        /// Player driving the chunk stream window.
        player_id: PlayerId,
        /// Center chunk coordinate.
        center: ChunkCoord,
        /// Spherical streaming radius in chunks.
        radius: i32,
    },
    /// Explicitly loads or generates a single chunk coordinate on the game thread.
    LoadChunk {
        /// Chunk coordinate to load.
        coord: ChunkCoord,
    },
    /// Explicitly evicts a chunk coordinate (flushing to persistence first if modified).
    EvictChunk {
        /// Chunk coordinate to evict.
        coord: ChunkCoord,
    },
    /// Marks a chunk active for a specific simulation subsystem.
    ActivateSim {
        /// Simulation subsystem to wake.
        kind: SimKind,
        /// Chunk coordinate to activate.
        coord: ChunkCoord,
    },
    /// Binds or clears a config-driven electrical role for `material` on future placements/loads.
    BindPowerMaterial {
        /// Target voxel material identifier.
        material: MaterialId,
        /// Electrical role to bind (`None` clears any explicit override).
        role: Option<PowerBlockRole>,
    },
    /// Registers or replaces an authoritative electrical generator at `pos`.
    RegisterPowerGenerator {
        /// World voxel position of the generator.
        pos: WorldPos,
        /// Generator archetype, enabled flag, and starting fuel energy.
        state: GeneratorState,
    },
    /// Enables or disables a registered electrical generator at `pos`.
    SetPowerGeneratorEnabled {
        /// World voxel position of the generator.
        pos: WorldPos,
        /// `true` to enable power generation, `false` to switch off.
        enabled: bool,
    },
    /// Inserts chemical or nuclear fuel energy (in SI joules) into a registered generator at `pos`.
    FuelPowerGenerator {
        /// World voxel position of the generator.
        pos: WorldPos,
        /// Positive fuel energy to insert in SI joules (`J`).
        energy_joules: f32,
    },
    /// Registers or updates an electrical consumer block at `pos`.
    RegisterPowerConsumer {
        /// World voxel position of the consumer.
        pos: WorldPos,
        /// Electrical draw descriptor (`demand_watts`, `active`).
        consumer: PowerConsumer,
    },
    /// Detaches any generator, consumer, or explicit wire registered at `pos`.
    RemovePowerNode {
        /// World voxel position to detach from the power grid.
        pos: WorldPos,
    },
    /// Registers or updates an authoritative recipe machine at `pos` and binds its electrical
    /// load (if `demand_watts` or machine/recipe demand is positive) into the power grid.
    RegisterMachine {
        /// World voxel position of the machine.
        pos: WorldPos,
        /// Backing machine material identifier for `MachineRegistry` lookup.
        machine_material: MaterialId,
        /// Authoritative machine state (recipe, buffers, temperature, progress).
        state: MachineState,
        /// Optional explicit electrical load override in SI watts (`W`).
        demand_watts: Option<f32>,
    },
    /// Removes an authoritative recipe machine at `pos`.
    RemoveMachine {
        /// World voxel position of the machine to remove.
        pos: WorldPos,
    },
    /// Sets the deterministic solar clock offset in ticks used for planetary sun elevation.
    SetSolarTimeOffset {
        /// Offset added to `EngineWorld::tick` when computing solar elevation.
        offset_ticks: u64,
    },
    /// Installs or updates a processor script at `pos`.
    InstallScript {
        /// Processor block world coordinate.
        pos: WorldPos,
        /// Processor identifier.
        id: ProcessorId,
        /// Installed compute chip tier.
        chip: ComputeChip,
        /// Human-readable script source.
        source: ScriptSource,
        /// Validated executable module.
        module: ScriptModule,
        /// Whether execution should start immediately.
        running: bool,
    },
    /// Starts or stops an installed processor script.
    SetScriptRunning {
        /// Processor block world coordinate.
        pos: WorldPos,
        /// `true` to run, `false` to pause.
        running: bool,
    },
    /// Removes an installed processor script.
    RemoveScript {
        /// Processor block world coordinate.
        pos: WorldPos,
    },
    /// Emits a one-shot spatial audio cue into the next `AudioSnapshot`.
    EmitAudioCue {
        /// Spatial audio cue metadata.
        cue: AudioCue,
    },
    /// Subscribes a remote network client to spatially filtered `ClientBroadcast` batches.
    SubscribeClient {
        /// Unique network client session identifier.
        client_id: u64,
        /// Player identifier associated with the remote session.
        player_id: PlayerId,
        /// Initial spatial interest region.
        region: SubscribeRegion,
    },
    /// Unsubscribes a remote network client.
    UnsubscribeClient {
        /// Network client session identifier to remove.
        client_id: u64,
    },
    /// Updates a subscribed remote client's spatial interest region.
    UpdateClientInterest {
        /// Network client session identifier.
        client_id: u64,
        /// Updated spatial interest region.
        region: SubscribeRegion,
    },
    /// Requests an immediate flush of all dirty chunks and pending WAL events to persistence.
    FlushPersistence,
    /// Computes and returns the deterministic `blake3` digest of the live authoritative world.
    QueryChecksum {
        /// One-shot reply sender.
        reply: flume::Sender<WorldDigest>,
    },
    /// Queries a lightweight summary of live runtime state without locking world memory.
    QueryStats {
        /// One-shot reply sender.
        reply: flume::Sender<EngineStats>,
    },
    /// Queries a single voxel from the authoritative world (useful for tests and diagnostics).
    QueryVoxel {
        /// World voxel coordinate to read.
        pos: WorldPos,
        /// One-shot reply sender.
        reply: flume::Sender<Voxel>,
    },
    /// Queries a body transform by id from the authoritative `BodyRegistry`.
    QueryBody {
        /// Dynamic body identifier.
        body_id: u64,
        /// One-shot reply sender.
        reply: flume::Sender<Option<BodyTransformSnapshot>>,
    },
    /// Queries the latest immutable [`PowerGridSnapshot`] without locking world memory.
    QueryPowerGrid {
        /// One-shot reply sender.
        reply: flume::Sender<PowerGridSnapshot>,
    },
    /// Queries the connected [`PowerNetworkSnapshot`] containing `pos`, if any.
    QueryPowerNetworkAt {
        /// World voxel position of a generator, consumer, or conductive wire.
        pos: WorldPos,
        /// One-shot reply sender.
        reply: flume::Sender<Option<PowerNetworkSnapshot>>,
    },
    /// Queries a clone of the authoritative [`MachineState`] at `pos`, if registered.
    QueryMachine {
        /// World voxel position of the machine.
        pos: WorldPos,
        /// One-shot reply sender.
        reply: flume::Sender<Option<MachineState>>,
    },
    /// Advances exactly one 20 Hz authoritative tick (primary driver in `TickPacing::Manual`).
    StepOnce {
        /// Optional one-shot reply receiving the completed tick's summary.
        reply: Option<flume::Sender<TickSummary>>,
    },
    /// Flushes persistence and cleanly terminates the authoritative game thread.
    Shutdown,
}

/// Summary metrics emitted after each 20 Hz authoritative tick.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TickSummary {
    /// Authoritative world tick number after this step completed.
    pub tick: u64,
    /// Number of inbound commands processed during this tick.
    pub commands_processed: usize,
    /// Number of chunks generated or loaded during this tick.
    pub chunks_loaded: usize,
    /// Number of chunks evicted during this tick.
    pub chunks_evicted: usize,
    /// Number of chunks whose `CoW` `Arc<ChunkData>` changed during this tick.
    pub dirty_chunks: usize,
    /// Number of dynamic bodies stepped by the 60 Hz physics substepper.
    pub physics_bodies_stepped: usize,
    /// Number of voxel mutations performed by simulation subsystems.
    pub sim_voxel_updates: usize,
    /// Number of active processor scripts stepped during this tick.
    pub scripts_stepped: usize,
    /// Number of remote `ClientBroadcast` packets emitted during this tick.
    pub client_broadcasts_emitted: usize,
    /// Whether a `PersistenceBatch` was dispatched during this tick.
    pub persistence_flushed: bool,
}

/// Read-only point-in-time telemetry queried from the authoritative game thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineStats {
    /// Current authoritative tick counter.
    pub tick: u64,
    /// Number of resident voxel chunks in `VoxelWorld`.
    pub loaded_chunks: usize,
    /// Number of dynamic rigid bodies in `BodyRegistry`.
    pub body_count: usize,
    /// Number of registered players.
    pub player_count: usize,
    /// Number of active remote client subscriptions.
    pub subscribed_clients: usize,
    /// Number of installed processor scripts.
    pub script_count: usize,
    /// Number of chunks awaiting persistence flush.
    pub pending_persistence_chunks: usize,
}

/// Copy-on-write chunk entry published in a [`RenderSnapshot`].
///
/// Unchanged chunks reuse their existing `Arc<ChunkData>` pointer with zero cloning;
/// only chunks modified or loaded in the tick appear in `RenderSnapshot::dirty_chunks`.
#[derive(Debug, Clone)]
pub struct ChunkSnapshotEntry {
    /// Chunk coordinate in chunk space.
    pub coord: ChunkCoord,
    /// Copy-on-write immutable handle to chunk voxel data.
    pub data: Arc<ChunkData>,
    /// 512-bit L1 dirty mask indicating which `4x4x4` S64 leaves changed this tick.
    pub l1_dirty_mask: L1DirtyMask,
}

/// Immutable snapshot of a dynamic `VoxelBody` transform in SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyTransformSnapshot {
    /// Unique rigid body identifier.
    pub body_id: u64,
    /// World-space center position in SI metres.
    pub position: DVec3,
    /// World-space orientation quaternion.
    pub rotation: DQuat,
    /// Linear velocity in SI `m/s`.
    pub velocity: DVec3,
    /// Angular velocity in SI `rad/s`.
    pub angular_velocity: DVec3,
    /// Total mass in SI kilograms.
    pub mass_kg: f64,
    /// Number of constituent voxel chunks attached to this body.
    pub chunk_count: usize,
}

/// Immutable snapshot of an authoritative player pose.
#[derive(Debug, Clone, PartialEq)]
pub struct PlayerSnapshot {
    /// Unique player identifier.
    pub player_id: PlayerId,
    /// Display name.
    pub name: String,
    /// Authoritative voxel position.
    pub position: WorldPos,
    /// Linear velocity in SI `m/s`.
    pub velocity: Vec3,
    /// Yaw in radians.
    pub yaw: f32,
    /// Pitch in radians.
    pub pitch: f32,
}

/// Immutable camera pose included in `RenderSnapshot`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraSnapshot {
    /// World-space camera position in SI metres.
    pub position: DVec3,
    /// Normalized forward view direction.
    pub forward: Vec3,
    /// Normalized local vertical direction (radial relative to dominant planet).
    pub up: Vec3,
}

impl Default for CameraSnapshot {
    fn default() -> Self {
        Self {
            position: DVec3::ZERO,
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
        }
    }
}

/// Immutable snapshot of CPU-authoritative weather state for rendering.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherSnapshot {
    /// Deterministic sorted list of `(ChunkCoord, wind_velocity_mps)` entries.
    pub chunk_winds: Arc<[(ChunkCoord, Vec3)]>,
}

/// Immutable per-tick snapshot consumed by the render thread over a bounded `flume` channel.
#[derive(Debug, Clone)]
pub struct RenderSnapshot {
    /// Authoritative tick counter that produced this snapshot.
    pub tick: u64,
    /// Copy-on-write handles for chunks created or modified during this tick.
    pub dirty_chunks: Arc<[ChunkSnapshotEntry]>,
    /// `CoW` handles for all currently resident chunks (unchanged chunks share `Arc` pointers
    /// with prior snapshots, costing zero voxel-array cloning).
    pub resident_chunks: Arc<[(ChunkCoord, Arc<ChunkData>)]>,
    /// Chunk coordinates evicted during this tick.
    pub unloaded_chunks: Arc<[ChunkCoord]>,
    /// Dynamic rigid body transforms.
    pub bodies: Arc<[BodyTransformSnapshot]>,
    /// Complete airborne terrain, sharing local cells across ticks.
    pub falling: Arc<[FallingBody]>,
    /// Registered player poses.
    pub players: Arc<[PlayerSnapshot]>,
    /// Authoritative weather snapshot.
    pub weather: WeatherSnapshot,
    /// Authoritative electrical power grid snapshot.
    pub power: PowerGridSnapshot,
    /// Active local camera pose.
    pub camera: CameraSnapshot,
    /// Per-tick execution metrics.
    pub summary: TickSummary,
}

/// Alias for [`RenderSnapshot`] representing the complete immutable per-tick world snapshot
/// published by the authoritative `cosmos-engine` thread.
pub type WorldSnapshot = RenderSnapshot;

/// Medium classification at the audio listener's voxel position derived from local pressure
/// and fluid state (spec 06).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AcousticMediumKind {
    /// Vacuum (`pressure == 0 Pa`): total acoustic silence.
    Vacuum,
    /// Gas/atmosphere (`pressure > 0 Pa`, no fluid immersion).
    Gas,
    /// Liquid immersion (`fluid_level > 0`): triggers underwater low-pass filtering.
    Liquid,
    /// Enclosed inside a solid voxel.
    Solid,
}

/// Spatial audio cue submitted to the game thread and forwarded in [`AudioSnapshot`].
#[derive(Debug, Clone, PartialEq)]
pub struct AudioCue {
    /// Stable cue identifier (monotonic per runtime).
    pub cue_id: u64,
    /// Localization/asset key identifying the procedural sound bank entry.
    pub sound_key: String,
    /// World-space emission position in SI metres.
    pub position: DVec3,
    /// Emitter velocity in SI `m/s` (used for medium-aware Doppler shift).
    pub velocity: Vec3,
    /// Linear gain scalar (`0.0..=1.0`).
    pub gain: f32,
    /// Pitch multiplier (`> 0.0`).
    pub pitch: f32,
}

/// Immutable listener state carried in [`AudioSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioListenerSnapshot {
    /// World-space listener position in SI metres.
    pub position: DVec3,
    /// Normalized forward direction.
    pub forward: Vec3,
    /// Normalized local up direction.
    pub up: Vec3,
    /// Listener velocity in SI `m/s`.
    pub velocity: Vec3,
    /// Local gas pressure in SI pascals (`0.0` indicates vacuum).
    pub local_pressure_pa: f32,
    /// Local temperature in SI kelvin.
    pub local_temperature_k: f32,
    /// Classified propagation medium at the listener voxel.
    pub medium: AcousticMediumKind,
}

/// Immutable spatial audio source carried in [`AudioSnapshot`].
#[derive(Debug, Clone, PartialEq)]
pub struct AudioSourceSnapshot {
    /// Source identifier.
    pub cue_id: u64,
    /// Sound bank identifier key.
    pub sound_key: String,
    /// World-space source position in SI metres.
    pub position: DVec3,
    /// Source velocity in SI `m/s`.
    pub velocity: Vec3,
    /// Linear gain scalar.
    pub gain: f32,
    /// Pitch scalar.
    pub pitch: f32,
    /// Local pressure at the source voxel in SI pascals.
    pub local_pressure_pa: f32,
}

/// Immutable per-tick snapshot consumed by the audio worker over a bounded `flume` channel.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioSnapshot {
    /// Authoritative tick counter.
    pub tick: u64,
    /// Listener pose and physical medium properties.
    pub listener: AudioListenerSnapshot,
    /// Active spatial sound sources emitted or updated on this tick.
    pub sources: Arc<[AudioSourceSnapshot]>,
}

/// Periodic `TimeSync` payload emitted at 1 Hz (every 20 authoritative ticks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct TimeSyncPayload {
    /// Authoritative server tick counter.
    pub server_tick: u64,
    /// Deterministic server timestamp in Unix milliseconds.
    pub server_unix_ms: u64,
}

/// Spatially filtered per-client outbound network batch produced by the game thread.
///
/// Serialization and compression happen on async network IO tasks so the 20 Hz game thread
/// never stalls on LZ4 encoding or QUIC backpressure.
#[derive(Debug, Clone)]
pub struct ClientBroadcast {
    /// Authoritative tick counter.
    pub tick: u64,
    /// Target remote client identifier.
    pub client_id: u64,
    /// Target remote player identifier.
    pub player_id: PlayerId,
    /// Voxel mutations within the client's spatial interest region.
    pub voxel_changes: Vec<VoxelChange>,
    /// Copy-on-write chunk updates within the client's spatial interest region.
    pub chunk_updates: Vec<(ChunkCoord, Arc<ChunkData>)>,
    /// Chunks evicted from the server or exited from the client's spatial region.
    pub unloaded_chunks: Vec<ChunkCoord>,
    /// Dynamic rigid body transforms visible to this client.
    pub body_transforms: Arc<[BodyTransformSnapshot]>,
    /// Fragments intersecting the subscribed chunk region.
    pub falling: Vec<FallingBody>,
    /// Active player poses.
    pub players: Arc<[PlayerSnapshot]>,
    /// Optional 1 Hz time synchronization payload.
    pub time_sync: Option<TimeSyncPayload>,
    /// Script stdout outputs within this client's spatial interest region.
    pub script_outputs: Vec<(WorldPos, String)>,
    /// Script trap errors within this client's spatial interest region.
    pub script_errors: Vec<(WorldPos, String)>,
}

/// Append-only write-ahead log (WAL) event emitted by the authoritative game thread.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub enum EngineWalEvent {
    /// A voxel mutation occurred at `pos` on authoritative `tick`.
    VoxelMutated {
        /// Authoritative tick.
        tick: u64,
        /// Mutated voxel world position.
        pos: WorldPos,
        /// Resulting material identifier.
        material: MaterialId,
    },
    /// A player joined the world.
    PlayerJoined {
        /// Authoritative tick.
        tick: u64,
        /// Player identifier.
        player_id: u64,
        /// Display name.
        name: String,
    },
    /// A player left the world.
    PlayerLeft {
        /// Authoritative tick.
        tick: u64,
        /// Player identifier.
        player_id: u64,
    },
    /// A processor script was updated or toggled.
    ScriptChanged {
        /// Authoritative tick.
        tick: u64,
        /// Processor world position.
        pos: WorldPos,
        /// Whether the script is now running.
        running: bool,
    },
}

/// Persistence batch handed from the game thread to the async `StorageWorker` task.
///
/// Compression (`RLE + zstd`) and `redb` writes execute off the game thread inside
/// `tokio::task::spawn_blocking`.
#[derive(Debug, Clone)]
pub struct PersistenceBatch {
    /// Authoritative tick at which the batch was captured.
    pub tick: u64,
    /// Copy-on-write dirty chunk snapshots to compress and checkpoint.
    pub dirty_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
    /// Run-length encoded edits shared with the streaming cache.
    pub unloaded: Vec<(ChunkCoord, Arc<cosmos_voxel::packed::PackedChunk>)>,
    /// Motion and block ownership at the same tick as the terrain.
    pub falling: FallingTerrain,
    /// Player-placed cells still in the terrain.
    pub placed: Vec<WorldPos>,
    /// Append-only WAL events recorded since the last batch.
    pub wal_events: Vec<EngineWalEvent>,
    /// Updated script records to persist.
    pub scripts: Vec<ScriptRecord>,
    /// Active and frozen fauna records to persist into `CREATURE_TABLE`.
    pub creatures: Vec<CreatureRecord>,
}

/// Lifecycle and diagnostic events emitted by `cosmos-engine` on a bounded channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineEvent {
    /// A player registered into the authoritative world.
    PlayerJoined {
        /// Player identifier.
        player_id: PlayerId,
        /// Display name.
        name: String,
    },
    /// A player left the authoritative world.
    PlayerLeft {
        /// Player identifier.
        player_id: PlayerId,
    },
    /// A `Host` QUIC listener attached in place to the running engine.
    HostAttached {
        /// Bound socket address (e.g. `0.0.0.0:port`).
        bind_addr: SocketAddr,
    },
    /// A `Host` QUIC listener detached in place, returning to `Singleplayer`.
    HostDetached,
    /// A processor script produced output text.
    ScriptOutput {
        /// Processor block world position.
        pos: WorldPos,
        /// Output line.
        text: String,
    },
    /// A processor script trapped with an error.
    ScriptError {
        /// Processor block world position.
        pos: WorldPos,
        /// Error message.
        error: String,
    },
    /// A persistence batch was handed off to the async storage worker.
    PersistenceDispatched {
        /// Authoritative tick of the batch.
        tick: u64,
        /// Number of dirty chunks in the batch.
        chunks: usize,
        /// Number of WAL events in the batch.
        wal_events: usize,
    },
    /// An inbound command failed authoritative validation (anti-cheat / bounds).
    CommandRejected {
        /// Optional player who issued the rejected command.
        player_id: Option<PlayerId>,
        /// Human-readable rejection reason.
        reason: String,
    },
}
