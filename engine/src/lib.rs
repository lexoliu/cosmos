//! `cosmos-engine`: single-thread 20 Hz authoritative headless world runtime.
//!
//! `cosmos-engine` owns [`cosmos_voxel::VoxelWorld`], [`cosmos_physics::BodyRegistry`],
//! [`cosmos_simulate::ActiveChunks`], simulation, physics, industry, scripting, and persistence
//! batching exclusively on ONE dedicated game thread across singleplayer, hosted multiplayer, and
//! dedicated-server modes (`AGENTS.md`, `specs/07-networking-storage-and-runtime.md`).
//!
//! Consumers (render, audio, network IO, and disk storage) never acquire shared locks over world
//! state; they communicate solely through bounded channels carrying [`EngineCommand`]s and
//! immutable / copy-on-write snapshots ([`RenderSnapshot`], [`AudioSnapshot`],
//! [`ClientBroadcast`], [`PersistenceBatch`], and [`EngineEvent`]).
//!
//! This crate is strictly headless and carries **zero** dependency on `cosmos-render`,
//! `cosmos-audio`, `wgpu`, `winit`, `egui`, or `kira`.

#![forbid(unsafe_code)]

pub mod checksum;
pub mod config;
pub mod error;
pub mod fauna;
pub mod mode;
pub mod persistence;
pub mod player_sim;
pub mod power_net;
pub mod protocol;
pub mod runtime;
pub mod simulation;
pub mod terrain;
pub mod voice;
pub mod world_state;

pub use checksum::{PlayerDigestInput, WorldDigest, WorldDigestInputs, compute_world_digest};
pub use config::{
    ChannelCapacities, DEFAULT_PLAYER_REACH_METRES, DEFAULT_SURFACE_GRAVITY_MPS2,
    DEFAULT_TIME_SYNC_INTERVAL_TICKS, DEFAULT_WEATHER_INTERVAL_TICKS, EngineConfig,
    PHYSICS_SUBSTEP_DT_SECONDS, PHYSICS_SUBSTEPS, PersistenceConfig, SimulationConfig,
    SimulationStages, StreamingConfig, TICK_DT_SECONDS, TICK_INTERVAL_MILLIS, TICK_RATE_HZ,
    TickPacing,
};
pub use cosmos_voxel::{L1_DIRTY_ALL, L1_DIRTY_EMPTY, L1DirtyMask};
pub use error::EngineError;
pub use mode::{HostListener, ModeTransitionError, ServerMode, ServerModeKind};
pub use persistence::{
    PersistenceWorkerStats, decode_chunk_rle_lz4, decode_chunk_rle_zstd, encode_chunk_rle_lz4,
    encode_chunk_rle_zstd, run_persistence_worker,
};
pub use power_net::{
    DEFAULT_SOLAR_TIME_OFFSET_TICKS, PowerBlockRole, PowerGeneratorSnapshot, PowerGridSnapshot,
    PowerGridSummary, PowerMaterialBindings, PowerNetworkSnapshot, local_radial_up,
    local_solar_sky_light, sun_direction_for_planet,
};
pub use protocol::{
    AcousticMediumKind, AudioCue, AudioListenerSnapshot, AudioSnapshot, AudioSourceSnapshot,
    BodyTransformSnapshot, CameraSnapshot, ChunkSnapshotEntry, ClientBroadcast, EngineCommand,
    EngineEvent, EngineStats, EngineWalEvent, PersistenceBatch, PlayerSnapshot, RenderSnapshot,
    TickSummary, TimeSyncPayload, WeatherSnapshot, WorldSnapshot,
};
pub use runtime::{EngineConsumers, EngineHandle, EngineRuntime};
pub use simulation::{AuthoritativeSimulation, SimulationStepReport};
pub use voice::{
    STANDARD_AIR_SOUND_SPEED_MPS, THIN_ATMOSPHERE_DENSITY_CUTOFF, UNDERWATER_LOW_PASS_HZ,
    VoiceAcousticMedium, VoiceDelivery, VoiceListenerState, VoiceListenerTarget, VoiceMediumEffect,
    VoiceParticipantMix, VoiceRouting, VoiceSenderState, WATER_SOUND_SPEED_MPS,
    classify_voice_medium,
};
pub use world_state::{EngineWorld, TickOutputs};
