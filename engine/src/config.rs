//! Configuration types for `cosmos-engine`.

use std::path::PathBuf;
use std::time::Duration;

use cosmos_industry::AgricultureConfig;
use cosmos_planet::SpawnArea;
use cosmos_script::GlobalScriptBudget;
use cosmos_simulate::{BurningStepConfig, FluidStepConfig, ThermalStepConfig, WeatherStepConfig};
use cosmos_storage::StorageBatchPolicy;

use crate::error::EngineError;

/// Canonical authoritative simulation tick rate in hertz.
pub const TICK_RATE_HZ: u32 = 20;
/// Fixed simulation rate for systems operating on the local world clock.
pub const TICK_RATE: std::num::NonZeroU32 =
    std::num::NonZeroU32::new(TICK_RATE_HZ).expect("positive simulation rate");

/// Canonical authoritative simulation tick interval in milliseconds (`50 ms`).
pub const TICK_INTERVAL_MILLIS: u64 = 50;

/// Canonical authoritative simulation timestep in SI seconds (`0.05 s`).
pub const TICK_DT_SECONDS: f32 = 0.05;

/// Number of 60 Hz physics integration substeps per 20 Hz authoritative tick.
pub const PHYSICS_SUBSTEPS: u32 = 3;

/// Physics integration substep duration in SI seconds (`1/60 s`).
pub const PHYSICS_SUBSTEP_DT_SECONDS: f64 = 1.0 / 60.0;

/// Standard Earth-like surface gravitational acceleration in SI `m/s^2`.
pub const DEFAULT_SURFACE_GRAVITY_MPS2: f64 = 9.81;

/// Default maximum player interaction reach distance in SI metres.
pub const DEFAULT_PLAYER_REACH_METRES: f64 = 12.0;

/// Default tick cadence for authoritative weather updates (every 20 ticks = 1 Hz).
pub const DEFAULT_WEATHER_INTERVAL_TICKS: u64 = 20;

/// Default tick cadence for `TimeSync` packets emitted to remote clients (every 20 ticks = 1 Hz).
pub const DEFAULT_TIME_SYNC_INTERVAL_TICKS: u64 = 20;

/// How the authoritative game thread paces simulation ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TickPacing {
    /// Run continuously on a monotonic 20 Hz (`50 ms`) wall-clock deadline.
    FixedRate {
        /// Tick interval duration (defaults to `50 ms`).
        interval: Duration,
    },
    /// Advance strictly when [`crate::EngineCommand::StepOnce`] is received.
    ///
    /// Used for deterministic headless replay, simulation tests, and step-synchronized benchmarks.
    Manual,
}

impl Default for TickPacing {
    fn default() -> Self {
        Self::FixedRate {
            interval: Duration::from_millis(TICK_INTERVAL_MILLIS),
        }
    }
}

/// Bounded capacities for all channels connecting consumers to the authoritative game thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelCapacities {
    /// Capacity of the inbound `EngineCommand` channel.
    pub commands: usize,
    /// Capacity of the outbound `RenderSnapshot` channel (latest-wins when full).
    pub render_snapshots: usize,
    /// Capacity of the outbound `AudioSnapshot` channel (latest-wins when full).
    pub audio_snapshots: usize,
    /// Capacity of the outbound `ClientBroadcast` channel for network IO workers.
    pub net_broadcasts: usize,
    /// Capacity of the outbound `EngineEvent` lifecycle channel.
    pub events: usize,
    /// Capacity of the outbound `PersistenceBatch` channel for async storage workers.
    pub persistence_batches: usize,
}

impl Default for ChannelCapacities {
    fn default() -> Self {
        Self {
            commands: 1024,
            render_snapshots: 4,
            audio_snapshots: 8,
            net_broadcasts: 256,
            events: 256,
            persistence_batches: 64,
        }
    }
}

impl ChannelCapacities {
    /// Validates that every channel capacity is strictly positive (bounded and usable).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidConfig`] if any capacity is zero.
    pub fn validate(self) -> Result<(), EngineError> {
        let checks = [
            ("commands", self.commands),
            ("render_snapshots", self.render_snapshots),
            ("audio_snapshots", self.audio_snapshots),
            ("net_broadcasts", self.net_broadcasts),
            ("events", self.events),
            ("persistence_batches", self.persistence_batches),
        ];
        for (name, cap) in checks {
            if cap == 0 {
                return Err(EngineError::InvalidConfig(format!(
                    "channel capacity `{name}` must be greater than zero"
                )));
            }
        }
        Ok(())
    }
}

/// Bitmask controlling which authoritative simulation subsystems run each tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SimulationStages(u8);

impl SimulationStages {
    /// No optional simulation stages enabled.
    pub const NONE: Self = Self(0);
    /// Dynamic `VoxelBody` 60 Hz substepped physics integration.
    pub const PHYSICS: Self = Self(1 << 0);
    /// Voxel thermal, phase change, fluid, granular, burning, chemistry, and weather simulation.
    pub const VOXEL_SIM: Self = Self(1 << 1);
    /// Industry, signals, and agriculture simulation.
    pub const INDUSTRY: Self = Self(1 << 2);
    /// Installed processor script execution.
    pub const SCRIPTS: Self = Self(1 << 3);
    /// All authoritative simulation stages enabled.
    pub const ALL: Self =
        Self(Self::PHYSICS.0 | Self::VOXEL_SIM.0 | Self::INDUSTRY.0 | Self::SCRIPTS.0);

    /// Returns `true` if all bits in `stage` are enabled.
    #[must_use]
    pub const fn contains(self, stage: Self) -> bool {
        (self.0 & stage.0) == stage.0
    }

    /// Returns a copy with `stage` enabled.
    #[must_use]
    pub const fn with(self, stage: Self) -> Self {
        Self(self.0 | stage.0)
    }

    /// Returns a copy with `stage` disabled.
    #[must_use]
    pub const fn without(self, stage: Self) -> Self {
        Self(self.0 & !stage.0)
    }
}

impl Default for SimulationStages {
    fn default() -> Self {
        Self::ALL
    }
}

/// Simulation subsystem configuration executed each authoritative tick.
#[derive(Debug, Clone, PartialEq)]
pub struct SimulationConfig {
    /// Thermal conduction/convection/radiation parameters.
    pub thermal: ThermalStepConfig,
    /// Fluid advection and pressure equalization parameters.
    pub fluid: FluidStepConfig,
    /// Combustion spread and oxygen consumption parameters.
    pub burning: BurningStepConfig,
    /// CPU-authoritative wind/weather parameters.
    pub weather: WeatherStepConfig,
    /// Agriculture moisture/growth parameters.
    pub agriculture: AgricultureConfig,
    /// Global per-tick script execution budget.
    pub script_budget: GlobalScriptBudget,
    /// How often (in ticks) weather updates execute.
    pub weather_interval_ticks: u64,
    /// Surface gravitational acceleration magnitude in SI `m/s^2` (radial toward planet center).
    pub surface_gravity_mps2: f64,
    /// Enabled authoritative simulation stages.
    pub stages: SimulationStages,
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self {
            thermal: ThermalStepConfig::default(),
            fluid: FluidStepConfig::default(),
            burning: BurningStepConfig::default(),
            weather: WeatherStepConfig::default(),
            agriculture: AgricultureConfig::default(),
            script_budget: GlobalScriptBudget::default(),
            weather_interval_ticks: DEFAULT_WEATHER_INTERVAL_TICKS,
            surface_gravity_mps2: DEFAULT_SURFACE_GRAVITY_MPS2,
            stages: SimulationStages::ALL,
        }
    }
}

/// Chunk streaming and memory residency limits for the authoritative game thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingConfig {
    /// Whether the spawn area around the active planet's spawn point is prewarmed at startup.
    pub prewarm_spawn_area: bool,
    /// Spawn area chunk extents when `prewarm_spawn_area` is enabled.
    pub spawn_area: SpawnArea,
    /// Maximum number of new chunks generated per authoritative tick during streaming.
    pub max_chunks_generated_per_tick: usize,
    /// Soft ceiling on resident chunks before out-of-range unedited chunks are evicted.
    pub max_resident_chunks: usize,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            prewarm_spawn_area: false,
            spawn_area: SpawnArea::new(1, 1),
            max_chunks_generated_per_tick: 8,
            max_resident_chunks: 2_200,
        }
    }
}

/// Persistence batching policy for dirty chunks and WAL events.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistenceConfig {
    /// Restore this terrain checkpoint before spawning. The persistence
    /// consumer writes subsequent checkpoints to the same database.
    pub database_path: Option<PathBuf>,
    /// Batch size and flush cadence policy.
    pub batch_policy: StorageBatchPolicy,
    /// Flush interval expressed in authoritative ticks (`flush_interval_seconds * 20`).
    pub flush_interval_ticks: u64,
}

impl Default for PersistenceConfig {
    fn default() -> Self {
        let batch_policy = StorageBatchPolicy::default();
        Self {
            database_path: None,
            flush_interval_ticks: batch_policy.flush_interval_seconds * u64::from(TICK_RATE_HZ),
            batch_policy,
        }
    }
}

/// Top-level configuration for spawning a `cosmos-engine` authoritative runtime.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineConfig {
    /// Deterministic world seed mixed into simulation RNG and world checksums.
    pub world_seed: u64,
    /// Active planet name from `PlanetRegistry` (defaults to `"start"`).
    pub planet_name: String,
    /// Authoritative tick pacing mode (`FixedRate` 20 Hz or `Manual`).
    pub pacing: TickPacing,
    /// Bounded channel capacities.
    pub channels: ChannelCapacities,
    /// Simulation, physics, industry, and script parameters.
    pub simulation: SimulationConfig,
    /// Chunk streaming and eviction limits.
    pub streaming: StreamingConfig,
    /// Persistence batching configuration.
    pub persistence: PersistenceConfig,
    /// Maximum valid player block-interaction reach in SI metres.
    pub player_reach_metres: f64,
    /// Deterministic baseline epoch timestamp (milliseconds) used to derive `TimeSync` timestamps
    /// without injecting wall-clock nondeterminism into authoritative state.
    pub epoch_unix_ms: u64,
    /// Cadence (in ticks) for emitting `TimeSync` payloads to subscribed remote clients.
    pub time_sync_interval_ticks: u64,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            world_seed: 0xC050_0500_0000_0001,
            planet_name: "start".to_owned(),
            pacing: TickPacing::default(),
            channels: ChannelCapacities::default(),
            simulation: SimulationConfig::default(),
            streaming: StreamingConfig::default(),
            persistence: PersistenceConfig::default(),
            player_reach_metres: DEFAULT_PLAYER_REACH_METRES,
            epoch_unix_ms: 1_700_000_000_000,
            time_sync_interval_ticks: DEFAULT_TIME_SYNC_INTERVAL_TICKS,
        }
    }
}

impl EngineConfig {
    /// Creates a deterministic manual-step configuration suitable for tests and replay runners.
    #[must_use]
    pub fn headless_manual(world_seed: u64) -> Self {
        Self {
            world_seed,
            pacing: TickPacing::Manual,
            ..Self::default()
        }
    }

    /// Validates all configuration bounds fail-fast.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidConfig`] if any field is out of bounds or non-finite.
    pub fn validate(&self) -> Result<(), EngineError> {
        self.channels.validate()?;
        if self.planet_name.trim().is_empty() {
            return Err(EngineError::InvalidConfig(
                "planet_name must not be empty".to_owned(),
            ));
        }
        if !self.simulation.surface_gravity_mps2.is_finite()
            || self.simulation.surface_gravity_mps2 < 0.0
        {
            return Err(EngineError::InvalidConfig(
                "surface_gravity_mps2 must be finite and non-negative".to_owned(),
            ));
        }
        if !self.player_reach_metres.is_finite() || self.player_reach_metres <= 0.0 {
            return Err(EngineError::InvalidConfig(
                "player_reach_metres must be finite and positive".to_owned(),
            ));
        }
        if self.simulation.weather_interval_ticks == 0 {
            return Err(EngineError::InvalidConfig(
                "weather_interval_ticks must be greater than zero".to_owned(),
            ));
        }
        if self.time_sync_interval_ticks == 0 {
            return Err(EngineError::InvalidConfig(
                "time_sync_interval_ticks must be greater than zero".to_owned(),
            ));
        }
        if let TickPacing::FixedRate { interval } = self.pacing
            && interval.is_zero()
        {
            return Err(EngineError::InvalidConfig(
                "fixed-rate tick interval must be greater than zero".to_owned(),
            ));
        }
        if self.streaming.max_chunks_generated_per_tick == 0 {
            return Err(EngineError::InvalidConfig(
                "max_chunks_generated_per_tick must be greater than zero".to_owned(),
            ));
        }
        if self.persistence.batch_policy.max_dirty_chunks == 0 {
            return Err(EngineError::InvalidConfig(
                "persistence max_dirty_chunks must be greater than zero".to_owned(),
            ));
        }
        Ok(())
    }
}
