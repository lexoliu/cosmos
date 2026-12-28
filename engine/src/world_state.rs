//! Authoritative single-threaded world state (`EngineWorld`) owned exclusively by
//! `cosmos-engine`'s 20 Hz game thread.

use std::sync::Arc;

use cosmos_compiled_assets as compiled_assets;
use cosmos_core::achievement::AchievementRegistry;
use cosmos_core::behavior::BehaviorTreeRegistry;
use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::{CHUNK_SIZE, CHUNK_SIZE_I64, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::creature::CreatureRegistry;
use cosmos_core::crop::CropRegistry;
use cosmos_core::item::ItemRegistry;
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::poi::PoiRegistry;
use cosmos_core::recipe::RecipeRegistry;
use cosmos_core::script::{PythonSource, ScriptProgram, WasmComponent};
use cosmos_core::signal::SignalBehavior;
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_industry::{
    ChunkAgriData, GeneratorKind, LogisticsState, MachineRegistry, MachineState, MechanicalState,
    PowerConsumer, PowerGridState, SignalNetworkState,
};
use cosmos_net::{PlayerId, SubscribeRegion, VoxelChange};
use cosmos_physics::{BodyRegistry, GravityField as PhysicsGravityField, VoxelBody};
use cosmos_planet::{
    GameWorld, PlanetDef, PlanetRegistry, VegetationRegistry, generate_chunks_parallel,
};
use cosmos_script::{
    ComputeChip, ProcessorId, ProcessorInstance, ScriptEffect, ScriptLanguage, ScriptModule,
    ScriptRuntime, ScriptSource, ScriptTickContext, ScriptTickResult, ScriptValidator,
};
use cosmos_simulate::{ActiveChunks, GravityField, SimKind};
use cosmos_storage::{CreatureRecord, ScriptRecord};
use cosmos_voxel::{
    ChunkData, L1_DIRTY_ALL, L1_DIRTY_EMPTY, L1DirtyMask, VoxelWorld, l1_merge, l1_set_dirty,
};
use glam::{DVec3, Vec3};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::checksum::{PlayerDigestInput, WorldDigest, WorldDigestInputs, compute_world_digest};
use crate::config::{EngineConfig, SimulationStages, TICK_DT_SECONDS};
use crate::error::EngineError;
use crate::fauna::{FaunaManager, FaunaPlayerTarget, PlanetaryFrame, habitat::scent_field};
use crate::power_net::{
    DEFAULT_SOLAR_TIME_OFFSET_TICKS, PowerGridSnapshot, PowerMaterialBindings,
    attach_voxel_to_power_grid, effective_machine_demand_watts, scan_chunk_into_power_grid,
    step_authoritative_machines,
};
use crate::protocol::{
    AcousticMediumKind, AudioCue, AudioListenerSnapshot, AudioSnapshot, AudioSourceSnapshot,
    BodyTransformSnapshot, CameraSnapshot, ChunkSnapshotEntry, ClientBroadcast, EngineCommand,
    EngineEvent, EngineStats, EngineWalEvent, PersistenceBatch, PlayerSnapshot, RenderSnapshot,
    TickSummary, TimeSyncPayload, WeatherSnapshot,
};
use crate::simulation::AuthoritativeSimulation;
use cosmos_voxel::archive::ChunkArchive;

#[derive(Debug, Clone)]
struct AuthoritativePlayer {
    player_id: PlayerId,
    name: String,
    position: WorldPos,
    velocity: Vec3,
    yaw: f32,
    pitch: f32,
    stream_center: Option<(ChunkCoord, i32)>,
}

#[derive(Debug, Clone)]
struct ClientSubscription {
    player_id: PlayerId,
    region: SubscribeRegion,
    known_chunks: FxHashSet<ChunkCoord>,
}

#[derive(Debug, Clone)]
struct ManagedProcessor {
    id: ProcessorId,
    running: bool,
}

#[derive(Debug, Default)]
struct CommandBatchMeta {
    commands_processed: usize,
    force_flush: bool,
    shutdown_requested: bool,
    deferred_queries: Vec<EngineCommand>,
    step_replies: Vec<flume::Sender<TickSummary>>,
}

/// Outputs produced by a single authoritative 20 Hz tick of [`EngineWorld`].
#[derive(Debug)]
pub struct TickOutputs {
    /// Metrics summarizing the tick.
    pub summary: TickSummary,
    /// Copy-on-write snapshot for the render thread.
    pub render_snapshot: RenderSnapshot,
    /// Snapshot for the audio worker.
    pub audio_snapshot: AudioSnapshot,
    /// Spatially filtered outbound batches for subscribed remote clients.
    pub client_broadcasts: Vec<ClientBroadcast>,
    /// Lifecycle and diagnostic events produced during the tick.
    pub events: Vec<EngineEvent>,
    /// Optional persistence batch to dispatch to the async storage worker.
    pub persistence_batch: Option<PersistenceBatch>,
    /// `true` if a [`EngineCommand::Shutdown`] command was processed during this tick.
    pub shutdown_requested: bool,
    /// Deferred `StepOnce` reply channels notified only after consumers receive published snapshots.
    pub(crate) step_replies: Vec<flume::Sender<TickSummary>>,
}

/// Complete authoritative game world owned exclusively on `cosmos-engine`'s single game thread.
///
/// There is never an `Arc<Mutex<VoxelWorld>>` or `Arc<RwLock<VoxelWorld>>` over this struct.
#[derive(Debug)]
pub struct EngineWorld {
    config: EngineConfig,
    tick: u64,
    voxels: VoxelWorld,
    cow_chunks: FxHashMap<ChunkCoord, Arc<ChunkData>>,
    sim: AuthoritativeSimulation,
    signals: SignalNetworkState,
    agriculture: FxHashMap<ChunkCoord, ChunkAgriData>,
    machines_state: FxHashMap<WorldPos, MachineState>,
    machine_work_accums: FxHashMap<WorldPos, f32>,
    machine_materials: FxHashMap<WorldPos, MaterialId>,
    power_bindings: PowerMaterialBindings,
    solar_time_offset_ticks: u64,
    mechanical_state: FxHashMap<WorldPos, MechanicalState>,
    logistics_state: FxHashMap<WorldPos, LogisticsState>,
    script_runtime: ScriptRuntime,
    script_validator: ScriptValidator,
    processors_by_pos: FxHashMap<WorldPos, ManagedProcessor>,
    fauna: FaunaManager,
    fauna_persistence_dirty: bool,

    planets: PlanetRegistry,
    active_planet: PlanetDef,
    biomes: BiomeRegistry,
    vegetation: VegetationRegistry,
    pois: PoiRegistry,
    creatures: CreatureRegistry,
    behaviors: BehaviorTreeRegistry,
    materials: MaterialRegistry,
    machines: MachineRegistry,
    recipes: RecipeRegistry,
    crops: CropRegistry,
    items: ItemRegistry,
    achievements: AchievementRegistry,

    players: FxHashMap<PlayerId, AuthoritativePlayer>,
    primary_camera_player: Option<PlayerId>,
    camera: CameraSnapshot,
    client_subscriptions: FxHashMap<u64, ClientSubscription>,

    pending_storage_chunks: FxHashSet<ChunkCoord>,
    deferred_flush: bool,
    pending_wal_events: Vec<EngineWalEvent>,
    pending_script_records: Vec<ScriptRecord>,
    // Modified terrain cannot be re-created from the seed. Keep it packed
    // while unloaded, even after the writer has taken its own snapshot.
    modified_chunks: FxHashSet<ChunkCoord>,
    cold_chunks: ChunkArchive,

    explicit_load_queue: Vec<ChunkCoord>,
    explicit_evict_queue: Vec<ChunkCoord>,
    pending_audio_cues: Vec<AudioCue>,
}

impl EngineWorld {
    /// Initializes a new authoritative `EngineWorld` from `config` and compiled asset tables.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidConfig`], [`EngineError::UnknownPlanet`], or
    /// [`EngineError::Script`] if validation or initialization fails.
    pub fn new(config: EngineConfig) -> Result<Self, EngineError> {
        config.validate()?;

        let planets = compiled_assets::planets();
        let active_planet = planets
            .get_by_name(&config.planet_name)
            .ok_or_else(|| EngineError::UnknownPlanet(config.planet_name.clone()))?
            .clone();
        let biomes = compiled_assets::biomes();
        let vegetation = compiled_assets::vegetation();
        let pois = compiled_assets::pois();
        let creatures = compiled_assets::creatures();
        let behaviors = compiled_assets::behaviors();
        let materials = compiled_assets::materials();
        let sim = AuthoritativeSimulation::new(
            &materials,
            &active_planet,
            &biomes,
            &vegetation,
            &planets,
            &config.simulation,
        )?;
        let machines = compiled_assets::machines();
        let recipes = compiled_assets::recipes();
        let crops = compiled_assets::crops();
        let items = compiled_assets::items();
        let achievements = compiled_assets::achievements();

        let script_validator = ScriptValidator::new()
            .map_err(|err| EngineError::Script(format!("init script validator: {err}")))?;
        let script_runtime = ScriptRuntime::new(script_validator.engine().clone());

        let world_seed = config.world_seed;
        let mut world = Self {
            config,
            tick: 0,
            voxels: VoxelWorld::new(),
            cow_chunks: FxHashMap::default(),
            sim,
            signals: SignalNetworkState::default(),
            agriculture: FxHashMap::default(),
            machines_state: FxHashMap::default(),
            machine_work_accums: FxHashMap::default(),
            machine_materials: FxHashMap::default(),
            power_bindings: PowerMaterialBindings::new(),
            solar_time_offset_ticks: DEFAULT_SOLAR_TIME_OFFSET_TICKS,
            mechanical_state: FxHashMap::default(),
            logistics_state: FxHashMap::default(),
            script_runtime,
            script_validator,
            processors_by_pos: FxHashMap::default(),
            fauna: FaunaManager::new(world_seed),
            fauna_persistence_dirty: false,
            planets,
            active_planet,
            biomes,
            vegetation,
            pois,
            creatures,
            behaviors,
            materials,
            machines,
            recipes,
            crops,
            items,
            achievements,
            players: FxHashMap::default(),
            primary_camera_player: None,
            camera: CameraSnapshot::default(),
            client_subscriptions: FxHashMap::default(),
            pending_storage_chunks: FxHashSet::default(),
            deferred_flush: false,
            pending_wal_events: Vec::new(),
            pending_script_records: Vec::new(),
            modified_chunks: FxHashSet::default(),
            cold_chunks: ChunkArchive::default(),
            explicit_load_queue: Vec::new(),
            explicit_evict_queue: Vec::new(),
            pending_audio_cues: Vec::new(),
        };

        world
            .restore_terrain()
            .map_err(|e| EngineError::Storage(format!("restore terrain: {e}")))?;
        if world.config.streaming.prewarm_spawn_area {
            world.prewarm_spawn_area();
        }

        Ok(world)
    }

    /// Returns the current authoritative tick counter.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Returns the immutable world configuration.
    #[must_use]
    pub const fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Returns a read-only reference to the authoritative [`VoxelWorld`].
    #[must_use]
    pub const fn voxels(&self) -> &VoxelWorld {
        &self.voxels
    }

    /// Returns a read-only reference to the authoritative [`FaunaManager`].
    #[must_use]
    pub const fn fauna(&self) -> &FaunaManager {
        &self.fauna
    }

    /// Returns a mutable reference to the authoritative [`FaunaManager`].
    pub const fn fauna_mut(&mut self) -> &mut FaunaManager {
        self.fauna_persistence_dirty = true;
        &mut self.fauna
    }

    /// Returns a read-only reference to the authoritative [`BodyRegistry`].
    #[must_use]
    pub const fn bodies(&self) -> &BodyRegistry {
        &self.sim.bodies
    }

    /// Returns a read-only reference to [`ActiveChunks`].
    #[must_use]
    pub const fn active_chunks(&self) -> &ActiveChunks {
        &self.sim.active_chunks
    }

    /// Returns a read-only reference to the unified [`AuthoritativeSimulation`] state.
    #[must_use]
    pub const fn simulation(&self) -> &AuthoritativeSimulation {
        &self.sim
    }

    /// Returns read-only access to the authoritative machine states.
    #[must_use]
    pub const fn machines_state(&self) -> &FxHashMap<WorldPos, MachineState> {
        &self.machines_state
    }

    /// Returns read-only access to the authoritative electrical [`PowerGridState`].
    #[must_use]
    pub const fn power_grid(&self) -> &PowerGridState {
        &self.sim.power_grid
    }

    /// Returns read-only access to the config-driven [`PowerMaterialBindings`] table.
    #[must_use]
    pub const fn power_bindings(&self) -> &PowerMaterialBindings {
        &self.power_bindings
    }

    /// Returns mutable access to the config-driven [`PowerMaterialBindings`] table.
    pub const fn power_bindings_mut(&mut self) -> &mut PowerMaterialBindings {
        &mut self.power_bindings
    }

    /// Builds an immutable deterministic [`PowerGridSnapshot`] of the current electrical grid.
    #[must_use]
    pub fn power_grid_snapshot(&self) -> PowerGridSnapshot {
        PowerGridSnapshot::from_grid(&self.sim.power_grid)
    }

    /// Returns the deterministic solar clock offset in ticks added to `self.tick`.
    #[must_use]
    pub const fn solar_time_offset_ticks(&self) -> u64 {
        self.solar_time_offset_ticks
    }

    /// Updates the deterministic solar clock offset in ticks used for planetary sun elevation.
    pub const fn set_solar_time_offset_ticks(&mut self, offset_ticks: u64) {
        self.solar_time_offset_ticks = offset_ticks;
    }

    /// Returns read-only access to the authoritative mechanical block states.
    #[must_use]
    pub const fn mechanical_state(&self) -> &FxHashMap<WorldPos, MechanicalState> {
        &self.mechanical_state
    }

    /// Returns read-only access to the authoritative logistics block states.
    #[must_use]
    pub const fn logistics_state(&self) -> &FxHashMap<WorldPos, LogisticsState> {
        &self.logistics_state
    }

    /// Returns the active [`PlanetDef`].
    #[must_use]
    pub const fn active_planet(&self) -> &PlanetDef {
        &self.active_planet
    }

    /// Returns the compiled [`PlanetRegistry`].
    #[must_use]
    pub const fn planets(&self) -> &PlanetRegistry {
        &self.planets
    }

    /// Returns the compiled [`MaterialRegistry`].
    #[must_use]
    pub const fn materials(&self) -> &MaterialRegistry {
        &self.materials
    }

    /// Returns the compiled [`MachineRegistry`].
    #[must_use]
    pub const fn machines(&self) -> &MachineRegistry {
        &self.machines
    }

    /// Returns the compiled [`RecipeRegistry`].
    #[must_use]
    pub const fn recipes(&self) -> &RecipeRegistry {
        &self.recipes
    }

    /// Returns the compiled [`CropRegistry`].
    #[must_use]
    pub const fn crops(&self) -> &CropRegistry {
        &self.crops
    }

    /// Returns the compiled [`ItemRegistry`].
    #[must_use]
    pub const fn items(&self) -> &ItemRegistry {
        &self.items
    }

    /// Returns the compiled [`AchievementRegistry`].
    #[must_use]
    pub const fn achievements(&self) -> &AchievementRegistry {
        &self.achievements
    }

    /// Returns the compiled [`CreatureRegistry`].
    #[must_use]
    pub const fn creatures(&self) -> &CreatureRegistry {
        &self.creatures
    }

    /// Returns the compiled [`BehaviorTreeRegistry`].
    #[must_use]
    pub const fn behaviors(&self) -> &BehaviorTreeRegistry {
        &self.behaviors
    }

    /// Returns the current point-in-time [`EngineStats`].
    #[must_use]
    pub fn stats(&self) -> EngineStats {
        EngineStats {
            tick: self.tick,
            loaded_chunks: self.voxels.len(),
            body_count: self.sim.bodies.len() + self.sim.terrain.motion().bodies.len(),
            player_count: self.players.len(),
            subscribed_clients: self.client_subscriptions.len(),
            script_count: self.processors_by_pos.len(),
            pending_persistence_chunks: self.pending_storage_chunks.len(),
        }
    }

    /// Computes the deterministic `blake3` digest of the live authoritative world state.
    #[must_use]
    pub fn compute_digest(&self) -> WorldDigest {
        let players: Vec<PlayerDigestInput<'_>> = self
            .players
            .values()
            .map(|p| PlayerDigestInput {
                player_id: p.player_id,
                name: &p.name,
                position: p.position,
                velocity: p.velocity,
                yaw: p.yaw,
                pitch: p.pitch,
            })
            .collect();
        compute_world_digest(&WorldDigestInputs {
            tick: self.tick,
            world_seed: self.config.world_seed,
            voxels: &self.voxels,
            unloaded: self.cold_chunks.entries(),
            bodies: &self.sim.bodies,
            terrain: &self.sim.terrain,
            players: &players,
            weather: &self.sim.weather,
            signals: &self.signals,
            power: &self.sim.power_grid,
            agriculture: &self.agriculture,
        })
    }

    /// Computes radial planetary gravitational acceleration (`m/s^2`) at `position` relative to
    /// the dominant planet's center (never hardcoded to a Cartesian axis).
    #[must_use]
    pub fn radial_gravity_at(&self, position: DVec3) -> DVec3 {
        AuthoritativeSimulation::radial_gravity_at(
            &self.active_planet,
            &self.config.simulation,
            position,
        )
    }

    /// Executes one deterministic 20 Hz (`dt = 0.05 s`) authoritative tick:
    ///
    /// 1. Player/actor commands & validation
    /// 2. Chunk streaming & eviction
    /// 3. Physics step (3 × 60 Hz substeps with radial gravity)
    /// 4. Simulation step (thermal, phase change, fluid, granular, burning, chemistry, weather)
    /// 5. Industry & script step
    /// 6. Immutable `CoW` snapshot publication (`RenderSnapshot`, `AudioSnapshot`, `ClientBroadcast`)
    /// 7. Persistence & WAL batching
    pub fn step_tick(&mut self, commands: Vec<EngineCommand>) -> TickOutputs {
        self.step_with_capacity(commands, true)
    }

    pub(crate) fn step_with_capacity(
        &mut self,
        commands: Vec<EngineCommand>,
        writable: bool,
    ) -> TickOutputs {
        let mut events = Vec::new();
        let mut voxel_changes = Vec::new();
        let mut dirty_masks: FxHashMap<ChunkCoord, L1DirtyMask> = FxHashMap::default();
        let mut unloaded_chunks = Vec::new();
        let mut script_outputs = Vec::new();
        let mut script_errors = Vec::new();

        self.tick = self.tick.saturating_add(1);
        let current_tick = self.tick;

        // 1. Player / actor commands.
        let batch_meta =
            self.process_command_batch(commands, &mut events, &mut voxel_changes, &mut dirty_masks);

        // 2. Chunk streaming & eviction.
        let (chunks_loaded, chunks_evicted) =
            self.step_streaming(&mut dirty_masks, &mut unloaded_chunks);

        // 3-5. Physics, voxel simulation, industry, and scripts.
        let stages = self.config.simulation.stages;
        let physics_bodies_stepped = if stages.contains(SimulationStages::PHYSICS) {
            self.step_physics()
        } else {
            0
        };
        let sim_voxel_updates = if stages.contains(SimulationStages::VOXEL_SIM) {
            self.step_simulation(&mut dirty_masks)
        } else {
            0
        };
        if stages.contains(SimulationStages::INDUSTRY) {
            self.step_industry(&mut dirty_masks);
        }
        let scripts_stepped = if stages.contains(SimulationStages::SCRIPTS) {
            self.step_scripts(
                &mut events,
                &mut voxel_changes,
                &mut dirty_masks,
                &mut script_outputs,
                &mut script_errors,
            )
        } else {
            0
        };
        if !self.fauna.creatures().is_empty() || !self.fauna.frozen_creatures().is_empty() {
            self.step_fauna(&mut voxel_changes, &mut dirty_masks);
        }

        self.collect_terrain_edits(&mut voxel_changes);

        // 6. Refresh CoW chunk cache ONLY for chunks dirtied this tick.
        let dirty_entries = self.refresh_cow_cache(&mut dirty_masks, &unloaded_chunks);

        // 7. Persistence / WAL batching (reuses CoW Arc handles).
        let persistence_batch = self.maybe_build_persistence_batch(
            batch_meta.force_flush,
            writable || batch_meta.shutdown_requested,
            &mut events,
        );
        let persistence_flushed = persistence_batch.is_some();

        // Build immutable snapshots for render, audio, and subscribed remote clients.
        let body_snapshots = self.snapshot_bodies();
        let player_snapshots = self.snapshot_players();
        let client_broadcasts = self.build_client_broadcasts(
            &voxel_changes,
            &dirty_entries,
            &unloaded_chunks,
            &body_snapshots,
            &player_snapshots,
            &script_outputs,
            &script_errors,
        );

        let summary = TickSummary {
            tick: current_tick,
            commands_processed: batch_meta.commands_processed,
            chunks_loaded,
            chunks_evicted,
            dirty_chunks: dirty_entries.len(),
            physics_bodies_stepped,
            sim_voxel_updates,
            scripts_stepped,
            client_broadcasts_emitted: client_broadcasts.len(),
            persistence_flushed,
        };

        let render_snapshot = RenderSnapshot {
            tick: current_tick,
            dirty_chunks: dirty_entries.into(),
            resident_chunks: self.snapshot_resident_chunks(),
            unloaded_chunks: unloaded_chunks.into(),
            bodies: body_snapshots,
            falling: self.sim.terrain.motion().bodies.as_slice().into(),
            players: player_snapshots,
            weather: self.snapshot_weather(),
            power: self.power_grid_snapshot(),
            camera: self.camera,
            summary,
        };
        let audio_snapshot = self.build_audio_snapshot();

        for query in batch_meta.deferred_queries {
            self.answer_query(query);
        }

        TickOutputs {
            summary,
            render_snapshot,
            audio_snapshot,
            client_broadcasts,
            events,
            persistence_batch,
            shutdown_requested: batch_meta.shutdown_requested,
            step_replies: batch_meta.step_replies,
        }
    }

    fn collect_terrain_edits(&mut self, changes: &mut Vec<VoxelChange>) {
        for pos in self.sim.terrain.drain_edits() {
            let (coord, _) = pos.to_chunk_and_local();
            if self.voxels.get_chunk(coord).is_some() {
                self.pending_storage_chunks.insert(coord);
                changes.push(VoxelChange {
                    pos,
                    material: self.voxels.get_voxel(pos).material,
                });
            }
        }
    }

    fn process_command_batch(
        &mut self,
        commands: Vec<EngineCommand>,
        events: &mut Vec<EngineEvent>,
        voxel_changes: &mut Vec<VoxelChange>,
        dirty_masks: &mut FxHashMap<ChunkCoord, L1DirtyMask>,
    ) -> CommandBatchMeta {
        let mut meta = CommandBatchMeta {
            commands_processed: commands.len(),
            ..CommandBatchMeta::default()
        };
        for command in commands {
            match command {
                EngineCommand::QueryChecksum { .. }
                | EngineCommand::QueryStats { .. }
                | EngineCommand::QueryVoxel { .. }
                | EngineCommand::QueryBody { .. }
                | EngineCommand::QueryPowerGrid { .. }
                | EngineCommand::QueryPowerNetworkAt { .. }
                | EngineCommand::QueryMachine { .. } => {
                    meta.deferred_queries.push(command);
                }
                EngineCommand::StepOnce { reply } => {
                    if let Some(tx) = reply {
                        meta.step_replies.push(tx);
                    }
                }
                EngineCommand::FlushPersistence => {
                    meta.force_flush = true;
                }
                EngineCommand::Shutdown => {
                    meta.force_flush = true;
                    meta.shutdown_requested = true;
                }
                other => {
                    self.apply_command(other, events, voxel_changes, dirty_masks);
                }
            }
        }
        meta
    }

    /// Computes the planetary [`GravityField`] matching this planet's authored SI mass and center.
    #[must_use]
    pub fn planetary_gravity_field(&self) -> GravityField {
        AuthoritativeSimulation::planetary_gravity_field(
            &self.active_planet,
            &self.config.simulation,
        )
    }

    /// Computes the spherical SOI [`PhysicsGravityField`] used for dynamic rigid-body integration.
    #[must_use]
    pub fn physics_gravity_field(&self) -> PhysicsGravityField {
        AuthoritativeSimulation::physics_gravity_field(&self.active_planet, &self.config.simulation)
    }

    fn refresh_cow_cache(
        &mut self,
        dirty_masks: &mut FxHashMap<ChunkCoord, L1DirtyMask>,
        unloaded_chunks: &[ChunkCoord],
    ) -> Vec<ChunkSnapshotEntry> {
        let storage_dirty = self.voxels.take_storage_dirty();
        self.pending_storage_chunks
            .extend(storage_dirty.iter().copied());
        self.modified_chunks.extend(storage_dirty.iter().copied());
        let world_dirty = self.voxels.take_render_dirty();
        let mut world_dirty_coords: Vec<ChunkCoord> = world_dirty.keys().copied().collect();
        world_dirty_coords.sort_unstable_by_key(|c| (c.x, c.y, c.z));
        for coord in world_dirty_coords {
            if self.voxels.get_chunk(coord).is_some()
                && let Some(mask) = world_dirty.get(&coord)
            {
                let entry = dirty_masks.entry(coord).or_insert(L1_DIRTY_EMPTY);
                l1_merge(entry, mask);
            }
        }

        let mut dirty_chunk_coords: Vec<ChunkCoord> = dirty_masks.keys().copied().collect();
        dirty_chunk_coords.sort_unstable_by_key(|c| (c.x, c.y, c.z));

        let mut dirty_entries = Vec::with_capacity(dirty_chunk_coords.len());
        for coord in dirty_chunk_coords {
            if let Some(chunk) = self.voxels.get_chunk(coord) {
                let arc_chunk = Arc::new(chunk.clone());
                self.cow_chunks.insert(coord, Arc::clone(&arc_chunk));
                let mask = dirty_masks.get(&coord).copied().unwrap_or(L1_DIRTY_ALL);
                dirty_entries.push(ChunkSnapshotEntry {
                    coord,
                    data: arc_chunk,
                    l1_dirty_mask: mask,
                });
            }
        }

        // Thermal and pressure writes can change physics without invalidating
        // any visible cells. Checkpoints still need the latest chunk contents.
        for coord in storage_dirty {
            if !dirty_masks.contains_key(&coord)
                && let Some(chunk) = self.voxels.get_chunk(coord)
            {
                self.cow_chunks.insert(coord, Arc::new(chunk.clone()));
            }
        }
        for &coord in unloaded_chunks {
            self.cow_chunks.remove(&coord);
        }

        dirty_entries
    }

    /// Answers a read-only query immediately without advancing the simulation tick.
    pub fn answer_query(&self, query: EngineCommand) {
        match query {
            EngineCommand::QueryChecksum { reply } => {
                let _ = reply.send(self.compute_digest());
            }
            EngineCommand::QueryStats { reply } => {
                let _ = reply.send(self.stats());
            }
            EngineCommand::QueryVoxel { pos, reply } => {
                let _ = reply.send(self.voxels.get_voxel(pos));
            }
            EngineCommand::QueryBody { body_id, reply } => {
                let snapshot = self.sim.bodies.get(body_id).map(body_to_snapshot);
                let _ = reply.send(snapshot);
            }
            EngineCommand::QueryPowerGrid { reply } => {
                let _ = reply.send(self.power_grid_snapshot());
            }
            EngineCommand::QueryPowerNetworkAt { pos, reply } => {
                let snapshot = self.power_grid_snapshot();
                let _ = reply.send(snapshot.network_at(pos).cloned());
            }
            EngineCommand::QueryMachine { pos, reply } => {
                let _ = reply.send(self.machines_state.get(&pos).cloned());
            }
            _ => {}
        }
    }

    fn restore_terrain(&mut self) -> Result<(), cosmos_storage::StorageError> {
        let Some(path) = &self.config.persistence.database_path else {
            return Ok(());
        };
        let db = cosmos_storage::StorageDatabase::open(path)?;
        let recovered = db.recover_world()?;
        self.tick = recovered.world_tick;
        self.voxels = recovered.world;
        self.sim.terrain.restore(recovered.falling);
        self.sim.terrain.placed = db.load_placed_voxels()?.into_iter().collect();
        let mut coords: Vec<_> = self.voxels.iter_chunks().map(|(&coord, _)| coord).collect();
        coords.sort_unstable_by_key(|c| (c.x, c.y, c.z));
        for coord in coords {
            self.modified_chunks.insert(coord);
            self.register_chunk(coord, true);
        }
        Ok(())
    }

    fn prewarm_spawn_area(&mut self) {
        if self.active_planet.spawn_point.is_none() {
            return;
        }
        let mut coords = GameWorld::spawn_area_chunk_coords(
            &self.active_planet,
            self.config.streaming.spawn_area,
        );
        coords.retain(|&coord| self.voxels.get_chunk(coord).is_none());
        coords.sort_unstable_by_key(|c| (c.x, c.y, c.z));
        let generated = generate_chunks_parallel(
            &self.active_planet,
            &self.biomes,
            &self.vegetation,
            &self.pois,
            coords,
        );
        for chunk in generated {
            let coord = chunk.coord();
            self.voxels.insert_chunk(chunk);
            self.register_chunk(coord, true);
        }
        self.voxels.clear_render_dirty();
    }

    fn register_chunk(&mut self, coord: ChunkCoord, snapshot: bool) {
        let chunk = self.voxels.get_chunk(coord).expect("just loaded");
        if scan_chunk_into_power_grid(
            chunk,
            &self.power_bindings,
            &self.materials,
            &self.machines,
            &mut self.sim.power_grid,
        ) {
            self.sim.active_chunks.activate(SimKind::Signal, coord);
        }
        if snapshot {
            self.cow_chunks.insert(coord, Arc::new(chunk.clone()));
        }
    }

    fn apply_command(
        &mut self,
        command: EngineCommand,
        events: &mut Vec<EngineEvent>,
        voxel_changes: &mut Vec<VoxelChange>,
        dirty_masks: &mut FxHashMap<ChunkCoord, L1DirtyMask>,
    ) {
        match command {
            EngineCommand::RegisterPlayer { .. }
            | EngineCommand::UnregisterPlayer { .. }
            | EngineCommand::MovePlayer { .. }
            | EngineCommand::SetCameraPose { .. }
            | EngineCommand::UpdateStreamCenter { .. } => {
                self.apply_player_command(command, events);
            }
            EngineCommand::SetVoxel { .. }
            | EngineCommand::PlaceVoxel { .. }
            | EngineCommand::RemoveVoxel { .. } => {
                self.apply_voxel_command(&command, events, voxel_changes, dirty_masks);
            }
            EngineCommand::SpawnBody { .. }
            | EngineCommand::DespawnBody { .. }
            | EngineCommand::ApplyBodyImpulse { .. }
            | EngineCommand::SetBodyVelocity { .. } => {
                self.apply_body_command(command);
            }
            EngineCommand::InstallScript { .. }
            | EngineCommand::SetScriptRunning { .. }
            | EngineCommand::RemoveScript { .. } => {
                self.apply_script_command(command, events);
            }
            EngineCommand::BindPowerMaterial { .. }
            | EngineCommand::RegisterPowerGenerator { .. }
            | EngineCommand::SetPowerGeneratorEnabled { .. }
            | EngineCommand::FuelPowerGenerator { .. }
            | EngineCommand::RegisterPowerConsumer { .. }
            | EngineCommand::RemovePowerNode { .. }
            | EngineCommand::SetSolarTimeOffset { .. } => {
                self.apply_power_command(&command, events);
            }
            EngineCommand::RegisterMachine { .. } | EngineCommand::RemoveMachine { .. } => {
                self.apply_machine_command(command);
            }
            EngineCommand::LoadChunk { coord } => self.explicit_load_queue.push(coord),
            EngineCommand::EvictChunk { coord } => self.explicit_evict_queue.push(coord),
            EngineCommand::ActivateSim { kind, coord } => {
                self.sim.active_chunks.activate(kind, coord);
            }
            EngineCommand::EmitAudioCue { cue } => self.pending_audio_cues.push(cue),
            EngineCommand::SubscribeClient {
                client_id,
                player_id,
                region,
            } => {
                self.client_subscriptions.insert(
                    client_id,
                    ClientSubscription {
                        player_id,
                        region,
                        known_chunks: FxHashSet::default(),
                    },
                );
            }
            EngineCommand::UnsubscribeClient { client_id } => {
                self.client_subscriptions.remove(&client_id);
            }
            EngineCommand::UpdateClientInterest { client_id, region } => {
                if let Some(sub) = self.client_subscriptions.get_mut(&client_id) {
                    sub.region = region;
                }
            }
            EngineCommand::FlushPersistence
            | EngineCommand::QueryChecksum { .. }
            | EngineCommand::QueryStats { .. }
            | EngineCommand::QueryVoxel { .. }
            | EngineCommand::QueryBody { .. }
            | EngineCommand::QueryPowerGrid { .. }
            | EngineCommand::QueryPowerNetworkAt { .. }
            | EngineCommand::QueryMachine { .. }
            | EngineCommand::StepOnce { .. }
            | EngineCommand::Shutdown => {}
        }
    }

    fn apply_player_command(&mut self, command: EngineCommand, events: &mut Vec<EngineEvent>) {
        match command {
            EngineCommand::RegisterPlayer {
                player_id,
                name,
                position,
            } => {
                self.players.insert(
                    player_id,
                    AuthoritativePlayer {
                        player_id,
                        name: name.clone(),
                        position,
                        velocity: Vec3::ZERO,
                        yaw: 0.0,
                        pitch: 0.0,
                        stream_center: None,
                    },
                );
                if self.primary_camera_player.is_none() {
                    self.primary_camera_player = Some(player_id);
                    self.camera.position = world_pos_to_dvec3(position);
                }
                self.pending_wal_events.push(EngineWalEvent::PlayerJoined {
                    tick: self.tick,
                    player_id: player_id.0,
                    name: name.clone(),
                });
                events.push(EngineEvent::PlayerJoined { player_id, name });
            }
            EngineCommand::UnregisterPlayer { player_id } => {
                if self.players.remove(&player_id).is_some() {
                    if self.primary_camera_player == Some(player_id) {
                        self.primary_camera_player =
                            self.players.keys().copied().min_by_key(|id| id.0);
                    }
                    self.pending_wal_events.push(EngineWalEvent::PlayerLeft {
                        tick: self.tick,
                        player_id: player_id.0,
                    });
                    events.push(EngineEvent::PlayerLeft { player_id });
                }
            }
            EngineCommand::MovePlayer {
                player_id,
                position,
                velocity,
                yaw,
                pitch,
            } => {
                if let Some(player) = self.players.get_mut(&player_id) {
                    player.position = position;
                    player.velocity = velocity;
                    player.yaw = yaw;
                    player.pitch = pitch;
                    if self.primary_camera_player == Some(player_id) {
                        self.camera.position = world_pos_to_dvec3(position);
                    }
                } else {
                    events.push(EngineEvent::CommandRejected {
                        player_id: Some(player_id),
                        reason: "cannot move unregistered player".to_owned(),
                    });
                }
            }
            EngineCommand::SetCameraPose {
                player_id,
                position,
                forward,
                up,
            } => {
                self.primary_camera_player = Some(player_id);
                self.camera = CameraSnapshot {
                    position,
                    forward: forward.normalize_or_zero(),
                    up: up.normalize_or_zero(),
                };
            }
            EngineCommand::UpdateStreamCenter {
                player_id,
                center,
                radius,
            } => {
                if let Some(player) = self.players.get_mut(&player_id) {
                    player.stream_center = Some((center, radius.max(0)));
                }
            }
            _ => {}
        }
    }

    fn apply_voxel_command(
        &mut self,
        command: &EngineCommand,
        events: &mut Vec<EngineEvent>,
        voxel_changes: &mut Vec<VoxelChange>,
        dirty_masks: &mut FxHashMap<ChunkCoord, L1DirtyMask>,
    ) {
        match *command {
            EngineCommand::SetVoxel { actor, pos, voxel } => {
                if let Some(player_id) = actor
                    && !self.within_player_reach(player_id, pos)
                {
                    events.push(EngineEvent::CommandRejected {
                        player_id: Some(player_id),
                        reason: "voxel mutation exceeds player reach".to_owned(),
                    });
                    return;
                }
                if voxel.material != 0 && self.sim.terrain.occupies(pos) {
                    events.push(EngineEvent::CommandRejected {
                        player_id: actor,
                        reason: "moving terrain occupies the placement".to_owned(),
                    });
                    return;
                }
                self.mutate_voxel(pos, voxel, voxel_changes, dirty_masks);
            }
            EngineCommand::PlaceVoxel {
                player_id,
                pos,
                material,
            } => {
                if !self.within_player_reach(player_id, pos) {
                    events.push(EngineEvent::CommandRejected {
                        player_id: Some(player_id),
                        reason: "place voxel exceeds player reach".to_owned(),
                    });
                    return;
                }
                if self.sim.terrain.occupies(pos) {
                    events.push(EngineEvent::CommandRejected {
                        player_id: Some(player_id),
                        reason: "moving terrain occupies the placement".to_owned(),
                    });
                    return;
                }
                self.place_material(
                    pos,
                    material,
                    Some(player_id),
                    events,
                    voxel_changes,
                    dirty_masks,
                );
            }
            EngineCommand::RemoveVoxel { player_id, pos } => {
                if !self.within_player_reach(player_id, pos) {
                    events.push(EngineEvent::CommandRejected {
                        player_id: Some(player_id),
                        reason: "remove voxel exceeds player reach".to_owned(),
                    });
                    return;
                }
                self.mutate_voxel(pos, Voxel::VACUUM, voxel_changes, dirty_masks);
            }
            _ => {}
        }
    }

    fn apply_body_command(&mut self, command: EngineCommand) {
        match command {
            EngineCommand::SpawnBody { mut body } => {
                if body.mass == 0.0 && !body.chunks.is_empty() {
                    body.recompute_mass_properties(&self.materials);
                }
                self.sim.bodies.insert(*body);
            }
            EngineCommand::DespawnBody { body_id } => {
                let _ = self.sim.bodies.remove(body_id);
            }
            EngineCommand::ApplyBodyImpulse { body_id, impulse } => {
                if let Some(body) = self.sim.bodies.get_mut(body_id)
                    && body.mass > 0.0
                {
                    body.velocity += impulse / body.mass;
                }
            }
            EngineCommand::SetBodyVelocity {
                body_id,
                velocity,
                angular_velocity,
            } => {
                if let Some(body) = self.sim.bodies.get_mut(body_id) {
                    body.velocity = velocity;
                    body.angular_velocity = angular_velocity;
                }
            }
            _ => {}
        }
    }

    fn apply_script_command(&mut self, command: EngineCommand, events: &mut Vec<EngineEvent>) {
        match command {
            EngineCommand::InstallScript {
                pos,
                id,
                chip,
                source,
                module,
                running,
            } => {
                let record = build_script_record(id, pos, chip, &source, &module, running);
                let instance = ProcessorInstance::new(id, pos, chip, source, module);
                match self
                    .script_runtime
                    .validate_and_upsert(&self.script_validator, instance)
                {
                    Ok(()) => {
                        if running {
                            let _ = self.script_runtime.start(id);
                        } else {
                            let _ = self.script_runtime.stop(id);
                        }
                        self.processors_by_pos
                            .insert(pos, ManagedProcessor { id, running });
                        self.pending_script_records.push(record);
                        self.pending_wal_events.push(EngineWalEvent::ScriptChanged {
                            tick: self.tick,
                            pos,
                            running,
                        });
                    }
                    Err(err) => {
                        events.push(EngineEvent::ScriptError {
                            pos,
                            error: err.to_string(),
                        });
                    }
                }
            }
            EngineCommand::SetScriptRunning { pos, running } => {
                if let Some(proc_state) = self.processors_by_pos.get_mut(&pos) {
                    let result = if running {
                        self.script_runtime.start(proc_state.id)
                    } else {
                        self.script_runtime.stop(proc_state.id)
                    };
                    if let Err(err) = result {
                        events.push(EngineEvent::ScriptError {
                            pos,
                            error: err.to_string(),
                        });
                    } else {
                        proc_state.running = running;
                        self.pending_wal_events.push(EngineWalEvent::ScriptChanged {
                            tick: self.tick,
                            pos,
                            running,
                        });
                    }
                }
            }
            EngineCommand::RemoveScript { pos } => {
                if let Some(removed) = self.processors_by_pos.remove(&pos) {
                    let _ = self.script_runtime.remove(removed.id);
                }
            }
            _ => {}
        }
    }

    fn apply_power_command(&mut self, command: &EngineCommand, events: &mut Vec<EngineEvent>) {
        match *command {
            EngineCommand::BindPowerMaterial { material, role } => {
                if let Some(role) = role {
                    self.power_bindings.bind(material, role);
                } else {
                    let _ = self.power_bindings.unbind(material);
                }
            }
            EngineCommand::RegisterPowerGenerator { pos, state } => {
                self.sim.power_grid.generators.insert(pos, state);
                let (chunk_coord, _) = pos.to_chunk_and_local();
                self.sim
                    .active_chunks
                    .activate(SimKind::Signal, chunk_coord);
            }
            EngineCommand::SetPowerGeneratorEnabled { pos, enabled } => {
                if let Some(gen_state) = self.sim.power_grid.generators.get_mut(&pos) {
                    gen_state.enabled = enabled;
                } else {
                    events.push(EngineEvent::CommandRejected {
                        player_id: None,
                        reason: "no registered generator at target position".to_owned(),
                    });
                }
            }
            EngineCommand::FuelPowerGenerator { pos, energy_joules } => {
                if !energy_joules.is_finite() || energy_joules <= 0.0 {
                    events.push(EngineEvent::CommandRejected {
                        player_id: None,
                        reason: "fuel energy must be finite and positive".to_owned(),
                    });
                    return;
                }
                let Some(gen_state) = self.sim.power_grid.generators.get_mut(&pos) else {
                    events.push(EngineEvent::CommandRejected {
                        player_id: None,
                        reason: "no registered generator at target position".to_owned(),
                    });
                    return;
                };
                if matches!(gen_state.kind, GeneratorKind::Solar { .. }) {
                    events.push(EngineEvent::CommandRejected {
                        player_id: None,
                        reason: "solar generators do not accept fuel".to_owned(),
                    });
                    return;
                }
                gen_state.insert_fuel(energy_joules);
            }
            EngineCommand::RegisterPowerConsumer { pos, consumer } => {
                self.sim.power_grid.consumers.insert(pos, consumer);
                let (chunk_coord, _) = pos.to_chunk_and_local();
                self.sim
                    .active_chunks
                    .activate(SimKind::Signal, chunk_coord);
            }
            EngineCommand::RemovePowerNode { pos } => {
                let _ = self.sim.power_grid.remove_node(pos);
                let (chunk_coord, _) = pos.to_chunk_and_local();
                self.sim
                    .active_chunks
                    .activate(SimKind::Signal, chunk_coord);
            }
            EngineCommand::SetSolarTimeOffset { offset_ticks } => {
                self.solar_time_offset_ticks = offset_ticks;
            }
            _ => {}
        }
    }

    fn apply_machine_command(&mut self, command: EngineCommand) {
        match command {
            EngineCommand::RegisterMachine {
                pos,
                machine_material,
                state,
                demand_watts,
            } => {
                let effective_demand = demand_watts.map_or_else(
                    || {
                        effective_machine_demand_watts(
                            &state,
                            machine_material,
                            &self.machines,
                            &self.recipes,
                        )
                    },
                    |w| if w.is_finite() { w.max(0.0) } else { 0.0 },
                );
                self.machines_state.insert(pos, state);
                self.machine_materials.insert(pos, machine_material);
                self.machine_work_accums.insert(pos, 0.0);
                if effective_demand > 0.0 {
                    self.sim.power_grid.consumers.insert(
                        pos,
                        PowerConsumer {
                            demand_watts: effective_demand,
                            active: true,
                        },
                    );
                    let (chunk_coord, _) = pos.to_chunk_and_local();
                    self.sim
                        .active_chunks
                        .activate(SimKind::Signal, chunk_coord);
                } else {
                    self.sim.power_grid.consumers.remove(&pos);
                    self.sim.power_grid.consumer_satisfaction.remove(&pos);
                }
            }
            EngineCommand::RemoveMachine { pos } => {
                self.machines_state.remove(&pos);
                self.machine_materials.remove(&pos);
                self.machine_work_accums.remove(&pos);
                self.sim.power_grid.consumers.remove(&pos);
                self.sim.power_grid.consumer_satisfaction.remove(&pos);
            }
            _ => {}
        }
    }

    fn within_player_reach(&self, player_id: PlayerId, target: WorldPos) -> bool {
        let Some(player) = self.players.get(&player_id) else {
            return false;
        };
        let dx = i64_to_f64(target.x - player.position.x);
        let dy = i64_to_f64(target.y - player.position.y);
        let dz = i64_to_f64(target.z - player.position.z);
        let dist_sq = dx.mul_add(dx, dy.mul_add(dy, dz * dz));
        dist_sq <= self.config.player_reach_metres * self.config.player_reach_metres
    }

    fn place_material(
        &mut self,
        pos: WorldPos,
        material: MaterialId,
        player_id: Option<PlayerId>,
        events: &mut Vec<EngineEvent>,
        voxel_changes: &mut Vec<VoxelChange>,
        dirty_masks: &mut FxHashMap<ChunkCoord, L1DirtyMask>,
    ) {
        if !self.restore_unloaded(pos.to_chunk_and_local().0) {
            return;
        }
        if player_id.is_none() && self.voxels.get_voxel(pos).material != 0 {
            events.push(EngineEvent::CommandRejected {
                player_id,
                reason: format!("script place target {pos:?} is occupied"),
            });
            return;
        }
        let Some(voxel) = self.planets.placement_voxel(
            &self.biomes,
            &self.materials,
            pos,
            material,
            self.voxels.get_voxel(pos),
        ) else {
            events.push(EngineEvent::CommandRejected {
                player_id,
                reason: format!("unknown placement material {material}"),
            });
            return;
        };
        self.sim.terrain.placed.insert(pos);
        self.mutate_voxel(pos, voxel, voxel_changes, dirty_masks);
    }

    fn mutate_voxel(
        &mut self,
        pos: WorldPos,
        voxel: Voxel,
        voxel_changes: &mut Vec<VoxelChange>,
        dirty_masks: &mut FxHashMap<ChunkCoord, L1DirtyMask>,
    ) {
        let (chunk_coord, local_pos) = pos.to_chunk_and_local();
        if !self.restore_unloaded(chunk_coord) {
            return;
        }
        let previous = self.voxels.set_voxel(pos, voxel);
        let prev_material = previous.material;
        if voxel.is_vacuum() {
            self.sim.terrain.placed.remove(&pos);
        }
        if self
            .config
            .simulation
            .stages
            .contains(SimulationStages::PHYSICS)
        {
            self.sim
                .terrain_edited(&mut self.voxels, &self.materials, pos, previous);
        }
        let mask = dirty_masks.entry(chunk_coord).or_insert(L1_DIRTY_EMPTY);
        l1_set_dirty(mask, local_pos);

        self.pending_storage_chunks.insert(chunk_coord);
        self.pending_wal_events.push(EngineWalEvent::VoxelMutated {
            tick: self.tick,
            pos,
            material: voxel.material,
        });
        voxel_changes.push(VoxelChange {
            pos,
            material: if voxel.material == 0 && voxel.fluid_level != 0 {
                voxel.fluid_type
            } else {
                voxel.material
            },
        });

        // Synchronize power-grid / machine attachment whenever a voxel's material changes.
        if prev_material != voxel.material {
            let was_builtin_wire = self
                .materials
                .get(prev_material)
                .is_some_and(|def| matches!(def.signal, SignalBehavior::Wire { .. }));
            let was_power_node = self.sim.power_grid.remove_node(pos);
            self.machines_state.remove(&pos);
            self.machine_work_accums.remove(&pos);
            self.machine_materials.remove(&pos);

            let attached = attach_voxel_to_power_grid(
                pos,
                voxel.material,
                &self.power_bindings,
                &self.materials,
                &self.machines,
                &mut self.sim.power_grid,
            );
            if was_builtin_wire || was_power_node || attached {
                self.sim
                    .active_chunks
                    .activate(SimKind::Signal, chunk_coord);
            }
        }

        // Wake relevant local simulation subsystems around mutated voxel.
        self.sim.activate_mutated_cell(pos);
        if !self.fauna.creatures().is_empty() {
            let _ = self.fauna.on_voxel_modified(pos);
        }
    }

    fn step_fauna(
        &mut self,
        voxel_changes: &mut Vec<VoxelChange>,
        dirty_masks: &mut FxHashMap<ChunkCoord, L1DirtyMask>,
    ) {
        let mut players: Vec<FaunaPlayerTarget> = self
            .players
            .values()
            .map(|p| FaunaPlayerTarget {
                id: p.player_id.0,
                position: p.position,
                armor: 0.0,
            })
            .collect();
        players.sort_unstable_by_key(|p| p.id);

        let frame = PlanetaryFrame::from(&self.active_planet);
        let sun = crate::power_net::sun_direction_for_planet(
            self.tick.wrapping_add(self.solar_time_offset_ticks),
            &self.active_planet,
            crate::config::TICK_RATE,
        );
        let report = self.fauna.step_tick(
            self.tick,
            TICK_DT_SECONDS,
            sun,
            scent_field(&self.active_planet, &self.sim.weather),
            &players,
            &mut self.voxels,
            &self.materials,
            &self.creatures,
            &frame,
        );
        if !report.lod.frozen_ids.is_empty() || !report.lod.restored_ids.is_empty() {
            self.fauna_persistence_dirty = true;
        }
        for (pos, voxel) in report.voxel_edits {
            let (chunk_coord, local_pos) = pos.to_chunk_and_local();
            let mask = dirty_masks.entry(chunk_coord).or_insert(L1_DIRTY_EMPTY);
            l1_set_dirty(mask, local_pos);
            self.pending_storage_chunks.insert(chunk_coord);
            voxel_changes.push(VoxelChange {
                pos,
                material: voxel.material,
            });
        }
    }

    fn step_streaming(
        &mut self,
        dirty_masks: &mut FxHashMap<ChunkCoord, L1DirtyMask>,
        unloaded_chunks: &mut Vec<ChunkCoord>,
    ) -> (usize, usize) {
        let stream_windows = self.collect_stream_windows();
        let to_load = self.select_chunks_to_load(&stream_windows);
        let chunks_loaded = self.load_chunk_batch(to_load, dirty_masks);
        let chunks_evicted = self.evict_requested_and_overflow(&stream_windows, unloaded_chunks);
        unloaded_chunks.sort_unstable_by_key(|c| (c.x, c.y, c.z));
        unloaded_chunks.dedup();
        (chunks_loaded, chunks_evicted)
    }

    fn collect_stream_windows(&self) -> Vec<(ChunkCoord, i32)> {
        let mut stream_windows: Vec<(ChunkCoord, i32)> = self
            .players
            .values()
            .filter_map(|p| p.stream_center)
            .collect();
        stream_windows.sort_unstable_by_key(|(c, r)| (c.x, c.y, c.z, *r));
        stream_windows
    }

    fn select_chunks_to_load(&mut self, stream_windows: &[(ChunkCoord, i32)]) -> Vec<ChunkCoord> {
        let mut to_load = Vec::new();
        let mut seen = FxHashSet::default();
        let budget = self.config.streaming.max_chunks_generated_per_tick;

        self.explicit_load_queue
            .sort_unstable_by_key(|c| (c.x, c.y, c.z));
        for coord in self.explicit_load_queue.drain(..) {
            if self.voxels.get_chunk(coord).is_none() && seen.insert(coord) {
                to_load.push(coord);
            }
        }

        for &(center, radius) in stream_windows {
            if to_load.len() >= budget {
                break;
            }
            let r_sq = i64::from(radius) * i64::from(radius);
            let mut candidates = Vec::new();
            for dz in -radius..=radius {
                for dy in -radius..=radius {
                    for dx in -radius..=radius {
                        let dist_sq = i64::from(dx) * i64::from(dx)
                            + i64::from(dy) * i64::from(dy)
                            + i64::from(dz) * i64::from(dz);
                        if dist_sq <= r_sq {
                            let coord = ChunkCoord {
                                x: center.x + dx,
                                y: center.y + dy,
                                z: center.z + dz,
                            };
                            if self.voxels.get_chunk(coord).is_none() && seen.insert(coord) {
                                candidates.push((dist_sq, coord));
                            }
                        }
                    }
                }
            }
            candidates.sort_unstable_by_key(|(d, c)| (*d, c.x, c.y, c.z));
            for (_, coord) in candidates {
                if to_load.len() >= budget {
                    break;
                }
                to_load.push(coord);
            }
        }

        to_load.truncate(budget);
        to_load
    }

    fn load_chunk_batch(
        &mut self,
        to_load: Vec<ChunkCoord>,
        dirty_masks: &mut FxHashMap<ChunkCoord, L1DirtyMask>,
    ) -> usize {
        let mut fresh = Vec::new();
        let mut count = 0;
        for coord in to_load {
            if self.cold_chunks.entries().contains_key(&coord) {
                if self.restore_unloaded(coord) {
                    count += 1;
                    dirty_masks.insert(coord, L1_DIRTY_ALL);
                }
            } else {
                fresh.push(coord);
            }
        }
        if fresh.is_empty() {
            return count;
        }
        for chunk in generate_chunks_parallel(
            &self.active_planet,
            &self.biomes,
            &self.vegetation,
            &self.pois,
            fresh,
        ) {
            let coord = chunk.coord();
            self.voxels.insert_chunk(chunk);
            self.register_chunk(coord, false);
            dirty_masks.insert(coord, L1_DIRTY_ALL);
            count += 1;
        }
        count
    }

    // Commands run before the streaming pass. Never let a write into an
    // unloaded chunk replace the rest of that chunk with empty cells.
    fn restore_unloaded(&mut self, coord: ChunkCoord) -> bool {
        match self.cold_chunks.take(coord, self.voxels.pool_mut()) {
            Ok(Some(chunk)) => {
                self.voxels.insert_chunk(chunk);
                self.register_chunk(coord, false);
                true
            }
            Ok(None) => true,
            Err(_) => false,
        }
    }

    fn evict_requested_and_overflow(
        &mut self,
        stream_windows: &[(ChunkCoord, i32)],
        unloaded_chunks: &mut Vec<ChunkCoord>,
    ) -> usize {
        let mut chunks_evicted = 0usize;
        self.explicit_evict_queue
            .sort_unstable_by_key(|c| (c.x, c.y, c.z));
        let explicit_evicts = std::mem::take(&mut self.explicit_evict_queue);
        for coord in explicit_evicts {
            if self.evict_chunk_safely(coord) {
                unloaded_chunks.push(coord);
                chunks_evicted += 1;
            }
        }

        if self.voxels.len() > self.config.streaming.max_resident_chunks
            && !stream_windows.is_empty()
        {
            let excess = self.voxels.len() - self.config.streaming.max_resident_chunks;
            let mut candidates: Vec<(i64, ChunkCoord)> = self
                .voxels
                .iter_chunks()
                .filter_map(|(&coord, _)| {
                    let min_dist_sq = stream_windows
                        .iter()
                        .map(|(center, _)| chunk_dist_sq(coord, *center))
                        .min()
                        .unwrap_or(i64::MAX);
                    let in_any_window = stream_windows.iter().any(|(center, radius)| {
                        chunk_dist_sq(coord, *center) <= i64::from(*radius) * i64::from(*radius)
                    });
                    if in_any_window {
                        None
                    } else {
                        Some((min_dist_sq, coord))
                    }
                })
                .collect();
            candidates.sort_unstable_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| (a.1.x, a.1.y, a.1.z).cmp(&(b.1.x, b.1.y, b.1.z)))
            });
            for (_, coord) in candidates.into_iter().take(excess) {
                if self.evict_chunk_safely(coord) {
                    unloaded_chunks.push(coord);
                    chunks_evicted += 1;
                }
            }
        }
        chunks_evicted
    }

    fn evict_chunk_safely(&mut self, coord: ChunkCoord) -> bool {
        if self.voxels.is_storage_dirty(coord) {
            self.pending_storage_chunks.insert(coord);
        }
        let Some(removed) = self.voxels.remove_chunk(coord) else {
            return false;
        };
        if self.pending_storage_chunks.contains(&coord) {
            self.modified_chunks.insert(coord);
        }
        if self.modified_chunks.contains(&coord) {
            self.cold_chunks.store(&removed);
        }
        self.voxels.recycle_chunk(removed);
        self.machines_state
            .retain(|pos, _| pos.to_chunk_and_local().0 != coord);
        self.machine_work_accums
            .retain(|pos, _| pos.to_chunk_and_local().0 != coord);
        self.machine_materials
            .retain(|pos, _| pos.to_chunk_and_local().0 != coord);
        self.sim.evict_chunk(coord);
        true
    }

    fn step_physics(&mut self) -> usize {
        self.sim.step_physics(
            &mut self.voxels,
            &self.materials,
            &self.active_planet,
            &self.config.simulation,
        )
    }

    fn step_simulation(&mut self, dirty_masks: &mut FxHashMap<ChunkCoord, L1DirtyMask>) -> usize {
        self.sim.step_voxel_simulation(
            &mut self.voxels,
            &self.materials,
            &self.active_planet,
            &self.config.simulation,
            self.config.world_seed,
            self.tick,
            self.players.values().map(|p| p.position),
            Some(dirty_masks),
        )
    }

    fn step_industry(&mut self, dirty_masks: &mut FxHashMap<ChunkCoord, L1DirtyMask>) {
        let solar_tick = self.tick.wrapping_add(self.solar_time_offset_ticks);
        let _ = self.sim.step_power_grid(
            &self.voxels,
            &self.materials,
            &self.active_planet,
            solar_tick,
            TICK_DT_SECONDS,
        );
        step_authoritative_machines(
            &mut self.machines_state,
            &mut self.machine_work_accums,
            &self.machine_materials,
            &self.sim.power_grid,
            &self.machines,
            &self.recipes,
            &self.items,
        );

        let agri_coords = sorted_active(&self.sim.active_chunks, SimKind::Agriculture);
        let _ = AuthoritativeSimulation::step_agriculture_chunks(
            &mut self.voxels,
            &mut self.agriculture,
            &agri_coords,
            &self.crops,
            &self.materials,
            self.config.simulation.agriculture,
            self.active_planet.center,
            Some(dirty_masks),
        );
    }

    fn step_scripts(
        &mut self,
        events: &mut Vec<EngineEvent>,
        voxel_changes: &mut Vec<VoxelChange>,
        dirty_masks: &mut FxHashMap<ChunkCoord, L1DirtyMask>,
        script_outputs: &mut Vec<(WorldPos, String)>,
        script_errors: &mut Vec<(WorldPos, String)>,
    ) -> usize {
        let mut active_ids: Vec<(ProcessorId, WorldPos)> = self
            .script_runtime
            .active_processors()
            .map(|(&id, inst)| (id, inst.pos))
            .collect();
        if active_ids.is_empty() {
            return 0;
        }
        active_ids.sort_unstable_by_key(|(id, pos)| (id.0, pos.x, pos.y, pos.z));

        let budgets = self
            .script_runtime
            .allocated_budgets(self.config.simulation.script_budget);

        let mut contexts = FxHashMap::default();
        for &(id, pos) in &active_ids {
            let voxel = self.voxels.get_voxel(pos);
            let ctx = ScriptTickContext {
                world_seed: self.config.world_seed,
                tick: self.tick,
                temperature_k: voxel.temperature_kelvin(),
                pressure_pa: voxel.pressure_pascal(),
                ..ScriptTickContext::default()
            };
            contexts.insert(id, ctx);
        }

        let mut results = self.script_runtime.tick(&budgets, contexts);
        results.sort_unstable_by_key(|result| match result {
            ScriptTickResult::Output(out) => (out.processor.0, out.pos.x, out.pos.y, out.pos.z),
            ScriptTickResult::Trap(trap) => (trap.processor.0, trap.pos.x, trap.pos.y, trap.pos.z),
        });

        let count = results.len();
        for result in results {
            match result {
                ScriptTickResult::Output(out) => {
                    for effect in out.effects {
                        self.apply_script_effect(
                            out.pos,
                            effect,
                            events,
                            voxel_changes,
                            dirty_masks,
                            script_outputs,
                        );
                    }
                }
                ScriptTickResult::Trap(trap) => {
                    script_errors.push((trap.pos, trap.error.clone()));
                    events.push(EngineEvent::ScriptError {
                        pos: trap.pos,
                        error: trap.error,
                    });
                }
            }
        }
        count
    }

    fn apply_script_effect(
        &mut self,
        origin: WorldPos,
        effect: ScriptEffect,
        events: &mut Vec<EngineEvent>,
        voxel_changes: &mut Vec<VoxelChange>,
        dirty_masks: &mut FxHashMap<ChunkCoord, L1DirtyMask>,
        script_outputs: &mut Vec<(WorldPos, String)>,
    ) {
        match effect {
            ScriptEffect::Print(text) => {
                script_outputs.push((origin, text.clone()));
                events.push(EngineEvent::ScriptOutput { pos: origin, text });
            }
            ScriptEffect::PlaceVoxel { offset, material } => {
                let target = WorldPos {
                    x: origin.x + i64::from(offset.dx),
                    y: origin.y + i64::from(offset.dy),
                    z: origin.z + i64::from(offset.dz),
                };
                if self.sim.terrain.occupies(target) {
                    events.push(EngineEvent::CommandRejected {
                        player_id: None,
                        reason: format!("script place target {target:?} is occupied"),
                    });
                    return;
                }
                self.place_material(target, material, None, events, voxel_changes, dirty_masks);
            }
            ScriptEffect::RemoveVoxel { offset } => {
                let target = WorldPos {
                    x: origin.x + i64::from(offset.dx),
                    y: origin.y + i64::from(offset.dy),
                    z: origin.z + i64::from(offset.dz),
                };
                self.mutate_voxel(target, Voxel::VACUUM, voxel_changes, dirty_masks);
            }
            _ => {}
        }
    }

    fn maybe_build_persistence_batch(
        &mut self,
        force_flush: bool,
        writable: bool,
        events: &mut Vec<EngineEvent>,
    ) -> Option<PersistenceBatch> {
        let dirty_count = self.pending_storage_chunks.len();
        let has_work = dirty_count > 0
            || !self.sim.terrain.motion().bodies.is_empty()
            || !self.pending_wal_events.is_empty()
            || !self.pending_script_records.is_empty()
            || self.fauna_persistence_dirty;
        if !has_work {
            return None;
        }

        let interval = self.config.persistence.flush_interval_ticks.max(1);
        let threshold_reached =
            dirty_count >= self.config.persistence.batch_policy.max_dirty_chunks;
        let interval_reached = self.tick.is_multiple_of(interval);

        if !self.deferred_flush && !force_flush && !threshold_reached && !interval_reached {
            return None;
        }
        self.deferred_flush = !writable;
        if !writable {
            return None;
        }

        let mut coords: Vec<ChunkCoord> = self.pending_storage_chunks.drain().collect();
        coords.sort_unstable_by_key(|c| (c.x, c.y, c.z));

        let mut dirty_chunks = Vec::new();
        let mut unloaded = Vec::new();
        for coord in coords {
            if let Some(packed) = self.cold_chunks.entries().get(&coord) {
                unloaded.push((coord, Arc::clone(packed)));
            } else if let Some(arc_chunk) = self.cow_chunks.get(&coord) {
                dirty_chunks.push((coord, Arc::clone(arc_chunk)));
            } else if let Some(chunk) = self.voxels.get_chunk(coord) {
                dirty_chunks.push((coord, Arc::new(chunk.clone())));
            }
        }

        let wal_events = std::mem::take(&mut self.pending_wal_events);
        let scripts = std::mem::take(&mut self.pending_script_records);
        let creatures = self.collect_creature_storage_records();
        self.fauna_persistence_dirty = false;

        events.push(EngineEvent::PersistenceDispatched {
            tick: self.tick,
            chunks: dirty_chunks.len() + unloaded.len(),
            wal_events: wal_events.len(),
        });

        Some(PersistenceBatch {
            tick: self.tick,
            dirty_chunks,
            unloaded,
            falling: self.sim.terrain.motion().clone(),
            placed: self.sim.terrain.placed_positions(),
            wal_events,
            scripts,
            creatures,
        })
    }

    fn collect_creature_storage_records(&self) -> Vec<CreatureRecord> {
        let mut records =
            Vec::with_capacity(self.fauna.creatures().len() + self.fauna.frozen_creatures().len());
        for entity in self.fauna.creatures().values() {
            let freeze = entity.to_freeze_record(self.tick);
            records.push(freeze.to_storage_record(
                entity.def.stats.speed,
                entity.def.senses.sight_range,
                entity.def.body_plan.variation,
            ));
        }
        for freeze in self.fauna.frozen_creatures().values() {
            if let Some(def) = self.creatures.get_by_name(&freeze.species_name) {
                records.push(freeze.to_storage_record(
                    def.stats.speed,
                    def.senses.sight_range,
                    def.body_plan.variation,
                ));
            }
        }
        records.sort_unstable_by_key(|r| r.id);
        records
    }

    fn snapshot_resident_chunks(&self) -> Arc<[(ChunkCoord, Arc<ChunkData>)]> {
        let mut entries: Vec<(ChunkCoord, Arc<ChunkData>)> = self
            .cow_chunks
            .iter()
            .map(|(&coord, arc)| (coord, Arc::clone(arc)))
            .collect();
        entries.sort_unstable_by_key(|(c, _)| (c.x, c.y, c.z));
        entries.into()
    }

    fn snapshot_bodies(&self) -> Arc<[BodyTransformSnapshot]> {
        const FAUNA_BODY_ID_OFFSET: u64 = 1_u64 << 48;
        const FAUNA_DEBRIS_ID_OFFSET: u64 = 1_u64 << 49;

        let mut list: Vec<BodyTransformSnapshot> = self
            .sim
            .bodies
            .iter()
            .map(|(_, b)| body_to_snapshot(b))
            .collect();
        for entity in self.fauna.creatures().values() {
            let mut snap = body_to_snapshot(&entity.body.physics_body);
            snap.body_id = FAUNA_BODY_ID_OFFSET | entity.id;
            list.push(snap);
        }
        for (idx, piece) in self.fauna.debris().iter().enumerate() {
            let mut snap = body_to_snapshot(&piece.body);
            snap.body_id = FAUNA_DEBRIS_ID_OFFSET | (idx as u64);
            list.push(snap);
        }
        list.sort_unstable_by_key(|b| b.body_id);
        list.into()
    }

    fn snapshot_players(&self) -> Arc<[PlayerSnapshot]> {
        let mut list: Vec<PlayerSnapshot> = self
            .players
            .values()
            .map(|p| PlayerSnapshot {
                player_id: p.player_id,
                name: p.name.clone(),
                position: p.position,
                velocity: p.velocity,
                yaw: p.yaw,
                pitch: p.pitch,
            })
            .collect();
        list.sort_unstable_by_key(|p| p.player_id.0);
        list.into()
    }

    fn snapshot_weather(&self) -> WeatherSnapshot {
        let mut winds: Vec<(ChunkCoord, Vec3)> = self
            .sim
            .weather
            .wind
            .iter()
            .map(|(&coord, &wind)| (coord, wind))
            .collect();
        winds.sort_unstable_by_key(|(c, _)| (c.x, c.y, c.z));
        WeatherSnapshot {
            chunk_winds: winds.into(),
        }
    }

    fn build_audio_snapshot(&mut self) -> AudioSnapshot {
        let listener_pos = self.camera.position;
        let listener_voxel_pos = dvec3_floor_to_world_pos(listener_pos);
        let listener_voxel = self.voxels.get_voxel(listener_voxel_pos);
        let local_pressure_pa = listener_voxel.pressure_pascal();
        let local_temperature_k = listener_voxel.temperature_kelvin();
        let medium = classify_acoustic_medium(listener_voxel, &self.materials);
        let listener_velocity = self
            .primary_camera_player
            .and_then(|id| self.players.get(&id))
            .map_or(Vec3::ZERO, |p| p.velocity);

        let sources: Vec<AudioSourceSnapshot> = self
            .pending_audio_cues
            .drain(..)
            .map(|cue| {
                let src_voxel = self
                    .voxels
                    .get_voxel(dvec3_floor_to_world_pos(cue.position));
                AudioSourceSnapshot {
                    cue_id: cue.cue_id,
                    sound_key: cue.sound_key,
                    position: cue.position,
                    velocity: cue.velocity,
                    gain: cue.gain,
                    pitch: cue.pitch,
                    local_pressure_pa: src_voxel.pressure_pascal(),
                }
            })
            .collect();

        AudioSnapshot {
            tick: self.tick,
            listener: AudioListenerSnapshot {
                position: listener_pos,
                forward: self.camera.forward,
                up: self.camera.up,
                velocity: listener_velocity,
                local_pressure_pa,
                local_temperature_k,
                medium,
            },
            sources: sources.into(),
        }
    }

    const fn time_sync(&self) -> Option<TimeSyncPayload> {
        if self
            .tick
            .is_multiple_of(self.config.time_sync_interval_ticks)
        {
            Some(TimeSyncPayload {
                server_tick: self.tick,
                server_unix_ms: self.config.epoch_unix_ms.saturating_add(
                    self.tick
                        .saturating_mul(crate::config::TICK_INTERVAL_MILLIS),
                ),
            })
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_client_broadcasts(
        &mut self,
        voxel_changes: &[VoxelChange],
        dirty_entries: &[ChunkSnapshotEntry],
        unloaded_chunks: &[ChunkCoord],
        body_transforms: &Arc<[BodyTransformSnapshot]>,
        players: &Arc<[PlayerSnapshot]>,
        script_outputs: &[(WorldPos, String)],
        script_errors: &[(WorldPos, String)],
    ) -> Vec<ClientBroadcast> {
        if self.client_subscriptions.is_empty() {
            return Vec::new();
        }

        let time_sync = self.time_sync();
        let mut client_ids: Vec<u64> = self.client_subscriptions.keys().copied().collect();
        client_ids.sort_unstable();

        let mut broadcasts = Vec::with_capacity(client_ids.len());
        for client_id in client_ids {
            let Some(sub) = self.client_subscriptions.get_mut(&client_id) else {
                continue;
            };
            let region = sub.region.clone();

            let filtered_changes: Vec<VoxelChange> = voxel_changes
                .iter()
                .filter(|change| {
                    let (chunk_coord, _) = change.pos.to_chunk_and_local();
                    chunk_in_region(chunk_coord, &region)
                })
                .cloned()
                .collect();

            let mut chunk_updates = Vec::new();
            let mut included_coords = FxHashSet::default();

            // Send dirty chunks inside interest region.
            for entry in dirty_entries {
                if chunk_in_region(entry.coord, &region) {
                    chunk_updates.push((entry.coord, Arc::clone(&entry.data)));
                    sub.known_chunks.insert(entry.coord);
                    included_coords.insert(entry.coord);
                }
            }

            // Send any newly-in-interest resident chunks that this client hasn't received yet.
            let mut resident_coords: Vec<ChunkCoord> = self.cow_chunks.keys().copied().collect();
            resident_coords.sort_unstable_by_key(|c| (c.x, c.y, c.z));
            for coord in resident_coords {
                if chunk_in_region(coord, &region)
                    && !sub.known_chunks.contains(&coord)
                    && included_coords.insert(coord)
                    && let Some(arc) = self.cow_chunks.get(&coord)
                {
                    chunk_updates.push((coord, Arc::clone(arc)));
                    sub.known_chunks.insert(coord);
                }
            }

            // Notify client of evicted or out-of-region chunks.
            let mut client_unloaded = Vec::new();
            for &coord in unloaded_chunks {
                if sub.known_chunks.remove(&coord) {
                    client_unloaded.push(coord);
                }
            }
            let out_of_region: Vec<ChunkCoord> = sub
                .known_chunks
                .iter()
                .copied()
                .filter(|&coord| !chunk_in_region(coord, &region))
                .collect();
            for coord in out_of_region {
                sub.known_chunks.remove(&coord);
                client_unloaded.push(coord);
            }
            client_unloaded.sort_unstable_by_key(|c| (c.x, c.y, c.z));
            client_unloaded.dedup();

            let filtered_outputs: Vec<(WorldPos, String)> = script_outputs
                .iter()
                .filter(|(pos, _)| chunk_in_region(pos.to_chunk_and_local().0, &region))
                .cloned()
                .collect();

            let filtered_errors: Vec<(WorldPos, String)> = script_errors
                .iter()
                .filter(|(pos, _)| chunk_in_region(pos.to_chunk_and_local().0, &region))
                .cloned()
                .collect();

            broadcasts.push(ClientBroadcast {
                tick: self.tick,
                client_id,
                player_id: sub.player_id,
                voxel_changes: filtered_changes,
                chunk_updates,
                unloaded_chunks: client_unloaded,
                body_transforms: Arc::clone(body_transforms),
                falling: self
                    .sim
                    .terrain
                    .motion()
                    .bodies
                    .iter()
                    .filter(|body| {
                        crate::terrain::occupied_positions(body)
                            .any(|pos| chunk_in_region(pos.to_chunk_and_local().0, &region))
                    })
                    .cloned()
                    .collect(),
                players: Arc::clone(players),
                time_sync,
                script_outputs: filtered_outputs,
                script_errors: filtered_errors,
            });
        }

        broadcasts
    }
}

fn sorted_active(active: &ActiveChunks, kind: SimKind) -> Vec<ChunkCoord> {
    let mut coords: Vec<ChunkCoord> = active.iter(kind).collect();
    coords.sort_unstable_by_key(|c| (c.x, c.y, c.z));
    coords
}

fn chunk_dist_sq(a: ChunkCoord, b: ChunkCoord) -> i64 {
    let dx = i64::from(a.x - b.x);
    let dy = i64::from(a.y - b.y);
    let dz = i64::from(a.z - b.z);
    dx * dx + dy * dy + dz * dz
}

fn chunk_in_region(coord: ChunkCoord, region: &SubscribeRegion) -> bool {
    let r = i64::from(region.radius);
    chunk_dist_sq(coord, region.center) <= r * r
}

#[expect(clippy::cast_precision_loss)]
const fn i64_to_f64(value: i64) -> f64 {
    value as f64
}

#[expect(clippy::cast_possible_truncation)]
const fn f64_floor_to_i64(value: f64) -> i64 {
    value.floor() as i64
}

const fn world_pos_to_dvec3(pos: WorldPos) -> DVec3 {
    DVec3::new(i64_to_f64(pos.x), i64_to_f64(pos.y), i64_to_f64(pos.z))
}

const fn dvec3_floor_to_world_pos(pos: DVec3) -> WorldPos {
    WorldPos {
        x: f64_floor_to_i64(pos.x),
        y: f64_floor_to_i64(pos.y),
        z: f64_floor_to_i64(pos.z),
    }
}

fn body_to_snapshot(body: &VoxelBody) -> BodyTransformSnapshot {
    BodyTransformSnapshot {
        body_id: body.id,
        position: body.position,
        rotation: body.rotation,
        velocity: body.velocity,
        angular_velocity: body.angular_velocity,
        mass_kg: body.mass,
        chunk_count: body.chunks.len(),
    }
}

fn classify_acoustic_medium(voxel: Voxel, materials: &MaterialRegistry) -> AcousticMediumKind {
    if voxel.fluid_level > 0 {
        return AcousticMediumKind::Liquid;
    }
    if voxel.material != 0 && materials[voxel.material].phase_at_293k == Phase::Solid {
        return AcousticMediumKind::Solid;
    }
    if voxel.is_vacuum() || voxel.pressure_pascal() <= 0.0 {
        AcousticMediumKind::Vacuum
    } else {
        AcousticMediumKind::Gas
    }
}

fn build_script_record(
    id: ProcessorId,
    pos: WorldPos,
    chip: ComputeChip,
    source: &ScriptSource,
    module: &ScriptModule,
    running: bool,
) -> ScriptRecord {
    let program = match module.language {
        ScriptLanguage::Python => ScriptProgram::Python(PythonSource {
            source_text: String::from_utf8_lossy(&source.source_code).into_owned(),
        }),
        ScriptLanguage::Wasm => ScriptProgram::Wasm(WasmComponent {
            component_bytes: module.wasm_bytes.clone().unwrap_or_default(),
        }),
    };
    // Never serialize native compiled Wasm caches into persisted records (AGENTS.md / spec 08).
    ScriptRecord {
        id: id.0,
        pos,
        chip,
        editor_buffer: source.source_code.clone(),
        program,
        disk_pages: Vec::new(),
        running,
    }
}

/// Converts a world coordinate to chunk coordinate (helper for streaming utilities).
///
/// # Panics
///
/// Panics if `pos` divides outside `i32` chunk-coordinate range.
#[must_use]
pub fn world_to_chunk_coord(pos: WorldPos) -> ChunkCoord {
    ChunkCoord {
        x: i32::try_from(pos.x.div_euclid(CHUNK_SIZE_I64))
            .expect("chunk x coordinate overflowed i32"),
        y: i32::try_from(pos.y.div_euclid(CHUNK_SIZE_I64))
            .expect("chunk y coordinate overflowed i32"),
        z: i32::try_from(pos.z.div_euclid(CHUNK_SIZE_I64))
            .expect("chunk z coordinate overflowed i32"),
    }
}

/// Computes local voxel offset within a chunk (0..32).
#[must_use]
pub fn world_to_local_pos(pos: WorldPos) -> LocalPos {
    let (_, local) = pos.to_chunk_and_local();
    debug_assert!(usize::from(local.x) < CHUNK_SIZE);
    local
}
