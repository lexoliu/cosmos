//! Unified deterministic authoritative simulation and physics stepper (`AuthoritativeSimulation`).
//!
//! Shared identically across [`crate::EngineWorld`] (dedicated 20 Hz game thread),
//! `cosmos-server` (dedicated headless server), and singleplayer/host sessions so all modes
//! execute the exact same `cosmos-physics` + `cosmos-simulate` + `cosmos-industry` tick.

use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::crop::CropRegistry;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::reaction::ReactionRegistry;
use cosmos_industry::{AgricultureConfig, ChunkAgriData, step_agriculture};
use cosmos_physics::{
    BodyRegistry, CollisionMaterial, GravityField as PhysicsGravityField, GravitySource,
    VoxelWorldMedium,
};
use cosmos_planet::PlanetDef;
use cosmos_simulate::{
    ActiveChunks, BurningState, BurningStepConfig, ClausiusClapeyronTable, FluidStepConfig,
    GRAVITATIONAL_CONSTANT, GranularStepConfig, GravityField as SimGravityField, SimKind,
    ThermalState, WeatherPlanetParams, WeatherState, WeatherStepConfig, step_burning_with_state,
    step_chemistry_with_materials, step_fluid, step_granular_with_config,
    step_phase_change_with_state, step_thermal_with_state, step_weather_world,
};
use cosmos_voxel::{L1_DIRTY_ALL, L1DirtyMask, VoxelWorld};
use glam::DVec3;
use rustc_hash::FxHashMap;

use crate::config::{
    DEFAULT_SURFACE_GRAVITY_MPS2, PHYSICS_SUBSTEP_DT_SECONDS, PHYSICS_SUBSTEPS, SimulationConfig,
};
use crate::error::EngineError;

/// Summary counters produced by one authoritative physics + voxel simulation step.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SimulationStepReport {
    /// Number of dynamic [`cosmos_physics::VoxelBody`] instances integrated.
    pub physics_bodies_stepped: usize,
    /// Number of voxel mutations performed by thermal, phase, fluid, granular, burning,
    /// chemistry, and precipitation solvers.
    pub sim_voxel_updates: usize,
    /// Number of crop growth stage advances performed by agriculture.
    pub agriculture_advances: usize,
}

/// Authoritative physics and voxel-simulation state owned by a single simulation thread.
///
/// Combines [`BodyRegistry`], [`ActiveChunks`], [`ThermalState`], [`ClausiusClapeyronTable`],
/// [`BurningState`], [`WeatherState`], and [`ReactionRegistry`] under one deterministic stepping
/// API shared across singleplayer, hosted, and dedicated-server runtimes.
#[derive(Debug)]
pub struct AuthoritativeSimulation {
    /// Active multi-voxel dynamic rigid bodies (`cosmos-physics`).
    pub bodies: BodyRegistry,
    /// Active chunk schedule per simulation subsystem (`cosmos-simulate`).
    pub active_chunks: ActiveChunks,
    /// Sub-step thermal enthalpy/temperature state (`cosmos-simulate`).
    pub thermal_state: ThermalState,
    /// Precomputed Clausius-Clapeyron phase-change curves (`cosmos-simulate`).
    pub clausius_clapeyron: ClausiusClapeyronTable,
    /// Persistent per-voxel combustion progress and sub-quantum `CO2` accumulators.
    pub burning_state: BurningState,
    /// CPU-authoritative 3D planetary wind and 2D spherical cloud water-column field.
    pub weather: WeatherState,
    /// Compiled pairwise chemical reactions (`assets/reactions.toml`).
    pub reactions: ReactionRegistry,
}

impl AuthoritativeSimulation {
    /// Builds a fresh authoritative simulation state from compiled material definitions.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidConfig`] if `assets/reactions.toml` fails validation.
    pub fn new(materials: &MaterialRegistry) -> Result<Self, EngineError> {
        let reactions = cosmos_compiled_assets::reactions();
        reactions
            .validate_against_materials(materials)
            .map_err(|err| EngineError::InvalidConfig(format!("validate reactions.toml: {err}")))?;
        let clausius_clapeyron = ClausiusClapeyronTable::from_materials(materials);
        Ok(Self {
            bodies: BodyRegistry::new(),
            active_chunks: ActiveChunks::new(),
            thermal_state: ThermalState::new(),
            clausius_clapeyron,
            burning_state: BurningState::new(),
            weather: WeatherState::new(),
            reactions,
        })
    }

    /// Wakes all local voxel simulation subsystems affected by a mutation inside `coord`.
    pub fn activate_mutated_chunk(&mut self, coord: ChunkCoord) {
        self.active_chunks.activate(SimKind::Thermal, coord);
        self.active_chunks.activate(SimKind::Fluid, coord);
        self.active_chunks.activate(SimKind::Granular, coord);
        self.active_chunks.activate(SimKind::Burning, coord);
        self.active_chunks.activate(SimKind::Weather, coord);
        self.active_chunks
            .activate_neighbors_6(SimKind::Thermal, coord);
        self.active_chunks
            .activate_neighbors_6(SimKind::Fluid, coord);
    }

    /// Cleans up per-chunk simulation caches when `coord` is evicted from `VoxelWorld`.
    pub fn evict_chunk(&mut self, coord: ChunkCoord) {
        self.thermal_state.evict_chunk(coord);
        self.burning_state.evict_chunk(coord);
        self.weather.evict_chunk(coord);
        for kind in [
            SimKind::Thermal,
            SimKind::Fluid,
            SimKind::Granular,
            SimKind::Burning,
            SimKind::Signal,
            SimKind::Agriculture,
            SimKind::Logistics,
            SimKind::Weather,
        ] {
            self.active_chunks.deactivate(kind, coord);
        }
    }

    /// Computes effective planetary mass in kg for `planet`, honoring `sim_cfg.surface_gravity_mps2`
    /// overrides (e.g., `0.0` for microgravity or custom test gravity) and defaulting to
    /// `planet.mass_kg` when using standard planetary parameters.
    #[must_use]
    pub fn effective_planet_mass_kg(planet: &PlanetDef, sim_cfg: &SimulationConfig) -> f64 {
        if sim_cfg.surface_gravity_mps2 <= 0.0 {
            return 0.0;
        }
        if (sim_cfg.surface_gravity_mps2 - DEFAULT_SURFACE_GRAVITY_MPS2).abs() <= 1e-6
            && planet.mass_kg > 0.0
        {
            return planet.mass_kg;
        }
        let radius = i64_to_f64(planet.radius.max(1));
        sim_cfg.surface_gravity_mps2 * radius * radius / GRAVITATIONAL_CONSTANT
    }

    /// Builds the radial [`SimGravityField`] used by `cosmos-simulate` solvers.
    #[must_use]
    pub fn planetary_gravity_field(
        planet: &PlanetDef,
        sim_cfg: &SimulationConfig,
    ) -> SimGravityField {
        let mass_kg = Self::effective_planet_mass_kg(planet, sim_cfg);
        if mass_kg <= 0.0 {
            return SimGravityField::Microgravity;
        }
        SimGravityField::Planetary {
            center: planet.center,
            mass_kg,
        }
    }

    /// Builds the spherical SOI [`PhysicsGravityField`] used by `cosmos-physics` rigid bodies.
    #[must_use]
    pub fn physics_gravity_field(
        planet: &PlanetDef,
        sim_cfg: &SimulationConfig,
    ) -> PhysicsGravityField {
        let mut field = PhysicsGravityField::new();
        let mass_kg = Self::effective_planet_mass_kg(planet, sim_cfg);
        if mass_kg <= 0.0 {
            return field;
        }
        let center = world_pos_to_dvec3(planet.center);
        let radius_m = i64_to_f64(planet.radius.max(1));
        field.insert(GravitySource::new(1, center, mass_kg, radius_m));
        field
    }

    /// Computes radial gravitational acceleration (`m/s^2`) at `position` relative to `planet`.
    #[must_use]
    pub fn radial_gravity_at(
        planet: &PlanetDef,
        sim_cfg: &SimulationConfig,
        position: DVec3,
    ) -> DVec3 {
        let field = Self::physics_gravity_field(planet, sim_cfg);
        field.acceleration_at(position)
    }

    /// Derives [`WeatherPlanetParams`] from `planet`'s authored SI geometry and rotation.
    #[must_use]
    pub fn weather_planet_params(planet: &PlanetDef) -> WeatherPlanetParams {
        let defaults = WeatherPlanetParams::starter();
        WeatherPlanetParams {
            center: planet.center,
            radius_m: i64_to_f64(planet.radius.max(1)),
            atmosphere_height_m: i64_to_f64(planet.atmosphere_height.max(1)),
            axial_tilt_rad: planet.axial_tilt_rad,
            rotation_period_seconds: planet.rotation_period_seconds,
            ..defaults
        }
    }

    /// Steps dynamic [`BodyRegistry`] integration and rotated-OBB + voxel collisions across
    /// 3 × 60 Hz substeps (`PHYSICS_SUBSTEPS`), returning the number of bodies stepped.
    pub fn step_physics(
        &mut self,
        voxels: &VoxelWorld,
        materials: &MaterialRegistry,
        planet: &PlanetDef,
        sim_cfg: &SimulationConfig,
    ) -> usize {
        let count = self.bodies.len();
        if count == 0 {
            return 0;
        }
        let physics_gravity = Self::physics_gravity_field(planet, sim_cfg);
        let medium = VoxelWorldMedium::new(voxels, materials, DVec3::ZERO);
        let material = CollisionMaterial::default();

        for _substep in 0..PHYSICS_SUBSTEPS {
            self.bodies
                .integrate_all(PHYSICS_SUBSTEP_DT_SECONDS, &physics_gravity, Some(&medium));
            let _ = self.bodies.step_collisions(Some(voxels), material);
        }
        count
    }

    /// Steps all active `cosmos-simulate` subsystems (thermal, phase change, radial fluid/gas,
    /// radial granular, wind-coupled burning, pairwise chemistry, and CPU weather/precipitation).
    #[allow(clippy::too_many_arguments)]
    pub fn step_voxel_simulation(
        &mut self,
        voxels: &mut VoxelWorld,
        materials: &MaterialRegistry,
        planet: &PlanetDef,
        sim_cfg: &SimulationConfig,
        world_seed: u64,
        tick: u64,
        mut dirty_masks: Option<&mut FxHashMap<ChunkCoord, L1DirtyMask>>,
    ) -> usize {
        let sim_gravity = Self::planetary_gravity_field(planet, sim_cfg);
        let mut total_updates = self.step_thermal_fluid_granular(
            voxels,
            materials,
            sim_cfg,
            sim_gravity,
            world_seed,
            tick,
            &mut dirty_masks,
        );
        total_updates += self.step_burning_chemistry_weather(
            voxels,
            materials,
            planet,
            sim_cfg,
            world_seed,
            tick,
            &mut dirty_masks,
        );
        total_updates
    }

    #[allow(clippy::too_many_arguments)]
    fn step_thermal_fluid_granular(
        &mut self,
        voxels: &mut VoxelWorld,
        materials: &MaterialRegistry,
        sim_cfg: &SimulationConfig,
        sim_gravity: SimGravityField,
        world_seed: u64,
        tick: u64,
        dirty_masks: &mut Option<&mut FxHashMap<ChunkCoord, L1DirtyMask>>,
    ) -> usize {
        let mut updates = 0usize;

        let thermal_coords = sorted_active(&self.active_chunks, SimKind::Thermal);
        if !thermal_coords.is_empty() {
            let mut thermal_cfg = sim_cfg.thermal;
            thermal_cfg.world_seed = world_seed;
            thermal_cfg.tick = tick;
            thermal_cfg.gravity = sim_gravity;

            let stats = step_thermal_with_state(
                voxels,
                &mut self.thermal_state,
                &thermal_coords,
                materials,
                thermal_cfg,
            );
            updates += stats.updated_voxels + stats.convective_exchanges;
            let phase = step_phase_change_with_state(
                voxels,
                &mut self.thermal_state,
                &thermal_coords,
                materials,
                &self.clausius_clapeyron,
            );
            updates += phase.changed_voxels;
            if stats.updated_voxels + stats.convective_exchanges + phase.changed_voxels > 0 {
                mark_dirty_all(dirty_masks, &thermal_coords);
            }
        }

        let fluid_coords = sorted_active(&self.active_chunks, SimKind::Fluid);
        if !fluid_coords.is_empty() {
            let fluid_cfg = FluidStepConfig {
                gravity: sim_gravity,
                world_seed,
                ..sim_cfg.fluid
            };
            let stats = step_fluid(voxels, &fluid_coords, materials, fluid_cfg, tick);
            let changed = stats.downward_moves
                + stats.lateral_equalizations
                + stats.pressure_equalizations
                + stats.density_swaps
                + stats.gas_transfers;
            updates += changed;
            if changed > 0 {
                mark_dirty_all(dirty_masks, &fluid_coords);
                if stats.downward_moves + stats.lateral_equalizations > 0 {
                    wake_fluid_boundary_neighbors(
                        voxels,
                        materials,
                        &fluid_coords,
                        &mut self.active_chunks,
                    );
                }
            } else {
                for &coord in &fluid_coords {
                    let _ = self
                        .active_chunks
                        .record_chunk_activity(SimKind::Fluid, coord, false);
                }
            }
        }

        let granular_coords = sorted_active(&self.active_chunks, SimKind::Granular);
        if !granular_coords.is_empty() {
            let granular_cfg = GranularStepConfig {
                gravity: sim_gravity,
                world_seed,
                tick,
            };
            let stats =
                step_granular_with_config(voxels, &granular_coords, materials, granular_cfg);
            let changed = stats.downward_swaps + stats.diagonal_swaps;
            updates += changed;
            if changed > 0 {
                mark_dirty_all(dirty_masks, &granular_coords);
            } else {
                for &coord in &granular_coords {
                    let _ =
                        self.active_chunks
                            .record_chunk_activity(SimKind::Granular, coord, false);
                }
            }
        }

        updates
    }

    #[allow(clippy::too_many_arguments)]
    fn step_burning_chemistry_weather(
        &mut self,
        voxels: &mut VoxelWorld,
        materials: &MaterialRegistry,
        planet: &PlanetDef,
        sim_cfg: &SimulationConfig,
        world_seed: u64,
        tick: u64,
        dirty_masks: &mut Option<&mut FxHashMap<ChunkCoord, L1DirtyMask>>,
    ) -> usize {
        let mut updates = 0usize;

        let burning_coords = sorted_active(&self.active_chunks, SimKind::Burning);
        if !burning_coords.is_empty() {
            let burning_cfg = BurningStepConfig {
                world_seed,
                tick,
                ..sim_cfg.burning
            };
            let stats = step_burning_with_state(
                voxels,
                &burning_coords,
                materials,
                &mut self.burning_state,
                Some(&self.weather),
                burning_cfg,
            );
            let changed = stats.ignited_neighbors + stats.consumed_voxels;
            updates += changed;
            let chem =
                step_chemistry_with_materials(voxels, &burning_coords, &self.reactions, materials);
            updates += chem.applied_reactions;
            if changed + chem.applied_reactions > 0 {
                mark_dirty_all(dirty_masks, &burning_coords);
            }
        }

        let weather_interval = sim_cfg.weather_interval_ticks.max(1);
        if tick.is_multiple_of(weather_interval) {
            let weather_coords = sorted_active(&self.active_chunks, SimKind::Weather);
            if !weather_coords.is_empty() {
                let weather_cfg = WeatherStepConfig {
                    update_interval_ticks: weather_interval,
                    planet: Some(Self::weather_planet_params(planet)),
                    world_seed,
                    ..sim_cfg.weather
                };
                let weather_stats = step_weather_world(
                    voxels,
                    &weather_coords,
                    materials,
                    &mut self.weather,
                    weather_cfg,
                    tick,
                );
                let injected = weather_stats.rain_injected
                    + weather_stats.snow_injected
                    + weather_stats.hail_injected;
                updates += injected;
                if injected > 0 {
                    mark_dirty_all(dirty_masks, &weather_coords);
                }
            }
        }

        updates
    }

    /// Executes the shared deterministic agriculture growth pass over `active_coords`
    /// (sorted canonically by `(x, y, z)`).
    #[allow(clippy::implicit_hasher)]
    pub fn step_agriculture_chunks(
        voxels: &mut VoxelWorld,
        agriculture: &mut FxHashMap<ChunkCoord, ChunkAgriData>,
        active_coords: &[ChunkCoord],
        crops: &CropRegistry,
        materials: &MaterialRegistry,
        config: AgricultureConfig,
        mut dirty_masks: Option<&mut FxHashMap<ChunkCoord, L1DirtyMask>>,
    ) -> usize {
        if active_coords.is_empty() {
            return 0;
        }
        let mut sorted = active_coords.to_vec();
        sorted.sort_unstable_by_key(|c| (c.x, c.y, c.z));
        sorted.dedup();
        let stats = step_agriculture(voxels, agriculture, &sorted, crops, materials, config);
        if stats.stage_advances > 0 {
            mark_dirty_all(&mut dirty_masks, &sorted);
        }
        stats.stage_advances
    }
}

fn sorted_active(active: &ActiveChunks, kind: SimKind) -> Vec<ChunkCoord> {
    let mut coords: Vec<ChunkCoord> = active.iter(kind).collect();
    coords.sort_unstable_by_key(|c| (c.x, c.y, c.z));
    coords
}

fn mark_dirty_all(
    dirty_masks: &mut Option<&mut FxHashMap<ChunkCoord, L1DirtyMask>>,
    coords: &[ChunkCoord],
) {
    if let Some(masks) = dirty_masks.as_deref_mut() {
        for &coord in coords {
            masks.entry(coord).or_insert(L1_DIRTY_ALL);
        }
    }
}

/// Wakes adjacent chunks whenever a liquid voxel touches a chunk's outer face so
/// waterfalls and rivers propagate across chunk seams without eagerly simulating
/// idle neighbouring chunks.
fn wake_fluid_boundary_neighbors(
    voxels: &VoxelWorld,
    materials: &MaterialRegistry,
    fluid_coords: &[ChunkCoord],
    active_chunks: &mut ActiveChunks,
) {
    use cosmos_core::coord::{CHUNK_SIZE, LocalPos};
    use cosmos_core::material::Phase;

    let max_c = u8::try_from(CHUNK_SIZE - 1).expect("chunk size fits in u8");
    let is_liquid = |voxel: cosmos_core::voxel::Voxel| -> bool {
        voxel.material == 0
            && voxel.fluid_level > 0
            && materials
                .get(voxel.fluid_type)
                .is_some_and(|def| matches!(def.phase_at_293k, Phase::Liquid))
    };

    for &coord in fluid_coords {
        let Some(chunk) = voxels.get_chunk(coord) else {
            continue;
        };
        let mut face_mask = 0u8;
        for a in 0..=max_c {
            for b in 0..=max_c {
                if (face_mask & (1 << 0)) == 0 && is_liquid(chunk.get(LocalPos::new(max_c, a, b))) {
                    face_mask |= 1 << 0;
                }
                if (face_mask & (1 << 1)) == 0 && is_liquid(chunk.get(LocalPos::new(0, a, b))) {
                    face_mask |= 1 << 1;
                }
                if (face_mask & (1 << 2)) == 0 && is_liquid(chunk.get(LocalPos::new(a, max_c, b))) {
                    face_mask |= 1 << 2;
                }
                if (face_mask & (1 << 3)) == 0 && is_liquid(chunk.get(LocalPos::new(a, 0, b))) {
                    face_mask |= 1 << 3;
                }
                if (face_mask & (1 << 4)) == 0 && is_liquid(chunk.get(LocalPos::new(a, b, max_c))) {
                    face_mask |= 1 << 4;
                }
                if (face_mask & (1 << 5)) == 0 && is_liquid(chunk.get(LocalPos::new(a, b, 0))) {
                    face_mask |= 1 << 5;
                }
                if face_mask == 0b11_1111 {
                    break;
                }
            }
            if face_mask == 0b11_1111 {
                break;
            }
        }
        if face_mask != 0 {
            active_chunks.wake_boundary_faces(SimKind::Fluid, coord, face_mask);
        }
    }
}

#[expect(clippy::cast_precision_loss)]
const fn i64_to_f64(value: i64) -> f64 {
    value as f64
}

const fn world_pos_to_dvec3(pos: WorldPos) -> DVec3 {
    DVec3::new(i64_to_f64(pos.x), i64_to_f64(pos.y), i64_to_f64(pos.z))
}
