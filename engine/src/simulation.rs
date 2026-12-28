//! Unified deterministic authoritative simulation and physics stepper (`AuthoritativeSimulation`).
//!
//! Shared identically across [`crate::EngineWorld`] (dedicated 20 Hz game thread),
//! `cosmos-server` (dedicated headless server), and singleplayer/host sessions so all modes
//! execute the exact same `cosmos-physics` + `cosmos-simulate` + `cosmos-industry` tick.

mod footing;

use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::crop::CropRegistry;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::reaction::ReactionRegistry;
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_industry::{
    AgricultureConfig, AgricultureContext, ChunkAgriData, PowerGridState, PowerStepStats,
    step_agriculture_with_context,
};
use cosmos_physics::{
    BodyRegistry, CollisionMaterial, GravityField as PhysicsGravityField, GravitySource,
    VoxelWorldMedium,
};
use cosmos_planet::{PlanetDef, PlanetRegistry, VegetationRegistry, generator::surface_sampler};
use cosmos_simulate::{
    ActiveChunks, BurningState, BurningStepConfig, ClausiusClapeyronTable, FluidStepConfig,
    GRAVITATIONAL_CONSTANT, GranularStepConfig, GravityField as SimGravityField,
    PrecipitationEvent, PrecipitationKind, SimKind, ThermalState, WeatherPlanetParams,
    WeatherState, WeatherStepConfig, granular::step_granular_with_swaps,
    planetary_circulation_wind, step_burning_with_state, step_chemistry_with_materials,
    step_fluid_with_wakes, step_phase_change_with_state, step_thermal_with_state,
    step_weather_world,
};
use cosmos_voxel::{L1_DIRTY_ALL, L1DirtyMask, VoxelWorld};
use glam::DVec3;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::config::{
    DEFAULT_SURFACE_GRAVITY_MPS2, PHYSICS_SUBSTEP_DT_SECONDS, PHYSICS_SUBSTEPS, SimulationConfig,
};
use crate::error::EngineError;
use crate::power_net::{local_solar_sky_light, sun_direction_for_planet};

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
    /// Movable terrain and the ownership of player-built cells.
    pub terrain: crate::terrain::TerrainDynamics,
    // A fragment continues to fall on its own planet when an observer leaves it.
    terrain_gravity: PhysicsGravityField,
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
    /// Deposits made by the last weather step. Consumers use the weather tick to deduplicate them.
    pub precipitation: Vec<PrecipitationEvent>,
    /// Compiled pairwise chemical reactions (`assets/reactions.toml`).
    pub reactions: ReactionRegistry,
    /// Authoritative Union-Find electrical power grid state (`cosmos-industry`).
    pub power_grid: PowerGridState,
}

/// Sample the same tangent flow for weather effects and olfactory range.
pub(crate) fn surface_wind(
    weather: &WeatherState,
    planet: &PlanetDef,
    position: WorldPos,
) -> glam::Vec3 {
    if !planet.has_atmosphere || planet.altitude_m(position) >= planet.atmosphere_height {
        return glam::Vec3::ZERO;
    }
    let up = crate::power_net::local_radial_up(position, planet.center);
    let coord = position.to_chunk_and_local().0;
    let wind = weather.wind.get(&coord).copied().unwrap_or_else(|| {
        let params = AuthoritativeSimulation::weather_planet_params(planet);
        planetary_circulation_wind(up, params.spin_axis(), params)
    });
    wind - up * wind.dot(up)
}

impl AuthoritativeSimulation {
    /// Builds a fresh authoritative simulation state from compiled material definitions.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidConfig`] if `assets/reactions.toml` fails validation.
    pub fn new(
        materials: &MaterialRegistry,
        planet: &PlanetDef,
        biomes: &BiomeRegistry,
        vegetation: &VegetationRegistry,
        planets: &PlanetRegistry,
        config: &SimulationConfig,
    ) -> Result<Self, EngineError> {
        let reactions = cosmos_compiled_assets::reactions();
        reactions
            .validate_against_materials(materials)
            .map_err(|err| EngineError::InvalidConfig(format!("validate reactions.toml: {err}")))?;
        let clausius_clapeyron = ClausiusClapeyronTable::from_materials(materials);
        Ok(Self {
            bodies: BodyRegistry::new(),
            terrain: crate::terrain::TerrainDynamics::new(materials, vegetation),
            terrain_gravity: Self::gravity_field(planets.iter(), config),
            active_chunks: ActiveChunks::new(),
            thermal_state: ThermalState::new(),
            clausius_clapeyron,
            burning_state: BurningState::new(),
            weather: Self::initial_weather(planet, biomes, materials),
            precipitation: Vec::new(),
            reactions,
            power_grid: PowerGridState::default(),
        })
    }

    fn initial_weather(
        planet: &PlanetDef,
        biomes: &BiomeRegistry,
        materials: &MaterialRegistry,
    ) -> WeatherState {
        if !planet.has_atmosphere || materials.id_of("water") != Some(planet.sea_material) {
            return WeatherState::new();
        }
        let params = Self::weather_planet_params(planet);
        let sample = surface_sampler(planet, biomes);
        WeatherState::from_climate(params.spin_axis(), |dir| {
            let habitat = sample(dir.as_dvec3().to_array());
            // Equal weighting of the regional precipitation climatology and
            // local humidity retains both rain belts and dry pockets within them.
            f32::midpoint(habitat.biome.precipitation, habitat.moisture)
                * params.saturation_threshold_kg_m2
        })
    }

    /// Rebuild the circulation grid when crossing into a new planet's gravity well.
    pub fn enter_atmosphere(
        &mut self,
        planet: &PlanetDef,
        biomes: &BiomeRegistry,
        materials: &MaterialRegistry,
    ) {
        self.weather = Self::initial_weather(planet, biomes, materials);
        self.precipitation.clear();
        for coord in self.active_chunks.sorted_morton(SimKind::Weather) {
            self.active_chunks.deactivate(SimKind::Weather, coord);
        }
    }

    /// Local horizontal wind in m/s, including large-scale circulation before the first update.
    #[must_use]
    pub fn surface_wind(&self, planet: &PlanetDef, position: WorldPos) -> glam::Vec3 {
        surface_wind(&self.weather, planet, position)
    }

    /// Wake the solvers affected by a mutation, including slopes at chunk seams.
    pub fn activate_mutated_cell(&mut self, pos: WorldPos) {
        let (coord, local) = pos.to_chunk_and_local();
        self.active_chunks.activate(SimKind::Thermal, coord);
        self.active_chunks.activate(SimKind::Fluid, coord);
        self.active_chunks
            .activate_with_boundary_neighbors(SimKind::Granular, coord, local);
        self.active_chunks.activate(SimKind::Burning, coord);
        self.active_chunks.activate(SimKind::Chemistry, coord);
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
        self.power_grid.evict_chunk(coord);
        for kind in [
            SimKind::Thermal,
            SimKind::Fluid,
            SimKind::Granular,
            SimKind::Burning,
            SimKind::Chemistry,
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
        Self::gravity_field(std::iter::once(planet), sim_cfg)
    }

    fn gravity_field<'a>(
        planets: impl Iterator<Item = &'a PlanetDef>,
        sim_cfg: &SimulationConfig,
    ) -> PhysicsGravityField {
        let mut field = PhysicsGravityField::new();
        for (id, planet) in (1..).zip(planets) {
            let mass = Self::effective_planet_mass_kg(planet, sim_cfg);
            if mass > 0.0 {
                field.insert(GravitySource::new(
                    id,
                    world_pos_to_dvec3(planet.center),
                    mass,
                    i64_to_f64(planet.radius.max(1)),
                ));
            }
        }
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
            atmosphere_height_m: if planet.has_atmosphere {
                i64_to_f64(planet.atmosphere_height)
            } else {
                0.0
            },
            evaporation_rate_kg_m2_s: if planet.has_atmosphere && planet.sea_level.is_some() {
                defaults.evaporation_rate_kg_m2_s
            } else {
                0.0
            },
            axial_tilt_rad: planet.axial_tilt_rad,
            rotation_period_seconds: planet.rotation_period_seconds,
            ..defaults
        }
    }

    /// Reactivate solvers adjacent to a changed cell, including chunk seams.
    pub fn wake_voxel_simulation(
        &mut self,
        voxels: &VoxelWorld,
        materials: &MaterialRegistry,
        pos: WorldPos,
        prev: Voxel,
    ) {
        use cosmos_core::direction::Direction;
        use cosmos_core::material::Phase;

        let next = voxels.get_voxel(pos);
        let (coord, local) = pos.to_chunk_and_local();
        let is_liquid_id = |id: MaterialId| {
            materials
                .get(id)
                .is_some_and(|def| matches!(def.phase_at_293k, Phase::Liquid))
        };
        let is_granular_id = |id: MaterialId| materials.get(id).is_some_and(|def| def.granular);

        let mut wake_fluid = is_liquid_id(prev.fluid_type)
            || is_liquid_id(next.fluid_type)
            || is_liquid_id(prev.material)
            || is_liquid_id(next.material);
        let mut wake_granular = is_granular_id(prev.material) || is_granular_id(next.material);

        // Removing a solid block can unseal an adjacent liquid body or undermine granular sand/gravel.
        if prev.material != 0 && next.material == 0 {
            for dir in Direction::all() {
                let n_pos = dir.surface_offset(pos, 0, 1, 0);
                let neighbor = voxels.get_voxel(n_pos);
                if (neighbor.fluid_level > 0 && is_liquid_id(neighbor.fluid_type))
                    || is_liquid_id(neighbor.material)
                {
                    wake_fluid = true;
                }
                if is_granular_id(neighbor.material) {
                    wake_granular = true;
                }
            }
        }

        if wake_fluid {
            self.active_chunks
                .activate_with_boundary_neighbors(SimKind::Fluid, coord, local);
        }
        if wake_granular {
            self.active_chunks
                .activate_with_boundary_neighbors(SimKind::Granular, coord, local);
        }

        let is_hot_or_phase_active = |voxel: Voxel| {
            let has_matter = voxel.material != 0 || voxel.fluid_level > 0;
            let temp = voxel.temperature_kelvin();
            // Ordinary temperate terrain is near equilibrium. Only wake the
            // thermal solver for freezing, heated or reactive material.
            (has_matter && temp > 0.0 && (temp > 340.0 || temp < 260.0))
                || [voxel.material, voxel.fluid_type]
                    .into_iter()
                    .any(|id| matches!(materials.name_of(id), Some("lava" | "fire" | "furnace")))
        };
        if is_hot_or_phase_active(prev) || is_hot_or_phase_active(next) {
            self.active_chunks
                .activate_with_boundary_neighbors(SimKind::Thermal, coord, local);
            self.active_chunks
                .activate_with_boundary_neighbors(SimKind::Chemistry, coord, local);
            self.active_chunks
                .activate_with_boundary_neighbors(SimKind::Burning, coord, local);
        }
    }

    /// Re-evaluate support after a local, scripted or player terrain edit.
    pub fn terrain_edited(
        &mut self,
        voxels: &mut VoxelWorld,
        materials: &MaterialRegistry,
        pos: WorldPos,
        previous: Voxel,
    ) {
        self.wake_voxel_simulation(voxels, materials, pos, previous);
        self.check_support(voxels, materials, pos, previous.material);
    }

    fn check_support(
        &mut self,
        voxels: &mut VoxelWorld,
        materials: &MaterialRegistry,
        pos: WorldPos,
        previous: MaterialId,
    ) {
        if let Some(source) = self
            .terrain_gravity
            .dominant_source(world_pos_to_dvec3(pos) + DVec3::splat(0.5))
        {
            let start = self.terrain.changes().len();
            self.terrain.edit(
                voxels,
                materials,
                crate::terrain::floor(source.center),
                pos,
                previous,
            );
            self.wake_terrain(voxels, materials, start);
        }
    }

    fn wake_terrain(&mut self, voxels: &VoxelWorld, materials: &MaterialRegistry, start: usize) {
        for i in start..self.terrain.changes().len() {
            let (pos, previous) = self.terrain.changes()[i];
            let (coord, local) = pos.to_chunk_and_local();
            self.thermal_state.clear_voxel(coord, local);
            self.thermal_state.invalidate_chunk(coord);
            // A distant part of a severed crown can unseal water across a
            // chunk seam, outside the neighbourhood of the original cut.
            self.wake_voxel_simulation(voxels, materials, pos, previous);
            let cell = voxels.get_voxel(pos);
            if cell.fluid_level > 0
                && cosmos_simulate::fluid::is_gas_voxel(cell, cell.fluid_type, materials)
            {
                self.active_chunks
                    .activate_with_boundary_neighbors(SimKind::Fluid, coord, local);
            }
        }
    }

    /// Steps dynamic [`BodyRegistry`] integration and rotated-OBB + voxel collisions across
    /// 3 × 60 Hz substeps (`PHYSICS_SUBSTEPS`), returning the number of bodies stepped.
    pub fn step_physics(
        &mut self,
        voxels: &mut VoxelWorld,
        materials: &MaterialRegistry,
        planet: &PlanetDef,
        sim_cfg: &SimulationConfig,
    ) -> usize {
        self.terrain.begin_tick();
        let count = self.bodies.len() + self.terrain.motion().bodies.len();
        if count == 0 {
            return 0;
        }
        let physics_gravity =
            (!self.bodies.is_empty()).then(|| Self::physics_gravity_field(planet, sim_cfg));
        let start = self.terrain.changes().len();
        for _substep in 0..PHYSICS_SUBSTEPS {
            self.terrain.advance(
                voxels,
                materials,
                &self.terrain_gravity,
                PHYSICS_SUBSTEP_DT_SECONDS,
            );
            let Some(gravity) = &physics_gravity else {
                continue;
            };
            let medium = VoxelWorldMedium::new(voxels, materials, DVec3::ZERO);
            let material = CollisionMaterial::default();
            self.bodies
                .integrate_all(PHYSICS_SUBSTEP_DT_SECONDS, gravity, Some(&medium));
            let _ = self.bodies.step_collisions(Some(voxels), material);
        }
        self.wake_terrain(voxels, materials, start);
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
        observers: impl Iterator<Item = WorldPos>,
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
        let weather_due = tick.is_multiple_of(sim_cfg.weather_interval_ticks.max(1));
        if weather_due && planet.has_atmosphere {
            for position in observers {
                if planet.altitude_m(position) < planet.atmosphere_height {
                    let coord = planet.exterior_position(position).to_chunk_and_local().0;
                    if voxels.get_chunk(coord).is_some() {
                        self.active_chunks.activate(SimKind::Weather, coord);
                    }
                }
            }
        }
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
            for (pos, solid) in self.thermal_state.take_melted() {
                self.terrain.record_edit(pos, solid);
                self.terrain_edited(voxels, materials, pos, solid);
            }
            if stats.updated_voxels + stats.convective_exchanges + phase.changed_voxels > 0 {
                mark_dirty_all(dirty_masks, &thermal_coords);
            } else {
                for &coord in &thermal_coords {
                    let _ =
                        self.active_chunks
                            .record_chunk_activity(SimKind::Thermal, coord, false);
                }
            }
        }

        let fluid_coords = sorted_active(&self.active_chunks, SimKind::Fluid);
        if !fluid_coords.is_empty() {
            let fluid_cfg = FluidStepConfig {
                gravity: sim_gravity,
                world_seed,
                ..sim_cfg.fluid
            };
            let (stats, cross_chunk_wakes) =
                step_fluid_with_wakes(voxels, &fluid_coords, materials, fluid_cfg, tick);
            let liquid_changed =
                stats.downward_moves + stats.lateral_equalizations + stats.density_swaps;
            let changed = liquid_changed + stats.pressure_equalizations + stats.gas_transfers;
            updates += changed;
            if changed > 0 {
                mark_dirty_all(dirty_masks, &fluid_coords);
            }
            for target_coord in cross_chunk_wakes {
                if voxels.get_chunk(target_coord).is_some() {
                    self.active_chunks.activate(SimKind::Fluid, target_coord);
                }
            }
            if liquid_changed == 0 && stats.gas_transfers == 0 {
                for &coord in &fluid_coords {
                    let _ = self
                        .active_chunks
                        .record_chunk_activity(SimKind::Fluid, coord, false);
                }
            }
        }

        updates
            + self.step_grains(
                voxels,
                materials,
                GranularStepConfig {
                    gravity: sim_gravity,
                    world_seed,
                    tick,
                },
            )
    }

    fn step_grains(
        &mut self,
        voxels: &mut VoxelWorld,
        materials: &MaterialRegistry,
        granular_cfg: GranularStepConfig,
    ) -> usize {
        if self.active_chunks.iter(SimKind::Granular).next().is_none() {
            return 0;
        }
        let start = self.terrain.changes().len();
        let mut touched = FxHashSet::default();
        let stats = step_granular_with_swaps(
            voxels,
            &self.active_chunks,
            materials,
            granular_cfg,
            |from, to| {
                if !self.terrain.swap(from, to) {
                    return false;
                }
                let (a, src) = from.0.to_chunk_and_local();
                let (b, dest) = to.0.to_chunk_and_local();
                self.thermal_state.swap_voxels(a, src, b, dest);
                touched.extend([a, b]);
                true
            },
        );
        for &coord in &touched {
            self.thermal_state.invalidate_chunk(coord);
        }
        self.active_chunks
            .record_tick_results(SimKind::Granular, &touched);
        // Both endpoints go through VoxelWorld::set_voxel, which already
        // marks just the two affected render leaves, including seam crossings.
        // All accepted endpoints are disjoint. Re-evaluate the exchanged
        // cells after the proposals settle, excluding any new detachments.
        let end = self.terrain.changes().len();
        for i in start..end {
            let (pos, previous) = self.terrain.changes()[i];
            self.terrain_edited(voxels, materials, pos, previous);
        }
        stats.downward_swaps + stats.diagonal_swaps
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
            let changed =
                stats.active_burning_voxels + stats.ignited_neighbors + stats.consumed_voxels;
            updates += changed;
            for (pos, fuel) in self.burning_state.take_consumed() {
                self.terrain.record_edit(pos, fuel);
                self.terrain_edited(voxels, materials, pos, fuel);
            }
            if changed > 0 {
                mark_dirty_all(dirty_masks, &burning_coords);
                for &coord in &burning_coords {
                    self.active_chunks.activate(SimKind::Chemistry, coord);
                }
            } else {
                for &coord in &burning_coords {
                    self.active_chunks
                        .record_chunk_activity(SimKind::Burning, coord, false);
                }
            }
        }

        let reactive = sorted_active(&self.active_chunks, SimKind::Chemistry);
        if !reactive.is_empty() {
            let chem = step_chemistry_with_materials(voxels, &reactive, &self.reactions, materials);
            updates += chem.applied_reactions;
            if chem.applied_reactions > 0 {
                mark_dirty_all(dirty_masks, &reactive);
            } else {
                for &coord in &reactive {
                    self.active_chunks
                        .record_chunk_activity(SimKind::Chemistry, coord, false);
                }
            }
        }

        let weather_interval = sim_cfg.weather_interval_ticks.max(1);
        if tick.is_multiple_of(weather_interval) {
            let weather_coords: Vec<_> = self.active_chunks.iter(SimKind::Weather).collect();
            self.weather.wind.clear();
            self.weather.updraft.clear();
            let cfg = WeatherStepConfig {
                update_interval_ticks: weather_interval,
                planet: Some(Self::weather_planet_params(planet)),
                world_seed,
                ..sim_cfg.weather
            };
            let stats = step_weather_world(
                voxels,
                &weather_coords,
                materials,
                &mut self.weather,
                cfg,
                tick,
            );
            for coord in weather_coords {
                self.active_chunks.deactivate(SimKind::Weather, coord);
            }
            updates += stats.events.len();
            for event in &stats.events {
                let (coord, local) = event.pos.to_chunk_and_local();
                let kind = match event.kind {
                    PrecipitationKind::Rain => SimKind::Fluid,
                    PrecipitationKind::Snow | PrecipitationKind::Hail => SimKind::Granular,
                };
                self.active_chunks
                    .activate_with_boundary_neighbors(kind, coord, local);
                self.active_chunks
                    .activate_with_boundary_neighbors(SimKind::Thermal, coord, local);
                mark_dirty_all(dirty_masks, &[coord]);
            }
            self.precipitation = stats.events;
        }

        updates
    }

    /// Evaluates the authoritative Union-Find electrical power grid deterministically for one tick.
    ///
    /// Discovers connected networks across all active `SimKind::Signal` chunks plus every chunk
    /// containing a registered generator, consumer, or explicit wire; evaluates solar panels using
    /// radial local sun elevation and sky transmittance; burns fuel proportionally to load; and
    /// rebalances brownout satisfaction ratios.
    pub fn step_power_grid(
        &mut self,
        voxels: &VoxelWorld,
        materials: &MaterialRegistry,
        planet: &PlanetDef,
        solar_tick: u64,
        dt_seconds: f32,
    ) -> PowerStepStats {
        let mut active = sorted_active(&self.active_chunks, SimKind::Signal);
        if active.is_empty() && !self.power_grid.has_nodes() {
            self.power_grid.networks.clear();
            self.power_grid.node_networks.clear();
            self.power_grid.consumer_satisfaction.clear();
            self.power_grid.wire_emissions.clear();
            return PowerStepStats::default();
        }
        for &pos in self
            .power_grid
            .generators
            .keys()
            .chain(self.power_grid.consumers.keys())
            .chain(self.power_grid.extra_wires.iter())
        {
            active.push(pos.to_chunk_and_local().0);
        }
        active.sort_unstable_by_key(|c| (c.x, c.y, c.z));
        active.dedup();

        let sun_dir = sun_direction_for_planet(solar_tick, planet, crate::config::TICK_RATE);
        let planet_center = planet.center;
        self.power_grid.step_with_solar_fn(
            voxels,
            &active,
            materials,
            Some(planet_center),
            dt_seconds,
            |pos| local_solar_sky_light(pos, planet_center, sun_dir),
        )
    }

    /// Executes the shared deterministic agriculture growth pass over `active_coords`
    /// (sorted canonically by `(x, y, z)`).
    #[allow(clippy::implicit_hasher)]
    #[expect(
        clippy::too_many_arguments,
        reason = "shared simulation inputs plus planet-relative lighting"
    )]
    pub fn step_agriculture_chunks(
        voxels: &mut VoxelWorld,
        agriculture: &mut FxHashMap<ChunkCoord, ChunkAgriData>,
        active_coords: &[ChunkCoord],
        crops: &CropRegistry,
        materials: &MaterialRegistry,
        config: AgricultureConfig,
        planet_center: WorldPos,
        mut dirty_masks: Option<&mut FxHashMap<ChunkCoord, L1DirtyMask>>,
    ) -> usize {
        if active_coords.is_empty() {
            return 0;
        }
        let mut sorted = active_coords.to_vec();
        sorted.sort_unstable_by_key(|c| (c.x, c.y, c.z));
        sorted.dedup();
        let stats = step_agriculture_with_context(
            voxels,
            agriculture,
            &sorted,
            crops,
            materials,
            AgricultureContext {
                planet_center: Some(planet_center),
                lamp_emissions: None,
            },
            config,
        );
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

#[expect(clippy::cast_precision_loss)]
const fn i64_to_f64(value: i64) -> f64 {
    value as f64
}

pub(crate) const fn world_pos_to_dvec3(pos: WorldPos) -> DVec3 {
    DVec3::new(i64_to_f64(pos.x), i64_to_f64(pos.y), i64_to_f64(pos.z))
}
