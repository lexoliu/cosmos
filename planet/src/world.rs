use cosmos_core::actor::VoxelView;
use cosmos_core::behavior::BehaviorTreeRegistry;
use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::creature::CreatureRegistry;
use cosmos_core::poi::PoiRegistry;
use cosmos_core::voxel::Voxel;
use cosmos_simulate::{ActiveChunks, SimKind};
use cosmos_voxel::archive::ChunkArchive;
use cosmos_voxel::packed::PackedChunk;
use cosmos_voxel::{ChunkData, EvictionReport, VoxelWorld};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::sync::Arc;

use crate::poi::{
    AnomalyFieldSample, OrbitalWreckTemplate, PoiChunkMetadata, orbital_wrecks_for_planet,
    poi_chunk_metadata, query_anomaly_field,
};
use crate::{PlanetDef, PlanetRegistry, VegetationRegistry, generate_chunk};

/// The block of chunks kept resident around the spawn point.
///
/// Horizontal and vertical reach are separate on purpose. The player stands on
/// the surface of a planet, so view distance is wanted sideways, while the
/// vertical column is solid rock a short way down and empty sky a short way up
/// — loading it as a cube spends most of its memory on chunks nobody can see.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpawnArea {
    horizontal_radius: u8,
    vertical_radius: u8,
}

impl SpawnArea {
    /// Widest area we will accept. Each chunk costs roughly a quarter of a
    /// megabyte of CPU voxel data, so the cap is what keeps a careless setting
    /// from exhausting memory before the LOD bands in spec 05 exist.
    pub const MAX_HORIZONTAL_RADIUS: u8 = 12;
    /// Widest vertical chunk reach we will accept around the spawn point.
    pub const MAX_VERTICAL_RADIUS: u8 = 6;

    /// Construct a validated [`SpawnArea`] with horizontal and vertical chunk
    /// radii.
    ///
    /// # Panics
    ///
    /// Panics if `horizontal_radius > Self::MAX_HORIZONTAL_RADIUS` or
    /// `vertical_radius > Self::MAX_VERTICAL_RADIUS`.
    #[must_use]
    pub const fn new(horizontal_radius: u8, vertical_radius: u8) -> Self {
        assert!(
            horizontal_radius <= Self::MAX_HORIZONTAL_RADIUS,
            "spawn area horizontal radius exceeds the supported maximum"
        );
        assert!(
            vertical_radius <= Self::MAX_VERTICAL_RADIUS,
            "spawn area vertical radius exceeds the supported maximum"
        );
        Self {
            horizontal_radius,
            vertical_radius,
        }
    }

    /// Horizontal radius in chunks.
    #[must_use]
    pub const fn horizontal_radius(self) -> i32 {
        self.horizontal_radius as i32
    }

    /// Vertical radius in chunks.
    #[must_use]
    pub const fn vertical_radius(self) -> i32 {
        self.vertical_radius as i32
    }

    /// How many chunks this area covers.
    #[must_use]
    pub const fn chunk_count(self) -> usize {
        let horizontal = (self.horizontal_radius as usize) * 2 + 1;
        let vertical = (self.vertical_radius as usize) * 2 + 1;
        horizontal * horizontal * vertical
    }

    /// Reach in voxels from the player to the edge of the loaded area, which is
    /// the distance at which terrain stops existing and the sky begins.
    #[must_use]
    pub const fn horizontal_reach_voxels(self) -> u32 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "CHUNK_SIZE is 32, well within u32"
        )]
        let chunk_size = cosmos_core::coord::CHUNK_SIZE as u32;
        (self.horizontal_radius as u32) * chunk_size
    }
}

/// Authoritative planet-backed voxel world bundling terrain, registries, and
/// simulation activation tracking.
#[derive(Debug)]
pub struct GameWorld {
    voxels: VoxelWorld,
    // Modified terrain outlives any one streamer (for example, when entering settings).
    unloaded: ChunkArchive,
    planets: PlanetRegistry,
    biomes: BiomeRegistry,
    vegetation: VegetationRegistry,
    pois: PoiRegistry,
    creatures: CreatureRegistry,
    behaviors: BehaviorTreeRegistry,
    active: ActiveChunks,
}

impl GameWorld {
    /// Construct a new [`GameWorld`] after cross-validating fauna and vegetation
    /// registries against biomes and POIs.
    ///
    /// # Panics
    ///
    /// Panics if any creature, biome, POI, or vegetation cross-reference is
    /// invalid.
    #[must_use]
    pub fn new(
        planets: PlanetRegistry,
        biomes: BiomeRegistry,
        vegetation: VegetationRegistry,
        pois: PoiRegistry,
        creatures: CreatureRegistry,
        behaviors: BehaviorTreeRegistry,
    ) -> Self {
        validate_fauna_registries(&biomes, &pois, &creatures, &behaviors);
        vegetation
            .validate_biomes(&biomes)
            .unwrap_or_else(|error| panic!("{error}"));
        Self {
            voxels: VoxelWorld::new(),
            unloaded: ChunkArchive::default(),
            planets,
            biomes,
            vegetation,
            pois,
            creatures,
            behaviors,
            active: ActiveChunks::new(),
        }
    }

    /// Chunks to load around the spawn point, ordered farthest-first so a
    /// consumer popping off the end fills in the player's immediate
    /// surroundings before the horizon.
    ///
    /// # Panics
    ///
    /// Panics if `planet.spawn_point` is `None`.
    #[must_use]
    pub fn spawn_area_chunk_coords(planet: &PlanetDef, area: SpawnArea) -> Vec<ChunkCoord> {
        let spawn = planet
            .spawn_point
            .expect("planet spawn point required for prewarm");
        let (spawn_chunk, _) = spawn.to_chunk_and_local();

        let horizontal = area.horizontal_radius();
        let vertical = area.vertical_radius();
        let mut coords = Vec::with_capacity(area.chunk_count());
        for dz in -horizontal..=horizontal {
            for dy in -vertical..=vertical {
                for dx in -horizontal..=horizontal {
                    coords.push(ChunkCoord {
                        x: spawn_chunk.x + dx,
                        y: spawn_chunk.y + dy,
                        z: spawn_chunk.z + dz,
                    });
                }
            }
        }

        // Squared chunk-space distance from the spawn chunk; descending, so the
        // nearest chunk is the last element.
        coords.sort_by_key(|coord| {
            let dx = i64::from(coord.x - spawn_chunk.x);
            let dy = i64::from(coord.y - spawn_chunk.y);
            let dz = i64::from(coord.z - spawn_chunk.z);
            std::cmp::Reverse(dx * dx + dy * dy + dz * dz)
        });
        coords
    }

    /// Number of resident chunks currently loaded in the voxel world.
    #[must_use]
    pub fn len(&self) -> usize {
        self.voxels.len()
    }

    /// Whether this holds nothing at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.voxels.is_empty()
    }

    /// Borrow the underlying [`VoxelWorld`].
    #[must_use]
    pub const fn voxels(&self) -> &VoxelWorld {
        &self.voxels
    }

    /// Mutably borrow the underlying [`VoxelWorld`].
    #[must_use]
    pub const fn voxels_mut(&mut self) -> &mut VoxelWorld {
        &mut self.voxels
    }

    /// Borrow the simulation [`ActiveChunks`] tracker.
    #[must_use]
    pub const fn active_chunks(&self) -> &ActiveChunks {
        &self.active
    }

    /// Planet definitions used to generate this world's resident chunks.
    #[must_use]
    pub const fn planets(&self) -> &PlanetRegistry {
        &self.planets
    }

    /// Borrow the loaded [`BiomeRegistry`].
    #[must_use]
    pub const fn biomes(&self) -> &BiomeRegistry {
        &self.biomes
    }

    /// Borrow the loaded [`VegetationRegistry`].
    #[must_use]
    pub const fn vegetation(&self) -> &VegetationRegistry {
        &self.vegetation
    }

    /// Borrow the loaded [`PoiRegistry`].
    #[must_use]
    pub const fn pois(&self) -> &PoiRegistry {
        &self.pois
    }

    /// Borrow the loaded [`CreatureRegistry`].
    #[must_use]
    pub const fn creatures(&self) -> &CreatureRegistry {
        &self.creatures
    }

    /// Borrow the loaded [`BehaviorTreeRegistry`].
    #[must_use]
    pub const fn behaviors(&self) -> &BehaviorTreeRegistry {
        &self.behaviors
    }

    /// Return the [`PlanetDef`] covering `coord`, if any.
    #[cfg(test)]
    #[must_use]
    pub fn active_planet_for_chunk(&self, coord: ChunkCoord) -> Option<&PlanetDef> {
        self.covering_planet(coord)
    }

    /// Local ambient `(temperature_k, pressure_pa)` at `world_pos` if it falls
    /// inside a planet's domain.
    #[must_use]
    pub fn local_ambient_at(&self, world_pos: WorldPos) -> Option<(f32, f32)> {
        self.planets.local_ambient_at(&self.biomes, world_pos)
    }

    /// Evaluate volumetric anomaly modifiers (`AntiGravity`, `Radiation`,
    /// `TemperatureExtreme`) at `world_pos`.
    #[must_use]
    pub fn query_anomaly_field(&self, world_pos: WorldPos) -> AnomalyFieldSample {
        let (coord, _) = world_pos.to_chunk_and_local();
        let Some(planet) = self.covering_planet(coord) else {
            return AnomalyFieldSample::default();
        };
        query_anomaly_field(planet, &self.pois, world_pos)
    }

    /// Collect deterministic POI loot container, guardian spawn, and anomaly
    /// metadata intersecting `coord`.
    #[must_use]
    pub fn poi_metadata_for_chunk(&self, coord: ChunkCoord) -> PoiChunkMetadata {
        let Some(planet) = self.covering_planet(coord) else {
            return PoiChunkMetadata::default();
        };
        poi_chunk_metadata(planet, &self.pois, coord)
    }

    /// Enumerate deterministic orbital shipwreck `VoxelBody` templates in
    /// vacuum orbit around `planet`.
    #[must_use]
    pub fn orbital_wrecks_for_planet(&self, planet: &PlanetDef) -> Vec<OrbitalWreckTemplate> {
        orbital_wrecks_for_planet(planet, &self.pois)
    }

    /// Modified chunks outside the resident set, including their physical overlays.
    #[must_use]
    pub const fn unloaded_chunks(&self) -> &FxHashMap<ChunkCoord, Arc<PackedChunk>> {
        self.unloaded.entries()
    }

    /// Keep changed terrain in the world and release its dense backing arrays.
    pub fn evict_chunks_where(
        &mut self,
        should_evict: impl FnMut(ChunkCoord) -> bool,
    ) -> EvictionReport {
        let Ok(report) = self
            .voxels
            .evict_chunks_where(should_evict, &mut self.unloaded);
        report
    }

    /// Insert terrain that cannot be regenerated from the seed. It must be
    /// archived on eviction even if no edits follow the load.
    pub fn insert_saved_chunk(&mut self, chunk: ChunkData) {
        let coord = chunk.coord();
        self.insert_generated_chunk(chunk);
        self.voxels.mark_storage_dirty(coord);
    }

    // A failed decode still owns the coordinate. Only an absent record
    // permits procedural generation or a write into previously empty space.
    fn needs_generation(&mut self, coord: ChunkCoord) -> bool {
        if self.voxels.get_chunk(coord).is_some() {
            return false;
        }
        match self.unloaded.take(coord, self.voxels.pool_mut()) {
            Ok(Some(chunk)) => self.insert_saved_chunk(chunk),
            Ok(None) => return true,
            Err(_) => {}
        }
        false
    }

    /// Ensure a chunk is resident, preferring edits to procedural terrain even
    /// when a simulation query gets there ahead of the background streamer.
    pub fn ensure_chunk(&mut self, coord: ChunkCoord) -> Option<&ChunkData> {
        if self.needs_generation(coord)
            && let Some(planet) = self.covering_planet(coord)
        {
            let chunk = generate_chunk(planet, &self.biomes, &self.vegetation, &self.pois, coord);
            self.insert_generated_chunk(chunk);
        }
        self.voxels.get_chunk(coord)
    }

    /// Restore edits first and generate the missing part of a subscription in
    /// parallel. The game thread commits results in the subscriber's order.
    pub fn ensure_chunks(&mut self, coords: &[ChunkCoord]) {
        self.populate(coords, None);
    }

    fn populate(&mut self, coords: &[ChunkCoord], planet: Option<&PlanetDef>) {
        let missing: Vec<_> = coords
            .iter()
            .copied()
            .filter(|&c| self.needs_generation(c))
            .collect();
        let chunks: Vec<_> = missing
            .into_par_iter()
            .filter_map(|coord| {
                let planet = planet.or_else(|| self.covering_planet(coord))?;
                Some(generate_chunk(
                    planet,
                    &self.biomes,
                    &self.vegetation,
                    &self.pois,
                    coord,
                ))
            })
            .collect();
        for chunk in chunks {
            self.insert_generated_chunk(chunk);
        }
    }

    /// Read the voxel at `world_pos`, lazily generating its chunk if needed.
    pub fn get_voxel_lazy(&mut self, world_pos: WorldPos) -> Voxel {
        let (coord, _) = world_pos.to_chunk_and_local();
        let _ = self.ensure_chunk(coord);
        self.voxels.get_voxel(world_pos)
    }

    /// Write `voxel` at `world_pos`, lazily generating its chunk if needed, and
    /// return the previous voxel value.
    pub fn set_voxel_lazy(&mut self, world_pos: WorldPos, voxel: Voxel) -> Voxel {
        let (coord, _) = world_pos.to_chunk_and_local();
        if self.ensure_chunk(coord).is_none() && self.unloaded_chunks().contains_key(&coord) {
            return self.voxels.get_voxel(world_pos);
        }
        self.voxels.set_voxel(world_pos, voxel)
    }

    /// Generate and insert all chunks in `area` around `planet`'s spawn point
    /// in parallel.
    pub fn prewarm_spawn_area(&mut self, planet: &PlanetDef, area: SpawnArea) {
        self.populate(&Self::spawn_area_chunk_coords(planet, area), Some(planet));
    }

    /// Insert a pre-generated [`ChunkData`] and activate simulation domains for
    /// non-uniform chunks.
    pub fn insert_generated_chunk(&mut self, chunk: ChunkData) {
        self.unloaded.invalidate(chunk.coord());
        self.register_generated_chunk(&chunk);
        if let Some(previous) = self.voxels.insert_chunk(chunk) {
            self.voxels.recycle_chunk(previous);
        }
    }

    fn register_generated_chunk(&mut self, chunk: &ChunkData) {
        let coord = chunk.coord();
        if !chunk.is_uniform() {
            self.active.activate(SimKind::Thermal, coord);
            self.active.activate(SimKind::Fluid, coord);
            self.active.activate(SimKind::Granular, coord);
            self.active.activate(SimKind::Burning, coord);
        }
    }

    fn covering_planet(&self, coord: ChunkCoord) -> Option<&PlanetDef> {
        self.planets.covering_planet(coord)
    }
}

impl PlanetRegistry {
    pub(crate) fn local_ambient_at(
        &self,
        biomes: &BiomeRegistry,
        pos: WorldPos,
    ) -> Option<(f32, f32)> {
        let planet = self.covering_planet(pos.to_chunk_and_local().0)?;
        Some(crate::generator::local_ambient_environment(
            planet, biomes, pos,
        ))
    }

    fn covering_planet(&self, coord: ChunkCoord) -> Option<&PlanetDef> {
        let chunk_center = coord.to_world_pos(cosmos_core::coord::LocalPos::new(16, 16, 16));
        self.iter().find(|planet| {
            #[expect(
                clippy::cast_precision_loss,
                reason = "planet-relative distances and radii fit within f64 52-bit mantissa"
            )]
            let (dx, dy, dz, max_radius) = (
                (chunk_center.x - planet.center.x) as f64,
                (chunk_center.y - planet.center.y) as f64,
                (chunk_center.z - planet.center.z) as f64,
                (planet.outer_atmosphere_radius() + 64) as f64,
            );
            dx.mul_add(dx, dy.mul_add(dy, dz * dz)) <= max_radius * max_radius
        })
    }
}

impl VoxelView for GameWorld {
    fn voxel_at(&self, pos: WorldPos) -> Voxel {
        self.voxels.get_voxel(pos)
    }
}

fn validate_fauna_registries(
    biomes: &BiomeRegistry,
    pois: &PoiRegistry,
    creatures: &CreatureRegistry,
    behaviors: &BehaviorTreeRegistry,
) {
    for creature in creatures.iter() {
        assert!(
            behaviors.get(&creature.behavior).is_some(),
            "creature {} references missing behavior tree {}",
            creature.name,
            creature.behavior
        );
    }
    for (_, biome) in biomes.iter() {
        for species in &biome.creature_species {
            assert!(
                creatures.get_by_name(species).is_some(),
                "biome {} references missing creature species {}",
                biome.name,
                species
            );
        }
    }
    for poi in pois.iter() {
        for spawn in &poi.creature_spawns {
            assert!(
                creatures.get_by_name(&spawn.species).is_some(),
                "poi {} references missing creature species {}",
                poi.name,
                spawn.species
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SpawnArea;
    use cosmos_core::behavior::BehaviorTreeRegistry;
    use cosmos_core::biome::BiomeRegistry;
    use cosmos_core::creature::CreatureRegistry;
    use cosmos_core::poi::PoiRegistry;

    use super::GameWorld;
    use crate::VegetationRegistry;
    use crate::planet::test_planets;

    fn biomes() -> BiomeRegistry {
        BiomeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/biomes.toml"
        )))
        .expect("parse biomes")
    }

    fn vegetation() -> VegetationRegistry {
        VegetationRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/vegetation.toml"
        )))
        .expect("parse vegetation")
    }

    fn pois() -> PoiRegistry {
        PoiRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/pois.toml"
        )))
        .expect("parse pois")
    }

    fn creatures() -> CreatureRegistry {
        CreatureRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/creatures.toml"
        )))
        .expect("parse creatures")
    }

    fn behaviors() -> BehaviorTreeRegistry {
        BehaviorTreeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/behavior_trees.toml"
        )))
        .expect("parse behavior trees")
    }

    #[test]
    fn prewarm_populates_spawn_region() {
        let registry = test_planets();
        let planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = GameWorld::new(
            registry,
            biomes(),
            vegetation(),
            pois(),
            creatures(),
            behaviors(),
        );
        world.prewarm_spawn_area(&planet, SpawnArea::new(1, 1));
        assert_eq!(world.len(), 27);

        // Repeated prewarming and overlapping subscriptions preserve both
        // resident and evicted changes at the same location.
        let spawn = planet.spawn_point.unwrap();
        let coord = spawn.to_chunk_and_local().0;
        let edited = world.get_voxel_lazy(spawn).with_temperature_kelvin(412.0);
        world.set_voxel_lazy(spawn, edited);
        world.voxels_mut().set_latent_heat_j(spawn, 9.5);
        world.prewarm_spawn_area(&planet, SpawnArea::new(1, 1));
        assert_eq!(world.voxels().get_voxel(spawn), edited);
        assert_eq!(world.evict_chunks_where(|_| true).flushed_chunks, 1);
        assert!(world.unloaded_chunks().contains_key(&coord));
        world.ensure_chunks(&GameWorld::spawn_area_chunk_coords(
            &planet,
            SpawnArea::new(1, 1),
        ));
        assert_eq!(world.len(), 27);
        assert!(world.unloaded_chunks().is_empty());
        assert_eq!(world.voxels().get_voxel(spawn), edited);
        assert_eq!(
            world.voxels().latent_heat_j(spawn).to_bits(),
            9.5_f32.to_bits()
        );
        assert!(world.voxels().is_storage_dirty(coord));
    }

    #[test]
    fn active_planet_lookup_matches_spawn_chunk() {
        let registry = test_planets();
        let planet = registry.get_by_name("start").expect("start planet").clone();
        let spawn = planet.spawn_point.expect("spawn");
        let (coord, _) = spawn.to_chunk_and_local();
        let world = GameWorld::new(
            registry,
            biomes(),
            vegetation(),
            pois(),
            creatures(),
            behaviors(),
        );
        let active = world
            .active_planet_for_chunk(coord)
            .expect("covering planet");
        assert_eq!(active.name, "start");
    }

    #[test]
    fn lazy_voxel_query_is_stable_across_bootstraps() {
        let registry_a = test_planets();
        let registry_b = test_planets();
        let planet_a = registry_a
            .get_by_name("start")
            .expect("start planet")
            .clone();
        let planet_b = registry_b
            .get_by_name("start")
            .expect("start planet")
            .clone();
        let spawn_a = planet_a.spawn_point.expect("spawn");
        let spawn_b = planet_b.spawn_point.expect("spawn");

        let mut world_a = GameWorld::new(
            registry_a,
            biomes(),
            vegetation(),
            pois(),
            creatures(),
            behaviors(),
        );
        let mut world_b = GameWorld::new(
            registry_b,
            biomes(),
            vegetation(),
            pois(),
            creatures(),
            behaviors(),
        );
        world_a.prewarm_spawn_area(&planet_a, SpawnArea::new(1, 1));
        world_b.prewarm_spawn_area(&planet_b, SpawnArea::new(1, 1));

        let voxel_a = world_a.get_voxel_lazy(spawn_a);
        let voxel_b = world_b.get_voxel_lazy(spawn_b);
        assert_eq!(voxel_a, voxel_b);
    }

    #[test]
    fn fauna_registries_are_exposed() {
        let registry = test_planets();
        let world = GameWorld::new(
            registry,
            biomes(),
            vegetation(),
            pois(),
            creatures(),
            behaviors(),
        );
        assert!(world.creatures().get_by_name("wolf").is_some());
        assert!(world.behaviors().get("territorial_guardian").is_some());
    }
}
