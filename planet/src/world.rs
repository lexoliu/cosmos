use cosmos_core::actor::VoxelView;
use cosmos_core::behavior::BehaviorTreeRegistry;
use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::creature::CreatureRegistry;
use cosmos_core::poi::PoiRegistry;
use cosmos_core::voxel::Voxel;
use cosmos_simulate::{ActiveChunks, SimKind};
use cosmos_voxel::{ChunkData, VoxelWorld};

use crate::poi::{
    AnomalyFieldSample, OrbitalWreckTemplate, PoiChunkMetadata, orbital_wrecks_for_planet,
    poi_chunk_metadata, query_anomaly_field,
};
use crate::{
    PlanetDef, PlanetRegistry, VegetationRegistry, generate_chunk, generate_chunks_parallel,
};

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
        let (coord, _) = world_pos.to_chunk_and_local();
        let planet = self.covering_planet(coord)?;
        Some(crate::generator::local_ambient_environment(
            planet,
            &self.biomes,
            world_pos,
        ))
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

    /// Ensure chunk `coord` is generated and resident if it lies inside a
    /// planet's domain, returning a shared reference to it.
    pub fn ensure_chunk(&mut self, coord: ChunkCoord) -> Option<&ChunkData> {
        if self.voxels.get_chunk(coord).is_none()
            && let Some(planet) = self.covering_planet(coord)
        {
            let chunk = generate_chunk(planet, &self.biomes, &self.vegetation, &self.pois, coord);
            self.register_generated_chunk(&chunk);
            self.voxels.insert_chunk(chunk);
        }
        self.voxels.get_chunk(coord)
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
        let _ = self.ensure_chunk(coord);
        self.voxels.set_voxel(world_pos, voxel)
    }

    /// Generate and insert all chunks in `area` around `planet`'s spawn point
    /// in parallel.
    pub fn prewarm_spawn_area(&mut self, planet: &PlanetDef, area: SpawnArea) {
        let generated = generate_chunks_parallel(
            planet,
            &self.biomes,
            &self.vegetation,
            &self.pois,
            Self::spawn_area_chunk_coords(planet, area),
        );
        for chunk in generated {
            self.insert_generated_chunk(chunk);
        }
    }

    /// Insert a pre-generated [`ChunkData`] and activate simulation domains for
    /// non-uniform chunks.
    pub fn insert_generated_chunk(&mut self, chunk: ChunkData) {
        self.register_generated_chunk(&chunk);
        self.voxels.insert_chunk(chunk);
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
        let chunk_center = coord.to_world_pos(cosmos_core::coord::LocalPos::new(16, 16, 16));
        self.planets.iter().find(|planet| {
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
    use crate::{PlanetRegistry, VegetationRegistry};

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
        let registry = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets");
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
    }

    #[test]
    fn active_planet_lookup_matches_spawn_chunk() {
        let registry = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets");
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
        let registry_a = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets");
        let registry_b = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets");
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
        let registry = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets");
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
