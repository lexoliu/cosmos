use cosmos_core::actor::VoxelView;
use cosmos_core::behavior::BehaviorTreeRegistry;
use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::creature::CreatureRegistry;
use cosmos_core::poi::PoiRegistry;
use cosmos_core::voxel::Voxel;
use cosmos_simulate::{ActiveChunks, SimKind};
use cosmos_voxel::{ChunkData, VoxelWorld};

use crate::{PlanetDef, PlanetRegistry, VegetationRegistry, generate_chunk, generate_chunks};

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

    #[must_use]
    pub fn spawn_area_chunk_coords(planet: &PlanetDef, radius_chunks: i32) -> Vec<ChunkCoord> {
        let spawn = planet
            .spawn_point
            .expect("planet spawn point required for prewarm");
        let (spawn_chunk, _) = spawn.to_chunk_and_local();

        let mut coords = Vec::new();
        for dz in -radius_chunks..=radius_chunks {
            for dy in -radius_chunks..=radius_chunks {
                for dx in -radius_chunks..=radius_chunks {
                    coords.push(ChunkCoord {
                        x: spawn_chunk.x + dx,
                        y: spawn_chunk.y + dy,
                        z: spawn_chunk.z + dz,
                    });
                }
            }
        }

        coords
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.voxels.len()
    }

    #[must_use]
    pub fn voxels(&self) -> &VoxelWorld {
        &self.voxels
    }

    #[must_use]
    pub fn voxels_mut(&mut self) -> &mut VoxelWorld {
        &mut self.voxels
    }

    #[must_use]
    pub fn active_chunks(&self) -> &ActiveChunks {
        &self.active
    }

    #[must_use]
    pub fn biomes(&self) -> &BiomeRegistry {
        &self.biomes
    }

    #[must_use]
    pub fn vegetation(&self) -> &VegetationRegistry {
        &self.vegetation
    }

    #[must_use]
    pub fn pois(&self) -> &PoiRegistry {
        &self.pois
    }

    #[must_use]
    pub fn creatures(&self) -> &CreatureRegistry {
        &self.creatures
    }

    #[must_use]
    pub fn behaviors(&self) -> &BehaviorTreeRegistry {
        &self.behaviors
    }

    #[cfg(test)]
    #[must_use]
    pub fn active_planet_for_chunk(&self, coord: ChunkCoord) -> Option<&PlanetDef> {
        self.covering_planet(coord)
    }

    pub fn ensure_chunk(&mut self, coord: ChunkCoord) -> Option<&ChunkData> {
        if self.voxels.get_chunk(coord).is_none() {
            if let Some(planet) = self.covering_planet(coord) {
                let chunk =
                    generate_chunk(planet, &self.biomes, &self.vegetation, &self.pois, coord);
                self.register_generated_chunk(&chunk);
                self.voxels.insert_chunk(chunk);
            }
        }
        self.voxels.get_chunk(coord)
    }

    pub fn get_voxel_lazy(&mut self, world_pos: WorldPos) -> Voxel {
        let (coord, _) = world_pos.to_chunk_and_local();
        let _ = self.ensure_chunk(coord);
        self.voxels.get_voxel(world_pos)
    }

    pub fn set_voxel_lazy(&mut self, world_pos: WorldPos, voxel: Voxel) -> Voxel {
        let (coord, _) = world_pos.to_chunk_and_local();
        let _ = self.ensure_chunk(coord);
        self.voxels.set_voxel(world_pos, voxel)
    }

    pub fn prewarm_spawn_area(&mut self, planet: &PlanetDef, radius_chunks: i32) {
        let generated = generate_chunks(
            planet,
            &self.biomes,
            &self.vegetation,
            &self.pois,
            Self::spawn_area_chunk_coords(planet, radius_chunks),
        )
        .collect::<Vec<_>>();
        for chunk in generated {
            self.insert_generated_chunk(chunk);
        }
    }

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
        let chunk_origin = coord.to_world_pos(cosmos_core::coord::LocalPos::new(0, 0, 0));
        self.planets.iter().find(|planet| {
            let dx = chunk_origin.x - planet.center.x;
            let dy = chunk_origin.y - planet.center.y;
            let dz = chunk_origin.z - planet.center.z;
            let max_radius = planet.radius + planet.atmosphere_height + 64;
            dx * dx + dy * dy + dz * dz <= max_radius * max_radius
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
        world.prewarm_spawn_area(&planet, 1);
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
        world_a.prewarm_spawn_area(&planet_a, 1);
        world_b.prewarm_spawn_area(&planet_b, 1);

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
