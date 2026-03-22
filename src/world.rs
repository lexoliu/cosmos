use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::voxel::Voxel;
use cosmos_planet::{generate_chunk, generate_chunks, PlanetDef, PlanetRegistry};
use cosmos_voxel::{ChunkData, VoxelWorld};

#[derive(Debug)]
pub struct GameWorld {
    voxels: VoxelWorld,
    planets: PlanetRegistry,
}

impl GameWorld {
    #[must_use]
    pub fn new(planets: PlanetRegistry) -> Self {
        Self {
            voxels: VoxelWorld::new(),
            planets,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.voxels.len()
    }

    #[must_use]
    pub fn voxels(&self) -> &VoxelWorld {
        &self.voxels
    }

    pub fn ensure_chunk(&mut self, coord: ChunkCoord) -> Option<&ChunkData> {
        if self.voxels.get_chunk(coord).is_none() {
            if let Some(planet) = self.covering_planet(coord) {
                let chunk = generate_chunk(planet, coord);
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

    pub fn prewarm_spawn_area(&mut self, planet: &PlanetDef, radius_chunks: i32) {
        let spawn = planet.spawn_point.expect("planet spawn point required for prewarm");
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

        for chunk in generate_chunks(planet, coords) {
            self.voxels.insert_chunk(chunk);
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
