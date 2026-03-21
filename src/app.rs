use cosmos_core::coord::WorldPos;
use cosmos_core::voxel::Voxel;
use cosmos_voxel::VoxelWorld;

#[derive(Debug)]
pub struct CosmosApp {
    pub world: VoxelWorld,
}

impl CosmosApp {
    #[must_use]
    pub fn bootstrap() -> Self {
        let mut world = VoxelWorld::new();
        world.set_voxel(
            WorldPos { x: 0, y: 0, z: 0 },
            Voxel {
                material: 1,
                fluid_type: 0,
                fluid_level: 0,
                temperature: 293,
                pressure: 0,
            },
        );
        Self { world }
    }
}
