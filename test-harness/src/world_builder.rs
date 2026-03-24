use cosmos_core::coord::WorldPos;
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_voxel::VoxelWorld;

#[derive(Debug)]
pub struct TestWorldBuilder {
    world: VoxelWorld,
}

impl TestWorldBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            world: VoxelWorld::new(),
        }
    }

    #[must_use]
    pub fn sealed_box(size: i64, materials: [MaterialId; 2]) -> Self {
        assert!(size >= 3, "sealed box size must be at least 3");
        let [shell, interior] = materials;
        Self::new()
            .fill_box(
                WorldPos { x: 0, y: 0, z: 0 },
                WorldPos {
                    x: size - 1,
                    y: size - 1,
                    z: size - 1,
                },
                shell,
            )
            .fill_box(
                WorldPos { x: 1, y: 1, z: 1 },
                WorldPos {
                    x: size - 2,
                    y: size - 2,
                    z: size - 2,
                },
                interior,
            )
    }

    #[must_use]
    pub fn fill_box(mut self, min: WorldPos, max: WorldPos, material: MaterialId) -> Self {
        assert!(min.x <= max.x, "fill_box min.x exceeds max.x");
        assert!(min.y <= max.y, "fill_box min.y exceeds max.y");
        assert!(min.z <= max.z, "fill_box min.z exceeds max.z");
        let voxel = Voxel {
            material,
            ..Voxel::VACUUM
        };
        for z in min.z..=max.z {
            for y in min.y..=max.y {
                for x in min.x..=max.x {
                    let _ = self.world.set_voxel(WorldPos { x, y, z }, voxel);
                }
            }
        }
        self
    }

    #[must_use]
    pub fn carve_box(self, min: WorldPos, max: WorldPos) -> Self {
        self.fill_box(min, max, 0)
    }

    #[must_use]
    pub fn set_voxel(mut self, pos: WorldPos, voxel: Voxel) -> Self {
        let _ = self.world.set_voxel(pos, voxel);
        self
    }

    #[must_use]
    pub fn build(self) -> VoxelWorld {
        self.world
    }
}

impl Default for TestWorldBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;

    use super::TestWorldBuilder;

    #[test]
    fn sealed_box_builds_shell_and_interior() {
        let world = TestWorldBuilder::sealed_box(4, [7, 9]).build();

        assert_eq!(world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).material, 7);
        assert_eq!(world.get_voxel(WorldPos { x: 1, y: 1, z: 1 }).material, 9);
        assert_eq!(world.get_voxel(WorldPos { x: 3, y: 2, z: 1 }).material, 7);
    }

    #[test]
    fn carve_box_restores_vacuum_region() {
        let world = TestWorldBuilder::new()
            .fill_box(
                WorldPos { x: 0, y: 0, z: 0 },
                WorldPos { x: 2, y: 2, z: 2 },
                5,
            )
            .carve_box(
                WorldPos { x: 1, y: 1, z: 1 },
                WorldPos { x: 1, y: 1, z: 1 },
            )
            .build();

        assert_eq!(world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).material, 5);
        assert_eq!(world.get_voxel(WorldPos { x: 1, y: 1, z: 1 }).material, 0);
    }
}
