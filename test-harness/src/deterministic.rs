use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use cosmos_core::coord::ChunkCoord;
use cosmos_voxel::{ChunkData, ChunkExtData, VoxelWorld};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorldChecksum {
    pub tick: u64,
    pub hash: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkSnapshot {
    pub coord: ChunkCoord,
    pub material: Box<[u16; cosmos_core::coord::CHUNK_VOLUME]>,
    pub ext: Option<Box<ChunkExtData>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WorldSnapshot {
    pub chunks: Vec<ChunkSnapshot>,
}

impl WorldSnapshot {
    #[must_use]
    pub fn from_world(world: &VoxelWorld) -> Self {
        let mut chunks = world
            .iter_chunks()
            .map(|(_, chunk)| ChunkSnapshot {
                coord: chunk.coord(),
                material: chunk.material.clone(),
                ext: chunk.ext.clone(),
            })
            .collect::<Vec<_>>();
        chunks.sort_by_key(|chunk| (chunk.coord.x, chunk.coord.y, chunk.coord.z));
        Self { chunks }
    }

    #[must_use]
    pub fn to_world(&self) -> VoxelWorld {
        let mut world = VoxelWorld::new();
        for chunk in &self.chunks {
            let replaced = world.insert_chunk(ChunkData::from_parts(
                chunk.coord,
                chunk.material.clone(),
                chunk.ext.clone(),
            ));
            assert!(
                replaced.is_none(),
                "world snapshot contains duplicate chunk {:?}",
                chunk.coord
            );
        }
        world.clear_dirty();
        world
    }

    #[must_use]
    pub fn stable_hash(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.chunks.len().hash(&mut hasher);
        for chunk in &self.chunks {
            chunk.coord.hash(&mut hasher);
            chunk.material.as_slice().hash(&mut hasher);
            match chunk.ext.as_deref() {
                Some(ext) => {
                    true.hash(&mut hasher);
                    ext.fluid_type.as_slice().hash(&mut hasher);
                    ext.fluid_level.as_slice().hash(&mut hasher);
                    ext.temperature.as_slice().hash(&mut hasher);
                    ext.pressure.as_slice().hash(&mut hasher);
                }
                None => false.hash(&mut hasher),
            }
        }
        hasher.finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeterministicReplay<I> {
    pub seed: u64,
    pub initial_world: WorldSnapshot,
    pub inputs: Vec<(u64, I)>,
    pub expected_checksums: Vec<WorldChecksum>,
}

impl<I> DeterministicReplay<I> {
    #[must_use]
    pub fn new(seed: u64, world: &VoxelWorld) -> Self {
        Self {
            seed,
            initial_world: WorldSnapshot::from_world(world),
            inputs: Vec::new(),
            expected_checksums: Vec::new(),
        }
    }

    pub fn record_input(&mut self, tick: u64, input: I) {
        self.inputs.push((tick, input));
    }

    pub fn record_checkpoint(&mut self, tick: u64, world: &VoxelWorld) {
        self.expected_checksums.push(WorldChecksum {
            tick,
            hash: WorldSnapshot::from_world(world).stable_hash(),
        });
    }

    pub fn assert_replay<F>(&self, mut apply_input: F)
    where
        I: Clone,
        F: FnMut(&mut VoxelWorld, u64, &I),
    {
        let mut world = self.initial_world.to_world();
        for (tick, input) in &self.inputs {
            apply_input(&mut world, *tick, input);
            if let Some(expected) = self
                .expected_checksums
                .iter()
                .find(|item| item.tick == *tick)
            {
                let actual = WorldSnapshot::from_world(&world).stable_hash();
                assert_eq!(
                    actual, expected.hash,
                    "deterministic replay mismatch at tick {}",
                    tick
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;
    use cosmos_core::voxel::Voxel;

    use crate::world_builder::TestWorldBuilder;

    use super::{DeterministicReplay, WorldSnapshot};

    #[test]
    fn world_snapshot_round_trips_voxel_world() {
        let world = TestWorldBuilder::sealed_box(4, [1, 2]).build();
        let restored = WorldSnapshot::from_world(&world).to_world();

        assert_eq!(
            WorldSnapshot::from_world(&world),
            WorldSnapshot::from_world(&restored)
        );
    }

    #[test]
    fn stable_hash_changes_when_world_changes() {
        let base = TestWorldBuilder::sealed_box(4, [1, 2]).build();
        let changed = TestWorldBuilder::sealed_box(4, [1, 2])
            .set_voxel(
                WorldPos { x: 2, y: 2, z: 2 },
                Voxel {
                    material: 3,
                    ..Voxel::VACUUM
                },
            )
            .build();

        assert_ne!(
            WorldSnapshot::from_world(&base).stable_hash(),
            WorldSnapshot::from_world(&changed).stable_hash()
        );
    }

    #[test]
    fn replay_reproduces_recorded_checksums() {
        let world = TestWorldBuilder::new().build();
        let mut replay = DeterministicReplay::new(17, &world);
        replay.record_input(1, (WorldPos { x: 0, y: 0, z: 0 }, 4u16));
        replay.record_input(2, (WorldPos { x: 1, y: 0, z: 0 }, 8u16));

        let mut expected_world = replay.initial_world.to_world();
        let _ = expected_world.set_voxel(
            WorldPos { x: 0, y: 0, z: 0 },
            Voxel {
                material: 4,
                ..Voxel::VACUUM
            },
        );
        replay.record_checkpoint(1, &expected_world);
        let _ = expected_world.set_voxel(
            WorldPos { x: 1, y: 0, z: 0 },
            Voxel {
                material: 8,
                ..Voxel::VACUUM
            },
        );
        replay.record_checkpoint(2, &expected_world);

        replay.assert_replay(|world, _tick, (pos, material)| {
            let _ = world.set_voxel(
                *pos,
                Voxel {
                    material: *material,
                    ..Voxel::VACUUM
                },
            );
        });
    }
}
