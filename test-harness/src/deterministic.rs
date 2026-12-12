use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::Path;

use anyhow::Context;
use bitcode::{Decode, Encode};
use cosmos_core::coord::ChunkCoord;
use cosmos_voxel::{ChunkData, ChunkExtData, VoxelWorld};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Encode, Decode)]
pub struct WorldChecksum {
    pub tick: u64,
    pub hash: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ChunkExtSnapshot {
    pub fluid_type: Box<[u8; cosmos_core::coord::CHUNK_VOLUME]>,
    pub fluid_level: Box<[u8; cosmos_core::coord::CHUNK_VOLUME]>,
    pub temperature: Box<[u16; cosmos_core::coord::CHUNK_VOLUME]>,
    pub pressure: Box<[u16; cosmos_core::coord::CHUNK_VOLUME]>,
}

impl From<&ChunkExtData> for ChunkExtSnapshot {
    fn from(value: &ChunkExtData) -> Self {
        Self {
            fluid_type: Box::new(value.fluid_type),
            fluid_level: Box::new(value.fluid_level),
            temperature: Box::new(value.temperature),
            pressure: Box::new(value.pressure),
        }
    }
}

impl ChunkExtSnapshot {
    fn into_chunk_ext(self) -> Box<ChunkExtData> {
        Box::new(ChunkExtData {
            fluid_type: *self.fluid_type,
            fluid_level: *self.fluid_level,
            temperature: *self.temperature,
            pressure: *self.pressure,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ChunkSnapshot {
    pub coord: ChunkCoord,
    pub material: Box<[u16; cosmos_core::coord::CHUNK_VOLUME]>,
    pub ext: Option<Box<ChunkExtSnapshot>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Encode, Decode)]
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
                ext: chunk
                    .ext
                    .as_deref()
                    .map(ChunkExtSnapshot::from)
                    .map(Box::new),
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
                chunk.ext.clone().map(|ext| ext.into_chunk_ext()),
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

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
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

    pub fn save_to_path(&self, path: &Path) -> anyhow::Result<()>
    where
        Self: Encode,
    {
        let Some(parent) = path.parent() else {
            panic!("replay path {} has no parent directory", path.display());
        };
        fs::create_dir_all(parent)
            .with_context(|| format!("create replay directory {}", parent.display()))?;
        fs::write(path, bitcode::encode(self))
            .with_context(|| format!("write replay file {}", path.display()))
    }

    pub fn load_from_path(path: &Path) -> anyhow::Result<Self>
    where
        for<'a> Self: Decode<'a>,
    {
        let bytes =
            fs::read(path).with_context(|| format!("read replay file {}", path.display()))?;
        bitcode::decode(&bytes).with_context(|| format!("decode replay file {}", path.display()))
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
    use std::fs;

    use cosmos_core::coord::WorldPos;
    use cosmos_core::voxel::Voxel;
    use tempfile::tempdir;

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
    fn world_snapshot_round_trips_chunk_ext_data() {
        let voxel = Voxel {
            material: 5,
            fluid_type: 2,
            fluid_level: 8,
            temperature: 341,
            pressure: 13,
        };
        let world = TestWorldBuilder::new()
            .set_voxel(WorldPos { x: 1, y: 2, z: 3 }, voxel)
            .build();
        let restored = WorldSnapshot::from_world(&world).to_world();

        assert_eq!(restored.get_voxel(WorldPos { x: 1, y: 2, z: 3 }), voxel);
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

    #[test]
    fn replay_round_trips_through_replay_file() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("replays").join("sample.replay");
        let world = TestWorldBuilder::new()
            .set_voxel(
                WorldPos { x: 4, y: 1, z: -2 },
                Voxel {
                    material: 9,
                    fluid_type: 1,
                    fluid_level: 3,
                    temperature: 315,
                    pressure: 2,
                },
            )
            .build();
        let mut replay = DeterministicReplay::new(23, &world);
        replay.record_input(3, (WorldPos { x: 1, y: 0, z: 0 }, 12u16));

        let mut expected_world = replay.initial_world.to_world();
        let _ = expected_world.set_voxel(
            WorldPos { x: 1, y: 0, z: 0 },
            Voxel {
                material: 12,
                ..Voxel::VACUUM
            },
        );
        replay.record_checkpoint(3, &expected_world);
        replay.save_to_path(&path).expect("write replay file");

        let stored = fs::read(&path).expect("read replay bytes");
        assert!(!stored.is_empty(), "replay file should not be empty");

        let restored =
            DeterministicReplay::<(WorldPos, u16)>::load_from_path(&path).expect("load replay");
        assert_eq!(restored, replay);
        restored.assert_replay(|world, _tick, (pos, material)| {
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
