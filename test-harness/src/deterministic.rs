use std::fs;
use std::path::Path;

use anyhow::Context;
use bitcode::{Decode, Encode};
use cosmos_core::coord::ChunkCoord;
use cosmos_core::voxel::MaterialId;
use cosmos_voxel::{ChunkData, ChunkExtData, VoxelWorld};

/// Portable `blake3` world checksum recorded at a simulation tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Encode, Decode)]
pub struct WorldChecksum {
    /// Simulation tick when the checksum was recorded.
    pub tick: u64,
    /// Portable 256-bit `blake3` world digest.
    pub hash: [u8; 32],
}

/// Serializable snapshot of per-voxel extended chunk channels.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ChunkExtSnapshot {
    /// Fluid material ID per voxel.
    pub fluid_type: Box<[MaterialId; cosmos_core::coord::CHUNK_VOLUME]>,
    /// Fluid fill level per voxel.
    pub fluid_level: Box<[u8; cosmos_core::coord::CHUNK_VOLUME]>,
    /// Encoded fixed-point temperature per voxel.
    pub temperature: Box<[u16; cosmos_core::coord::CHUNK_VOLUME]>,
    /// Encoded fixed-point pressure per voxel.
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
    fn to_chunk_ext(&self) -> Box<ChunkExtData> {
        Box::new(ChunkExtData {
            fluid_type: *self.fluid_type,
            fluid_level: *self.fluid_level,
            temperature: *self.temperature,
            pressure: *self.pressure,
        })
    }
}

/// Serializable snapshot of a single loaded chunk.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ChunkSnapshot {
    /// Chunk coordinate in chunk space.
    pub coord: ChunkCoord,
    /// Primary voxel material ID array.
    pub material: Box<[MaterialId; cosmos_core::coord::CHUNK_VOLUME]>,
    /// Optional extended fluid/temperature/pressure channels.
    pub ext: Option<Box<ChunkExtSnapshot>>,
}

/// Complete deterministic snapshot of a [`VoxelWorld`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Encode, Decode)]
pub struct WorldSnapshot {
    /// Loaded chunks sorted canonically by `(x, y, z)`.
    pub chunks: Vec<ChunkSnapshot>,
}

impl WorldSnapshot {
    /// Captures all loaded chunks from `world` in canonical coordinate order.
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

    /// Reconstructs a clean [`VoxelWorld`] from this snapshot.
    ///
    /// # Panics
    ///
    /// Panics if the snapshot contains duplicate chunk coordinates.
    #[must_use]
    pub fn to_world(&self) -> VoxelWorld {
        let mut world = VoxelWorld::new();
        for chunk in &self.chunks {
            let replaced = world.insert_chunk(ChunkData::from_parts(
                chunk.coord,
                chunk.material.clone(),
                chunk.ext.as_deref().map(ChunkExtSnapshot::to_chunk_ext),
            ));
            assert!(
                replaced.is_none(),
                "world snapshot contains duplicate chunk {:?}",
                chunk.coord
            );
        }
        world.clear_render_dirty();
        world
    }

    /// Computes a portable, endianness-independent 256-bit `blake3` digest over
    /// all chunks sorted by `ChunkCoord`.
    ///
    /// # Panics
    ///
    /// Panics if `self.chunks.len()` overflows `u64`.
    #[must_use]
    pub fn stable_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"cosmos:world_snapshot:v1");
        let chunk_count = u64::try_from(self.chunks.len()).expect("chunk count fits in u64");
        hasher.update(&chunk_count.to_le_bytes());
        for chunk in &self.chunks {
            hasher.update(&chunk.coord.x.to_le_bytes());
            hasher.update(&chunk.coord.y.to_le_bytes());
            hasher.update(&chunk.coord.z.to_le_bytes());
            for &material in chunk.material.as_slice() {
                hasher.update(&material.to_le_bytes());
            }
            match chunk.ext.as_deref() {
                Some(ext) => {
                    hasher.update(&[1u8]);
                    for &fluid_type in ext.fluid_type.as_slice() {
                        hasher.update(&fluid_type.to_le_bytes());
                    }
                    hasher.update(ext.fluid_level.as_slice());
                    for &temp in ext.temperature.as_slice() {
                        hasher.update(&temp.to_le_bytes());
                    }
                    for &pressure in ext.pressure.as_slice() {
                        hasher.update(&pressure.to_le_bytes());
                    }
                }
                None => {
                    hasher.update(&[0u8]);
                }
            }
        }
        *hasher.finalize().as_bytes()
    }
}

/// Recorded deterministic world replay with initial state, inputs, and expected checksums.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct DeterministicReplay<I> {
    /// Deterministic simulation seed.
    pub seed: u64,
    /// Initial snapshot before recorded ticks execute.
    pub initial_world: WorldSnapshot,
    /// Timestamped input events `(tick, input)`.
    pub inputs: Vec<(u64, I)>,
    /// Expected `blake3` checksums recorded at checkpoint ticks.
    pub expected_checksums: Vec<WorldChecksum>,
}

impl<I> DeterministicReplay<I> {
    /// Starts a new replay log from `seed` and `world`.
    #[must_use]
    pub fn new(seed: u64, world: &VoxelWorld) -> Self {
        Self {
            seed,
            initial_world: WorldSnapshot::from_world(world),
            inputs: Vec::new(),
            expected_checksums: Vec::new(),
        }
    }

    /// Appends an input event to be replayed at `tick`.
    pub fn record_input(&mut self, tick: u64, input: I) {
        self.inputs.push((tick, input));
    }

    /// Records the current `world` checksum as a checkpoint for `tick`.
    pub fn record_checkpoint(&mut self, tick: u64, world: &VoxelWorld) {
        self.expected_checksums.push(WorldChecksum {
            tick,
            hash: WorldSnapshot::from_world(world).stable_hash(),
        });
    }

    /// Serializes and writes the replay to `path`, creating parent directories.
    ///
    /// # Errors
    ///
    /// Returns an error if creating the directory or writing `path` fails.
    ///
    /// # Panics
    ///
    /// Panics if `path` has no parent directory.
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

    /// Loads and decodes a replay previously saved with [`Self::save_to_path`].
    ///
    /// # Errors
    ///
    /// Returns an error if reading or decoding `path` fails.
    pub fn load_from_path(path: &Path) -> anyhow::Result<Self>
    where
        for<'a> Self: Decode<'a>,
    {
        let bytes =
            fs::read(path).with_context(|| format!("read replay file {}", path.display()))?;
        bitcode::decode(&bytes).with_context(|| format!("decode replay file {}", path.display()))
    }

    /// Replays all recorded inputs against [`Self::initial_world`] and asserts checkpoints.
    ///
    /// # Panics
    ///
    /// Panics if any checkpoint hash mismatches or `initial_world` contains duplicates.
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
                    "deterministic replay mismatch at tick {tick}",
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
        let voxel = Voxel::new(5, 300, 8, 341.25, 208.0);
        let world = TestWorldBuilder::new()
            .set_voxel(WorldPos { x: 1, y: 2, z: 3 }, voxel)
            .build();
        let restored = WorldSnapshot::from_world(&world).to_world();

        assert_eq!(restored.get_voxel(WorldPos { x: 1, y: 2, z: 3 }), voxel);
    }

    #[test]
    fn stable_hash_is_blake3_and_changes_when_world_changes() {
        let base = TestWorldBuilder::sealed_box(4, [1, 2]).build();
        let changed = TestWorldBuilder::sealed_box(4, [1, 2])
            .set_voxel(WorldPos { x: 2, y: 2, z: 2 }, Voxel::solid(3))
            .build();

        let base_hash = WorldSnapshot::from_world(&base).stable_hash();
        let repeat_hash = WorldSnapshot::from_world(&base).stable_hash();
        let changed_hash = WorldSnapshot::from_world(&changed).stable_hash();

        assert_eq!(base_hash, repeat_hash);
        assert_ne!(base_hash, [0u8; 32]);
        assert_ne!(base_hash, changed_hash);
    }

    #[test]
    fn stable_hash_is_independent_of_chunk_insertion_order() {
        let world_a = TestWorldBuilder::new()
            .set_voxel(WorldPos { x: 0, y: 0, z: 0 }, Voxel::solid(2))
            .set_voxel(
                WorldPos {
                    x: 64,
                    y: -32,
                    z: 96,
                },
                Voxel::solid(4),
            )
            .build();
        let world_b = TestWorldBuilder::new()
            .set_voxel(
                WorldPos {
                    x: 64,
                    y: -32,
                    z: 96,
                },
                Voxel::solid(4),
            )
            .set_voxel(WorldPos { x: 0, y: 0, z: 0 }, Voxel::solid(2))
            .build();

        assert_eq!(
            WorldSnapshot::from_world(&world_a).stable_hash(),
            WorldSnapshot::from_world(&world_b).stable_hash()
        );
    }

    #[test]
    fn replay_reproduces_recorded_checksums() {
        let world = TestWorldBuilder::new().build();
        let mut replay = DeterministicReplay::new(17, &world);
        replay.record_input(1, (WorldPos { x: 0, y: 0, z: 0 }, 4u16));
        replay.record_input(2, (WorldPos { x: 1, y: 0, z: 0 }, 8u16));

        let mut expected_world = replay.initial_world.to_world();
        let _ = expected_world.set_voxel(WorldPos { x: 0, y: 0, z: 0 }, Voxel::solid(4));
        replay.record_checkpoint(1, &expected_world);
        let _ = expected_world.set_voxel(WorldPos { x: 1, y: 0, z: 0 }, Voxel::solid(8));
        replay.record_checkpoint(2, &expected_world);

        replay.assert_replay(|world, _tick, (pos, material)| {
            let _ = world.set_voxel(*pos, Voxel::solid(*material));
        });
    }

    #[test]
    fn replay_round_trips_through_replay_file() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("replays").join("sample.replay");
        let world = TestWorldBuilder::new()
            .set_voxel(
                WorldPos { x: 4, y: 1, z: -2 },
                Voxel::new(9, 1, 3, 315.5, 32_000.0),
            )
            .build();
        let mut replay = DeterministicReplay::new(23, &world);
        replay.record_input(3, (WorldPos { x: 1, y: 0, z: 0 }, 12u16));

        let mut expected_world = replay.initial_world.to_world();
        let _ = expected_world.set_voxel(WorldPos { x: 1, y: 0, z: 0 }, Voxel::solid(12));
        replay.record_checkpoint(3, &expected_world);
        replay.save_to_path(&path).expect("write replay file");

        let stored = fs::read(&path).expect("read replay bytes");
        assert!(!stored.is_empty(), "replay file should not be empty");

        let restored =
            DeterministicReplay::<(WorldPos, u16)>::load_from_path(&path).expect("load replay");
        assert_eq!(restored, replay);
        restored.assert_replay(|world, _tick, (pos, material)| {
            let _ = world.set_voxel(*pos, Voxel::solid(*material));
        });
    }
}
