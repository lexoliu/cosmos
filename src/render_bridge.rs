use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::voxel::MaterialId;
use cosmos_render::{ChunkGpuManager, ChunkUpload, InteractionProbe, S64Builder, pack_scene_words};
use cosmos_voxel::VoxelWorld;

use crate::ingame::{InteractionProbeResult, InteractionTarget};

#[derive(Debug, Default)]
pub struct RenderBridge {
    s64_builder: S64Builder,
    chunk_gpu: ChunkGpuManager,
    scene_words: Vec<u32>,
    generation: u64,
}

fn decode_direction(face: u32) -> Direction {
    match face {
        0 => Direction::PosX,
        1 => Direction::NegX,
        2 => Direction::PosY,
        3 => Direction::NegY,
        4 => Direction::PosZ,
        5 => Direction::NegZ,
        _ => panic!("interaction probe returned invalid face {face}"),
    }
}

impl RenderBridge {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Rebuild the S64 trees of the chunks that actually changed and re-pack
    /// the scene buffer.
    ///
    /// This used to rebuild every resident chunk on every call, and it is
    /// called after each player step, block break and world tick — so walking
    /// forward re-encoded the entire world even though no voxel had moved.
    /// The world's dirty set already records exactly which chunks were handed
    /// out mutably, so that is what gets rebuilt here.
    ///
    /// Returns whether anything changed.
    pub fn sync_world(&mut self, world: &mut VoxelWorld) -> bool {
        let dirty = world.dirty_chunks().collect::<Vec<_>>();
        if dirty.is_empty() {
            return false;
        }

        let mut uploads = Vec::with_capacity(dirty.len());
        for coord in dirty {
            match world.get_chunk(coord) {
                Some(chunk) => {
                    let s64 = self.s64_builder.build_for_chunk_material(&chunk.material);
                    uploads.push(ChunkUpload {
                        coord,
                        s64_data: s64.data,
                    });
                }
                // Dirtied and then gone: the chunk unloaded, so it must leave
                // the resident set or it would keep rendering as a ghost.
                None => {
                    self.chunk_gpu.remove(coord);
                }
            }
        }
        self.chunk_gpu.apply_uploads(uploads);
        world.clear_dirty();

        self.scene_words = pack_scene_words(&self.chunk_gpu);
        self.generation += 1;
        true
    }

    /// Identifies the current contents of [`Self::payload_words`]. Every change
    /// bumps it, so a consumer that remembers the last value it uploaded can
    /// skip re-sending a scene the GPU already holds.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub fn uploaded_chunk_count(&self) -> usize {
        self.chunk_gpu.len()
    }

    #[must_use]
    pub fn uploaded_word_count(&self) -> usize {
        self.scene_words.len()
    }

    #[must_use]
    pub fn payload_words(&self) -> &[u32] {
        &self.scene_words
    }

    #[must_use]
    pub fn decode_probe(&self, probe: InteractionProbe) -> InteractionProbeResult {
        if probe.has_hit == 0 {
            return InteractionProbeResult { hit: None };
        }
        let material =
            MaterialId::try_from(probe.material).expect("interaction material overflowed u16");
        InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: WorldPos {
                    x: i64::from(probe.hit_x),
                    y: i64::from(probe.hit_y),
                    z: i64::from(probe.hit_z),
                },
                place: WorldPos {
                    x: i64::from(probe.place_x),
                    y: i64::from(probe.place_y),
                    z: i64::from(probe.place_z),
                },
                face: decode_direction(probe.face),
                material,
            }),
        }
    }
}
