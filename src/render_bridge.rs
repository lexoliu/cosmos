use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::voxel::MaterialId;
use cosmos_render::{ChunkGpuManager, ChunkUpload, InteractionProbe, S64Builder};
use cosmos_voxel::VoxelWorld;

use crate::ingame::{InteractionProbeResult, InteractionTarget};

#[derive(Debug, Default)]
pub struct RenderBridge {
    s64_builder: S64Builder,
    chunk_gpu: ChunkGpuManager,
    scene_words: Vec<u32>,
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

fn pack_scene_words(chunk_gpu: &ChunkGpuManager) -> Vec<u32> {
    let mut chunks = chunk_gpu
        .iter()
        .map(|(_, chunk)| *chunk)
        .collect::<Vec<_>>();
    chunks.sort_by_key(|chunk| chunk.s64_offset_bytes);

    let mut payload = Vec::with_capacity(chunk_gpu.payload_words().len() * 2);
    let mut entries = Vec::with_capacity(chunks.len() * 5);
    for chunk in chunks {
        entries.push(chunk.coord.x as u32);
        entries.push(chunk.coord.y as u32);
        entries.push(chunk.coord.z as u32);
        entries.push(u32::try_from(payload.len()).expect("chunk payload offset overflowed u32"));
        entries.push(chunk.s64_words.saturating_mul(2));
        let start =
            usize::try_from(chunk.s64_offset_bytes / 8).expect("chunk start overflowed usize");
        let end =
            start + usize::try_from(chunk.s64_words).expect("chunk word count overflowed usize");
        for word in &chunk_gpu.payload_words()[start..end] {
            payload.push(*word as u32);
            payload.push((word >> 32) as u32);
        }
    }

    let mut words = Vec::with_capacity(1 + entries.len() + payload.len());
    words.push(u32::try_from(entries.len() / 5).expect("chunk count overflowed u32"));
    words.extend(entries);
    words.extend(payload);
    words
}

impl RenderBridge {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn sync_world(&mut self, world: &VoxelWorld) {
        let uploads = world.iter_chunks().map(|(coord, chunk)| {
            let s64 = self.s64_builder.build_for_chunk_material(&chunk.material);
            ChunkUpload {
                coord: *coord,
                s64_words: u32::try_from(s64.data.len()).expect("s64 word count overflowed u32"),
                s64_data: s64.data,
            }
        });
        self.chunk_gpu.apply_uploads(uploads);
        self.scene_words = pack_scene_words(&self.chunk_gpu);
    }

    #[must_use]
    pub fn uploaded_chunk_count(&self) -> usize {
        self.chunk_gpu.iter().count()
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
    pub fn decode_probe(&self, probe: Option<InteractionProbe>) -> InteractionProbeResult {
        let Some(probe) = probe else {
            return InteractionProbeResult { hit: None };
        };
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
