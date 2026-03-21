use cosmos_render::{ChunkGpuManager, ChunkUpload, S64Builder};
use cosmos_voxel::VoxelWorld;

#[derive(Debug, Default)]
pub struct RenderBridge {
    s64_builder: S64Builder,
    chunk_gpu: ChunkGpuManager,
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
    }

    #[must_use]
    pub fn uploaded_chunk_count(&self) -> usize {
        self.chunk_gpu.iter().count()
    }

    #[must_use]
    pub fn uploaded_word_count(&self) -> usize {
        self.chunk_gpu.payload_words().len()
    }

    #[must_use]
    pub fn payload_words(&self) -> &[u64] {
        self.chunk_gpu.payload_words()
    }
}
