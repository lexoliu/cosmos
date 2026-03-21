use cosmos_core::coord::ChunkCoord;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkGpu {
    pub coord: ChunkCoord,
    pub s64_offset_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkUpload {
    pub coord: ChunkCoord,
    pub s64_bytes: u32,
}

#[derive(Debug, Default)]
pub struct ChunkGpuManager {
    chunks: Vec<ChunkGpu>,
}

impl ChunkGpuManager {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn apply_uploads(&mut self, uploads: impl IntoIterator<Item = ChunkUpload>) {
        for upload in uploads {
            self.chunks.push(ChunkGpu {
                coord: upload.coord,
                s64_offset_bytes: 0,
            });
        }
    }
}
