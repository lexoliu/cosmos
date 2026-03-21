use cosmos_core::coord::ChunkCoord;
use rustc_hash::FxHashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkGpu {
    pub coord: ChunkCoord,
    pub s64_offset_bytes: u64,
    pub s64_words: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkUpload {
    pub coord: ChunkCoord,
    pub s64_words: u32,
    pub s64_data: Box<[u64]>,
}

#[derive(Debug, Default)]
pub struct ChunkGpuManager {
    chunks: FxHashMap<ChunkCoord, ChunkGpu>,
    payload_words: Vec<u64>,
}

impl ChunkGpuManager {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn apply_uploads(&mut self, uploads: impl IntoIterator<Item = ChunkUpload>) {
        for upload in uploads {
            let start_words = self.payload_words.len();
            self.payload_words.extend_from_slice(&upload.s64_data);
            let chunk = ChunkGpu {
                coord: upload.coord,
                s64_offset_bytes: (start_words * std::mem::size_of::<u64>()) as u64,
                s64_words: upload.s64_words,
            };
            self.chunks.insert(upload.coord, chunk);
        }
    }

    #[must_use]
    pub fn get(&self, coord: ChunkCoord) -> Option<&ChunkGpu> {
        self.chunks.get(&coord)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&ChunkCoord, &ChunkGpu)> {
        self.chunks.iter()
    }

    #[must_use]
    pub fn payload_words(&self) -> &[u64] {
        &self.payload_words
    }
}
