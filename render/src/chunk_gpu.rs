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
    next_offset_bytes: u64,
}

impl ChunkGpuManager {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn apply_uploads(&mut self, uploads: impl IntoIterator<Item = ChunkUpload>) {
        for upload in uploads {
            let chunk = ChunkGpu {
                coord: upload.coord,
                s64_offset_bytes: self.next_offset_bytes,
                s64_words: upload.s64_words,
            };
            self.next_offset_bytes += u64::from(upload.s64_words) * std::mem::size_of::<u64>() as u64;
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
}
