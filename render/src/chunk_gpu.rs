//! Resident set of chunks whose S64 trees are ready for the GPU.
//!
//! Each chunk owns its own S64 words. An earlier revision packed every chunk
//! into one shared arena and handed out byte offsets into it, which meant
//! re-uploading a chunk appended a fresh copy and abandoned the old one — the
//! arena grew without bound for as long as the session ran, and editing a
//! single voxel leaked a whole chunk's payload. Ownership per chunk makes a
//! re-upload a plain map replacement, so the old words are dropped with it.

use cosmos_core::coord::ChunkCoord;
use rustc_hash::FxHashMap;

/// A chunk resident on the GPU, together with the S64 tree that describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkGpu {
    pub coord: ChunkCoord,
    s64_data: Box<[u64]>,
}

impl ChunkGpu {
    /// The chunk's S64 words, in tree order.
    #[must_use]
    pub fn s64_words(&self) -> &[u64] {
        &self.s64_data
    }
}

/// A chunk's freshly built S64 tree, on its way to the resident set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkUpload {
    pub coord: ChunkCoord,
    pub s64_data: Box<[u64]>,
}

#[derive(Debug, Default)]
pub struct ChunkGpuManager {
    chunks: FxHashMap<ChunkCoord, ChunkGpu>,
}

impl ChunkGpuManager {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Make `uploads` resident, replacing any previous tree for the same
    /// coordinate.
    pub fn apply_uploads(&mut self, uploads: impl IntoIterator<Item = ChunkUpload>) {
        for upload in uploads {
            self.chunks.insert(
                upload.coord,
                ChunkGpu {
                    coord: upload.coord,
                    s64_data: upload.s64_data,
                },
            );
        }
    }

    /// Drop a chunk from the resident set, e.g. when it unloads.
    pub fn remove(&mut self, coord: ChunkCoord) -> Option<ChunkGpu> {
        self.chunks.remove(&coord)
    }

    #[must_use]
    pub fn get(&self, coord: ChunkCoord) -> Option<&ChunkGpu> {
        self.chunks.get(&coord)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&ChunkCoord, &ChunkGpu)> {
        self.chunks.iter()
    }

    /// Total S64 words across every resident chunk, for sizing the packed
    /// scene buffer up front.
    #[must_use]
    pub fn total_s64_words(&self) -> usize {
        self.chunks.values().map(|chunk| chunk.s64_data.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::ChunkCoord;

    use super::{ChunkGpuManager, ChunkUpload};

    fn upload(coord: ChunkCoord, words: &[u64]) -> ChunkUpload {
        ChunkUpload {
            coord,
            s64_data: words.to_vec().into_boxed_slice(),
        }
    }

    const ORIGIN: ChunkCoord = ChunkCoord { x: 0, y: 0, z: 0 };

    #[test]
    fn uploading_a_chunk_makes_its_words_readable() {
        let mut manager = ChunkGpuManager::new();
        manager.apply_uploads([upload(ORIGIN, &[1, 2, 3])]);
        assert_eq!(
            manager.get(ORIGIN).expect("resident").s64_words(),
            &[1, 2, 3]
        );
        assert_eq!(manager.len(), 1);
    }

    /// The regression this module was restructured for: re-uploading a chunk
    /// must replace its payload, not accumulate a second copy.
    #[test]
    fn re_uploading_a_chunk_replaces_rather_than_accumulates() {
        let mut manager = ChunkGpuManager::new();
        manager.apply_uploads([upload(ORIGIN, &[1, 2, 3, 4])]);
        for _ in 0..64 {
            manager.apply_uploads([upload(ORIGIN, &[9, 9])]);
        }
        assert_eq!(manager.len(), 1);
        assert_eq!(manager.total_s64_words(), 2);
        assert_eq!(manager.get(ORIGIN).expect("resident").s64_words(), &[9, 9]);
    }

    #[test]
    fn removing_a_chunk_frees_its_words() {
        let mut manager = ChunkGpuManager::new();
        manager.apply_uploads([upload(ORIGIN, &[1, 2, 3])]);
        assert!(manager.remove(ORIGIN).is_some());
        assert!(manager.is_empty());
        assert_eq!(manager.total_s64_words(), 0);
        assert!(manager.remove(ORIGIN).is_none());
    }
}
