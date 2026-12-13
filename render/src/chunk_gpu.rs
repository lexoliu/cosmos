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

use crate::arena::LodBandConfig;
use crate::s64::{ChunkRebuildResult, S64, S64Lod};

/// A chunk resident on the GPU, together with the S64 tree that describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkGpu {
    /// World chunk coordinate.
    pub coord: ChunkCoord,
    s64_data: Box<[u64]>,
}

impl ChunkGpu {
    /// The chunk's S64 words, in tree order.
    #[must_use]
    pub fn s64_words(&self) -> &[u64] {
        &self.s64_data
    }

    /// The encoded S64 LOD level of this resident chunk.
    #[must_use]
    pub fn lod_level(&self) -> S64Lod {
        let header = self.s64_data.first().copied().unwrap_or(0);
        S64Lod::from_bits(((header >> 24) & 0x3) as u8)
    }

    /// Borrow as an [`S64`] wrapper clone for partial rebuilds.
    #[must_use]
    pub fn to_s64(&self) -> S64 {
        S64::new(self.s64_data.clone())
    }
}

/// A chunk's freshly built S64 tree, on its way to the resident set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkUpload {
    /// World chunk coordinate.
    pub coord: ChunkCoord,
    /// Encoded S64 `u64` words.
    pub s64_data: Box<[u64]>,
}

/// CPU-side registry of chunks whose S64 trees are resident for GPU packing.
#[derive(Debug, Default)]
pub struct ChunkGpuManager {
    chunks: FxHashMap<ChunkCoord, ChunkGpu>,
}

impl ChunkGpuManager {
    /// Create an empty resident chunk manager.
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

    /// Apply parallel partial-rebuild outputs directly to the resident set.
    pub fn apply_rebuilds(&mut self, results: impl IntoIterator<Item = ChunkRebuildResult>) {
        for result in results {
            self.chunks.insert(
                result.coord,
                ChunkGpu {
                    coord: result.coord,
                    s64_data: result.s64.data,
                },
            );
        }
    }

    /// Drop chunks outside the spherical L0 horizon around `camera_m`, keeping
    /// all off-frustum neighbourhood chunks inside the sphere resident.
    pub fn evict_outside_sphere(
        &mut self,
        camera_m: [f64; 3],
        config: &LodBandConfig,
    ) -> Vec<ChunkCoord> {
        let evicted: Vec<ChunkCoord> = self
            .chunks
            .keys()
            .copied()
            .filter(|&coord| config.lod_for_chunk(camera_m, coord).is_none())
            .collect();
        for &coord in &evicted {
            self.chunks.remove(&coord);
        }
        evicted
    }

    /// Drop a chunk from the resident set, e.g. when it unloads.
    pub fn remove(&mut self, coord: ChunkCoord) -> Option<ChunkGpu> {
        self.chunks.remove(&coord)
    }

    /// Look up a resident chunk by coordinate.
    #[must_use]
    pub fn get(&self, coord: ChunkCoord) -> Option<&ChunkGpu> {
        self.chunks.get(&coord)
    }

    /// Number of resident chunks.
    #[must_use]
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    /// Whether no chunks are currently resident.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Iterate over all resident `(ChunkCoord, ChunkGpu)` pairs.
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
