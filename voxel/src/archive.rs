//! In-memory ownership of edited chunks outside the resident window.
use std::collections::hash_map::Entry;
use std::sync::Arc;

use cosmos_core::coord::ChunkCoord;
use rustc_hash::FxHashMap;

use crate::packed::{PackedChunk, UnpackError};
use crate::{ChunkData, ChunkPersistenceSink, ChunkPool};

/// Archives share immutable runs with any outstanding persistence batches.
#[derive(Debug, Default)]
pub struct ChunkArchive {
    entries: FxHashMap<ChunkCoord, Arc<PackedChunk>>,
}

impl ChunkArchive {
    /// Unloaded chunks for a checkpoint or world digest.
    #[must_use]
    pub const fn entries(&self) -> &FxHashMap<ChunkCoord, Arc<PackedChunk>> {
        &self.entries
    }

    /// Archive an edited chunk before recycling its dense arrays.
    pub fn store(&mut self, chunk: &ChunkData) {
        self.entries.insert(chunk.coord(), Arc::new(chunk.into()));
    }

    /// An authoritative replacement supersedes the archived copy.
    pub fn invalidate(&mut self, coord: ChunkCoord) {
        self.entries.remove(&coord);
    }

    /// Return ownership to the resident set only after successful decoding.
    ///
    /// # Errors
    /// A malformed record remains in the archive. The caller must not write
    /// a replacement or regenerate this chunk from the seed.
    pub fn take(
        &mut self,
        coord: ChunkCoord,
        pool: &mut ChunkPool,
    ) -> Result<Option<ChunkData>, UnpackError> {
        let Entry::Occupied(entry) = self.entries.entry(coord) else {
            return Ok(None);
        };
        let chunk = entry.get().unpack(coord, pool).inspect_err(|error| {
            debug_assert!(false, "in-memory terrain at {coord:?}: {error}");
            tracing::error!(?coord, %error, "cannot restore unloaded terrain");
        })?;
        entry.remove();
        Ok(Some(chunk))
    }
}

impl ChunkPersistenceSink for ChunkArchive {
    type Error = std::convert::Infallible;

    fn flush_chunk(&mut self, chunk: &ChunkData) -> Result<(), Self::Error> {
        self.store(chunk);
        Ok(())
    }
}
