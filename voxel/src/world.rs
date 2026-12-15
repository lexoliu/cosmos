//! Authoritative in-memory voxel world index with 512-bit L1 render-dirty
//! masks, storage-dirty tracking, pooled chunk allocation, and persistence-backed
//! chunk eviction.

use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
use cosmos_core::voxel::Voxel;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::block_entity::BlockEntity;
use crate::chunk::ChunkData;
use crate::dirty::{
    L1_DIRTY_ALL, L1_DIRTY_EMPTY, L1DirtyMask, l1_is_empty, l1_merge, l1_set_dirty,
};
use crate::pool::ChunkPool;

/// Persistence sink invoked before a storage-dirty chunk is evicted from RAM.
pub trait ChunkPersistenceSink {
    /// Persistence error returned if flushing fails.
    type Error;

    /// Durably persists `chunk` (voxels, extension slab, latent heat remainders,
    /// and block entities) before eviction.
    ///
    /// # Errors
    ///
    /// Returns an error if the chunk could not be durably written. On error,
    /// [`VoxelWorld`] keeps the chunk resident and leaves it marked storage-dirty.
    fn flush_chunk(&mut self, chunk: &ChunkData) -> Result<(), Self::Error>;
}

/// Outcome of attempting to evict a single chunk from [`VoxelWorld`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictOutcome {
    /// Chunk was not loaded in memory.
    NotLoaded,
    /// Chunk was evicted and its backing buffers were returned to [`ChunkPool`].
    Evicted {
        /// `true` if the chunk was storage-dirty and flushed to persistence first.
        flushed: bool,
    },
}

/// Summary statistics returned by [`VoxelWorld::evict_chunks_where`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EvictionReport {
    /// Total chunks evicted and returned to [`ChunkPool`].
    pub evicted_chunks: usize,
    /// Subset of evicted chunks that were storage-dirty and flushed first.
    pub flushed_chunks: usize,
}

/// Authoritative in-memory voxel world owned by the single game thread.
#[derive(Debug, Default)]
pub struct VoxelWorld {
    chunks: FxHashMap<ChunkCoord, ChunkData>,
    render_dirty: FxHashMap<ChunkCoord, L1DirtyMask>,
    storage_dirty: FxHashSet<ChunkCoord>,
    pool: ChunkPool,
}

impl VoxelWorld {
    /// Creates an empty world with a lazily grown [`ChunkPool`] sized for the
    /// default view sphere (`2 200` chunks).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty world using the supplied [`ChunkPool`].
    #[must_use]
    pub fn with_pool(pool: ChunkPool) -> Self {
        Self {
            chunks: FxHashMap::default(),
            render_dirty: FxHashMap::default(),
            storage_dirty: FxHashSet::default(),
            pool,
        }
    }

    /// Creates an empty world with a [`ChunkPool`] pre-allocated for a spherical
    /// view radius in chunks.
    #[must_use]
    pub fn with_view_radius(view_radius_chunks: u32) -> Self {
        Self::with_pool(ChunkPool::for_view_radius(view_radius_chunks))
    }

    /// Returns `true` if no chunks are currently loaded in RAM.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Returns the number of chunks currently resident in RAM.
    #[must_use]
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    /// Returns a shared reference to the backing [`ChunkPool`].
    #[must_use]
    pub const fn pool(&self) -> &ChunkPool {
        &self.pool
    }

    /// Returns a mutable reference to the backing [`ChunkPool`].
    pub const fn pool_mut(&mut self) -> &mut ChunkPool {
        &mut self.pool
    }

    /// Allocates an empty chunk at `coord` using this world's [`ChunkPool`].
    #[must_use]
    pub fn allocate_chunk(&mut self, coord: ChunkCoord) -> ChunkData {
        self.pool.acquire_chunk(coord)
    }

    /// Returns an owned chunk's backing buffers back to this world's [`ChunkPool`].
    pub fn recycle_chunk(&mut self, chunk: ChunkData) {
        self.pool.release_chunk(chunk);
    }

    /// Looks up a resident chunk by coordinate.
    #[must_use]
    pub fn get_chunk(&self, coord: ChunkCoord) -> Option<&ChunkData> {
        self.chunks.get(&coord)
    }

    /// Looks up a mutable resident chunk, conservatively marking all 512 L1
    /// sub-blocks render-dirty and marking the chunk storage-dirty.
    pub fn get_chunk_mut(&mut self, coord: ChunkCoord) -> Option<&mut ChunkData> {
        let chunk = self.chunks.get_mut(&coord)?;
        chunk.mark_all_l1_dirty();
        self.render_dirty.insert(coord, L1_DIRTY_ALL);
        self.storage_dirty.insert(coord);
        Some(chunk)
    }

    /// Mutates a resident chunk while propagating only the fine-grained 512-bit
    /// L1 sub-blocks touched during `f` into `render_dirty`, and marking the
    /// chunk `storage_dirty`.
    pub fn with_chunk_mut<R>(
        &mut self,
        coord: ChunkCoord,
        f: impl FnOnce(&mut ChunkData) -> R,
    ) -> Option<R> {
        let chunk = self.chunks.get_mut(&coord)?;
        let prior_mask = chunk.take_l1_dirty_mask();
        let result = f(chunk);
        let new_mask = chunk.take_l1_dirty_mask();

        let mut combined = prior_mask;
        l1_merge(&mut combined, &new_mask);
        if !l1_is_empty(&combined) {
            let entry = self.render_dirty.entry(coord).or_insert(L1_DIRTY_EMPTY);
            l1_merge(entry, &combined);
        }
        self.storage_dirty.insert(coord);
        Some(result)
    }

    /// Returns a mutable reference to the chunk at `coord`, acquiring a recycled
    /// buffer from [`ChunkPool`] if absent. Marks all 512 L1 sub-blocks
    /// render-dirty and marks the chunk storage-dirty.
    pub fn get_or_create_chunk(&mut self, coord: ChunkCoord) -> &mut ChunkData {
        self.render_dirty.insert(coord, L1_DIRTY_ALL);
        self.storage_dirty.insert(coord);
        let pool = &mut self.pool;
        let chunk = self
            .chunks
            .entry(coord)
            .or_insert_with(|| pool.acquire_chunk(coord));
        chunk.mark_all_l1_dirty();
        chunk
    }

    /// Inserts a generated or loaded chunk into the world.
    ///
    /// Marks all 512 L1 sub-blocks render-dirty so the renderer builds/uploads
    /// it, without marking the chunk storage-dirty.
    pub fn insert_chunk(&mut self, mut chunk: ChunkData) -> Option<ChunkData> {
        let coord = chunk.coord();
        chunk.mark_all_l1_dirty();
        self.render_dirty.insert(coord, L1_DIRTY_ALL);
        self.chunks.insert(coord, chunk)
    }

    /// Removes and returns a chunk without recycling its buffers.
    ///
    /// Marks all 512 L1 sub-blocks render-dirty so the renderer drops its GPU
    /// representation and clears any storage-dirty flag for `coord`.
    pub fn remove_chunk(&mut self, coord: ChunkCoord) -> Option<ChunkData> {
        self.render_dirty.insert(coord, L1_DIRTY_ALL);
        self.storage_dirty.remove(&coord);
        self.chunks.remove(&coord)
    }

    /// Reads the voxel at `world_pos`, returning [`Voxel::VACUUM`] if its chunk
    /// is not currently loaded.
    #[must_use]
    pub fn get_voxel(&self, world_pos: WorldPos) -> Voxel {
        let (chunk_coord, local_pos) = world_pos.to_chunk_and_local();
        self.get_chunk(chunk_coord)
            .map_or(Voxel::VACUUM, |chunk| chunk.get(local_pos))
    }

    /// Writes `voxel` at `world_pos`, setting only the affected `4x4x4` L1 bit
    /// in `render_dirty` and marking the chunk `storage_dirty`.
    ///
    /// If the target chunk is not resident, it is allocated from [`ChunkPool`].
    pub fn set_voxel(&mut self, world_pos: WorldPos, voxel: Voxel) -> Voxel {
        let (chunk_coord, local_pos) = world_pos.to_chunk_and_local();
        let pool = &mut self.pool;
        let chunk = self
            .chunks
            .entry(chunk_coord)
            .or_insert_with(|| pool.acquire_chunk(chunk_coord));
        let prev = chunk.set(local_pos, voxel);

        if prev.material != voxel.material
            || prev.fluid_type != voxel.fluid_type
            || (prev.fluid_level > 0) != (voxel.fluid_level > 0)
        {
            let mask = self
                .render_dirty
                .entry(chunk_coord)
                .or_insert(L1_DIRTY_EMPTY);
            l1_set_dirty(mask, local_pos);
        }
        if prev != voxel {
            self.storage_dirty.insert(chunk_coord);
        }
        prev
    }

    /// Write a voxel update for non-visual physical state (such as gas pressure
    /// or gas density equalization) that changes persistence state without
    /// altering solid/liquid rendering.
    pub fn set_voxel_non_visual(&mut self, pos: WorldPos, voxel: Voxel) -> Voxel {
        let (chunk_coord, local_pos) = pos.to_chunk_and_local();
        let pool = &mut self.pool;
        let chunk = self
            .chunks
            .entry(chunk_coord)
            .or_insert_with(|| pool.acquire_chunk(chunk_coord));
        let prev = chunk.set(local_pos, voxel);
        if prev != voxel {
            self.storage_dirty.insert(chunk_coord);
        }
        prev
    }

    /// Looks up a block entity at `world_pos`.
    #[must_use]
    pub fn get_block_entity(&self, world_pos: WorldPos) -> Option<&BlockEntity> {
        let (chunk_coord, local_pos) = world_pos.to_chunk_and_local();
        self.chunks
            .get(&chunk_coord)
            .and_then(|chunk| chunk.get_block_entity(local_pos))
    }

    /// Looks up a mutable block entity at `world_pos`, marking its chunk
    /// `storage_dirty` without invalidating render geometry.
    pub fn get_block_entity_mut(&mut self, world_pos: WorldPos) -> Option<&mut BlockEntity> {
        let (chunk_coord, local_pos) = world_pos.to_chunk_and_local();
        let entity = self
            .chunks
            .get_mut(&chunk_coord)?
            .get_block_entity_mut(local_pos)?;
        self.storage_dirty.insert(chunk_coord);
        Some(entity)
    }

    /// Inserts or replaces a block entity at `world_pos`, acquiring a pooled
    /// chunk if needed and marking the chunk `storage_dirty` (without dirtying
    /// voxel render geometry).
    pub fn insert_block_entity(
        &mut self,
        world_pos: WorldPos,
        entity: BlockEntity,
    ) -> Option<BlockEntity> {
        let (chunk_coord, local_pos) = world_pos.to_chunk_and_local();
        let pool = &mut self.pool;
        let chunk = self
            .chunks
            .entry(chunk_coord)
            .or_insert_with(|| pool.acquire_chunk(chunk_coord));
        let prev = chunk.insert_block_entity(local_pos, entity);
        self.storage_dirty.insert(chunk_coord);
        prev
    }

    /// Removes the block entity at `world_pos`, marking the chunk `storage_dirty`
    /// if an entity was present.
    pub fn remove_block_entity(&mut self, world_pos: WorldPos) -> Option<BlockEntity> {
        let (chunk_coord, local_pos) = world_pos.to_chunk_and_local();
        let removed = self
            .chunks
            .get_mut(&chunk_coord)?
            .remove_block_entity(local_pos);
        if removed.is_some() {
            self.storage_dirty.insert(chunk_coord);
        }
        removed
    }

    /// Reads the sparse latent heat remainder (`J`) at `world_pos`.
    #[must_use]
    pub fn latent_heat_j(&self, world_pos: WorldPos) -> f32 {
        let (chunk_coord, local_pos) = world_pos.to_chunk_and_local();
        self.chunks
            .get(&chunk_coord)
            .map_or(0.0, |chunk| chunk.latent_heat_j(local_pos))
    }

    /// Writes the sparse latent heat remainder (`J`) at `world_pos`, marking the
    /// chunk `storage_dirty` without invalidating render geometry.
    pub fn set_latent_heat_j(&mut self, world_pos: WorldPos, joules: f32) {
        let (chunk_coord, local_pos) = world_pos.to_chunk_and_local();
        if joules == 0.0 && !self.chunks.contains_key(&chunk_coord) {
            return;
        }
        let pool = &mut self.pool;
        let chunk = self
            .chunks
            .entry(chunk_coord)
            .or_insert_with(|| pool.acquire_chunk(chunk_coord));
        chunk.set_latent_heat_j(local_pos, joules);
        self.storage_dirty.insert(chunk_coord);
    }

    /// Returns the map of chunks with pending 512-bit L1 render-dirty masks.
    #[must_use]
    pub const fn render_dirty(&self) -> &FxHashMap<ChunkCoord, L1DirtyMask> {
        &self.render_dirty
    }

    /// Returns the 512-bit L1 render-dirty mask for `coord`, if dirty.
    #[must_use]
    pub fn render_dirty_mask(&self, coord: ChunkCoord) -> Option<&L1DirtyMask> {
        self.render_dirty.get(&coord)
    }

    /// Takes all pending 512-bit L1 render-dirty masks and clears both the world
    /// dirty table and per-chunk L1 masks.
    pub fn take_render_dirty(&mut self) -> FxHashMap<ChunkCoord, L1DirtyMask> {
        for &coord in self.render_dirty.keys() {
            if let Some(chunk) = self.chunks.get_mut(&coord) {
                chunk.clear_l1_dirty_mask();
            }
        }
        std::mem::take(&mut self.render_dirty)
    }

    /// Clears all pending render-dirty masks.
    pub fn clear_render_dirty(&mut self) {
        let _ = self.take_render_dirty();
    }

    /// Marks a single `4x4x4` L1 sub-block render-dirty without affecting storage-dirty state.
    pub fn mark_render_dirty(&mut self, coord: ChunkCoord, local_pos: LocalPos) {
        if let Some(chunk) = self.chunks.get_mut(&coord) {
            chunk.mark_l1_dirty(local_pos);
        }
        let mask = self.render_dirty.entry(coord).or_insert(L1_DIRTY_EMPTY);
        l1_set_dirty(mask, local_pos);
    }

    /// Marks all 512 L1 sub-blocks of `coord` render-dirty.
    pub fn mark_chunk_render_dirty(&mut self, coord: ChunkCoord) {
        if let Some(chunk) = self.chunks.get_mut(&coord) {
            chunk.mark_all_l1_dirty();
        }
        self.render_dirty.insert(coord, L1_DIRTY_ALL);
    }

    /// Returns the set of chunks modified since the last persistence flush.
    #[must_use]
    pub const fn storage_dirty(&self) -> &FxHashSet<ChunkCoord> {
        &self.storage_dirty
    }

    /// Returns `true` if `coord` has unpersisted modifications.
    #[must_use]
    pub fn is_storage_dirty(&self, coord: ChunkCoord) -> bool {
        self.storage_dirty.contains(&coord)
    }

    /// Takes and clears the set of chunks modified since the last persistence flush.
    pub fn take_storage_dirty(&mut self) -> FxHashSet<ChunkCoord> {
        std::mem::take(&mut self.storage_dirty)
    }

    /// Marks `coord` as having unpersisted modifications.
    pub fn mark_storage_dirty(&mut self, coord: ChunkCoord) {
        self.storage_dirty.insert(coord);
    }

    /// Clears all storage-dirty flags (call only after durable persistence).
    pub fn clear_storage_dirty(&mut self) {
        self.storage_dirty.clear();
    }

    /// Flushes all currently `storage_dirty` resident chunks to `sink` in
    /// deterministic coordinate order without evicting them.
    ///
    /// # Errors
    ///
    /// Stops and returns the first persistence error from `sink`. Any chunk not
    /// yet flushed remains marked `storage_dirty`.
    pub fn flush_storage_dirty<S: ChunkPersistenceSink>(
        &mut self,
        sink: &mut S,
    ) -> Result<usize, S::Error> {
        let mut coords: Vec<ChunkCoord> = self.storage_dirty.iter().copied().collect();
        coords.sort_unstable_by_key(|c| (c.x, c.y, c.z));

        let mut flushed = 0;
        for coord in coords {
            if let Some(chunk) = self.chunks.get(&coord) {
                sink.flush_chunk(chunk)?;
                flushed += 1;
            }
            self.storage_dirty.remove(&coord);
        }
        Ok(flushed)
    }

    /// Evicts a single chunk from RAM, flushing it to `sink` first if it is
    /// `storage_dirty`, and returns its backing buffers to [`ChunkPool`].
    ///
    /// If `sink.flush_chunk` returns an error, the chunk remains loaded and
    /// `storage_dirty` so no edits are lost.
    ///
    /// # Errors
    ///
    /// Propagates any error returned by `sink.flush_chunk`.
    pub fn evict_chunk<S: ChunkPersistenceSink>(
        &mut self,
        coord: ChunkCoord,
        sink: &mut S,
    ) -> Result<EvictOutcome, S::Error> {
        let Some(chunk) = self.chunks.get(&coord) else {
            self.storage_dirty.remove(&coord);
            return Ok(EvictOutcome::NotLoaded);
        };

        let flushed = if self.storage_dirty.contains(&coord) {
            sink.flush_chunk(chunk)?;
            true
        } else {
            false
        };

        self.storage_dirty.remove(&coord);
        self.render_dirty.insert(coord, L1_DIRTY_ALL);
        if let Some(chunk) = self.chunks.remove(&coord) {
            self.pool.release_chunk(chunk);
        }
        Ok(EvictOutcome::Evicted { flushed })
    }

    /// Evicts every resident chunk for which `should_evict(coord)` returns
    /// `true`, flushing `storage_dirty` chunks to `sink` in deterministic
    /// coordinate order before recycling their buffers into [`ChunkPool`].
    ///
    /// # Errors
    ///
    /// Stops and returns the first persistence error from `sink`. Chunks not
    /// yet evicted remain resident and intact.
    pub fn evict_chunks_where<F, S>(
        &mut self,
        mut should_evict: F,
        sink: &mut S,
    ) -> Result<EvictionReport, S::Error>
    where
        F: FnMut(ChunkCoord) -> bool,
        S: ChunkPersistenceSink,
    {
        let mut victims: Vec<ChunkCoord> = self
            .chunks
            .keys()
            .copied()
            .filter(|&coord| should_evict(coord))
            .collect();
        victims.sort_unstable_by_key(|c| (c.x, c.y, c.z));

        let mut report = EvictionReport::default();
        for coord in victims {
            if let EvictOutcome::Evicted { flushed } = self.evict_chunk(coord, sink)? {
                report.evicted_chunks += 1;
                if flushed {
                    report.flushed_chunks += 1;
                }
            }
        }
        self.pool.record_usage_sample();
        Ok(report)
    }

    /// Iterates over all resident chunks.
    pub fn iter_chunks(&self) -> impl Iterator<Item = (&ChunkCoord, &ChunkData)> {
        self.chunks.iter()
    }
}
