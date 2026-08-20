use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::voxel::Voxel;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::chunk::ChunkData;

#[derive(Debug, Default)]
pub struct VoxelWorld {
    chunks: FxHashMap<ChunkCoord, ChunkData>,
    dirty: FxHashSet<ChunkCoord>,
    edited: FxHashSet<ChunkCoord>,
}

impl VoxelWorld {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    #[must_use]
    pub fn get_chunk(&self, coord: ChunkCoord) -> Option<&ChunkData> {
        self.chunks.get(&coord)
    }

    pub fn get_chunk_mut(&mut self, coord: ChunkCoord) -> Option<&mut ChunkData> {
        let chunk = self.chunks.get_mut(&coord)?;
        self.dirty.insert(coord);
        self.edited.insert(coord);
        Some(chunk)
    }

    pub fn get_or_create_chunk(&mut self, coord: ChunkCoord) -> &mut ChunkData {
        self.dirty.insert(coord);
        self.edited.insert(coord);
        self.chunks
            .entry(coord)
            .or_insert_with(|| ChunkData::new(coord))
    }

    pub fn insert_chunk(&mut self, chunk: ChunkData) -> Option<ChunkData> {
        let coord = chunk.coord();
        self.dirty.insert(coord);
        self.chunks.insert(coord, chunk)
    }

    pub fn remove_chunk(&mut self, coord: ChunkCoord) -> Option<ChunkData> {
        self.dirty.insert(coord);
        self.edited.remove(&coord);
        self.chunks.remove(&coord)
    }

    /// Whether anything has reached into this chunk since it was generated.
    ///
    /// Terrain is a deterministic function of the planet and the coordinate,
    /// so an untouched chunk can be dropped and regenerated identically later.
    /// A chunk somebody has built in cannot: unloading it would throw the
    /// player's work away. Generation itself does not set this — only the
    /// paths that hand out `&mut ChunkData`.
    #[must_use]
    pub fn is_edited(&self, coord: ChunkCoord) -> bool {
        self.edited.contains(&coord)
    }

    #[must_use]
    pub fn edited_chunks(&self) -> impl Iterator<Item = ChunkCoord> + '_ {
        self.edited.iter().copied()
    }

    #[must_use]
    pub fn get_voxel(&self, world_pos: WorldPos) -> Voxel {
        let (chunk_coord, local_pos) = world_pos.to_chunk_and_local();
        self.get_chunk(chunk_coord)
            .map(|chunk| chunk.get(local_pos))
            .unwrap_or(Voxel::VACUUM)
    }

    pub fn set_voxel(&mut self, world_pos: WorldPos, voxel: Voxel) -> Voxel {
        let (chunk_coord, local_pos) = world_pos.to_chunk_and_local();
        self.get_or_create_chunk(chunk_coord).set(local_pos, voxel)
    }

    #[must_use]
    pub fn dirty_chunks(&self) -> impl Iterator<Item = ChunkCoord> + '_ {
        self.dirty.iter().copied()
    }

    pub fn clear_dirty(&mut self) {
        self.dirty.clear();
    }

    pub fn iter_chunks(&self) -> impl Iterator<Item = (&ChunkCoord, &ChunkData)> {
        self.chunks.iter()
    }
}
