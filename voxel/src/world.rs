use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::voxel::Voxel;
use rustc_hash::FxHashMap;

use crate::chunk::ChunkData;

#[derive(Debug, Default)]
pub struct VoxelWorld {
    chunks: FxHashMap<ChunkCoord, ChunkData>,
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
    pub fn chunk(&self, coord: ChunkCoord) -> Option<&ChunkData> {
        self.chunks.get(&coord)
    }

    pub fn chunk_mut(&mut self, coord: ChunkCoord) -> Option<&mut ChunkData> {
        self.chunks.get_mut(&coord)
    }

    pub fn insert_chunk(&mut self, chunk: ChunkData) -> Option<ChunkData> {
        self.chunks.insert(chunk.coord(), chunk)
    }

    pub fn remove_chunk(&mut self, coord: ChunkCoord) -> Option<ChunkData> {
        self.chunks.remove(&coord)
    }

    pub fn ensure_chunk(&mut self, coord: ChunkCoord) -> &mut ChunkData {
        self.chunks.entry(coord).or_insert_with(|| ChunkData::new(coord))
    }

    #[must_use]
    pub fn voxel(&self, world_pos: WorldPos) -> Option<Voxel> {
        let (chunk_coord, local_pos) = world_pos.to_chunk_and_local();
        self.chunk(chunk_coord).map(|chunk| chunk.voxel(local_pos))
    }

    pub fn set_voxel(&mut self, world_pos: WorldPos, voxel: Voxel) -> Voxel {
        let (chunk_coord, local_pos) = world_pos.to_chunk_and_local();
        self.ensure_chunk(chunk_coord).set_voxel(local_pos, voxel)
    }

    pub fn iter_chunks(&self) -> impl Iterator<Item = (&ChunkCoord, &ChunkData)> {
        self.chunks.iter()
    }
}
