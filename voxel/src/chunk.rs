use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_core::voxel::Voxel;
use rustc_hash::FxHashMap;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChunkExtData {
    metadata: FxHashMap<LocalPos, u32>,
}

impl ChunkExtData {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.metadata.is_empty()
    }

    #[must_use]
    pub fn get(&self, local_pos: LocalPos) -> Option<u32> {
        self.metadata.get(&local_pos).copied()
    }

    pub fn insert(&mut self, local_pos: LocalPos, value: u32) -> Option<u32> {
        self.metadata.insert(local_pos, value)
    }

    pub fn remove(&mut self, local_pos: LocalPos) -> Option<u32> {
        self.metadata.remove(&local_pos)
    }

    pub fn clear(&mut self) {
        self.metadata.clear();
    }

    pub fn iter(&self) -> impl Iterator<Item = (LocalPos, u32)> + '_ {
        self.metadata.iter().map(|(&local_pos, &value)| (local_pos, value))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkData {
    coord: ChunkCoord,
    voxels: Box<[Voxel; CHUNK_VOLUME]>,
    ext: ChunkExtData,
}

impl ChunkData {
    #[must_use]
    pub fn new(coord: ChunkCoord) -> Self {
        Self {
            coord,
            voxels: Box::new([Voxel::VACUUM; CHUNK_VOLUME]),
            ext: ChunkExtData::new(),
        }
    }

    #[must_use]
    pub fn coord(&self) -> ChunkCoord {
        self.coord
    }

    #[must_use]
    pub fn voxel(&self, local_pos: LocalPos) -> Voxel {
        self.voxels[local_pos.to_index()]
    }

    pub fn voxel_mut(&mut self, local_pos: LocalPos) -> &mut Voxel {
        &mut self.voxels[local_pos.to_index()]
    }

    pub fn set_voxel(&mut self, local_pos: LocalPos, voxel: Voxel) -> Voxel {
        std::mem::replace(self.voxel_mut(local_pos), voxel)
    }

    pub fn fill(&mut self, voxel: Voxel) {
        self.voxels.fill(voxel);
    }

    pub fn iter(&self) -> impl Iterator<Item = (LocalPos, Voxel)> + '_ {
        self.voxels
            .iter()
            .copied()
            .enumerate()
            .map(|(index, voxel)| (LocalPos::from_index(index), voxel))
    }

    #[must_use]
    pub fn ext(&self) -> &ChunkExtData {
        &self.ext
    }

    pub fn ext_mut(&mut self) -> &mut ChunkExtData {
        &mut self.ext
    }
}
