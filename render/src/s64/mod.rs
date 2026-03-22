use cosmos_core::coord::{LocalPos, CHUNK_VOLUME};
use cosmos_core::voxel::MaterialId;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct S64 {
    pub data: Box<[u64]>,
}

impl S64 {
    #[must_use]
    pub fn new(data: Box<[u64]>) -> Self {
        Self { data }
    }
}

#[derive(Debug, Default)]
pub struct S64Builder {
    buffer: Vec<u64>,
}

impl S64Builder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn build_for_chunk_material(&mut self, material: &[MaterialId; CHUNK_VOLUME]) -> S64 {
        // Phase 1 scaffold: reserve deterministic size; real S64 encoding lands next.
        let words = (CHUNK_VOLUME + 63) / 64;
        self.buffer.clear();
        self.buffer.resize(words, 0);
        for (i, &mat) in material.iter().enumerate() {
            if mat != 0 {
                let word = i / 64;
                let bit = i % 64;
                self.buffer[word] |= 1u64 << bit;
            }
        }
        S64::new(self.buffer.clone().into_boxed_slice())
    }

    #[allow(dead_code)]
    fn _local_to_linear(local: LocalPos) -> usize {
        local.to_index()
    }
}
