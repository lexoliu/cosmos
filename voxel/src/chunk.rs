use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_core::voxel::{MaterialId, Voxel};

const DEFAULT_TEMPERATURE_K: u16 = 293;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkExtData {
    pub fluid_type: [u8; CHUNK_VOLUME],
    pub fluid_level: [u8; CHUNK_VOLUME],
    pub temperature: [u16; CHUNK_VOLUME],
    pub pressure: [u16; CHUNK_VOLUME],
}

impl ChunkExtData {
    #[must_use]
    pub fn new_default() -> Self {
        Self {
            fluid_type: [0; CHUNK_VOLUME],
            fluid_level: [0; CHUNK_VOLUME],
            temperature: [DEFAULT_TEMPERATURE_K; CHUNK_VOLUME],
            pressure: [0; CHUNK_VOLUME],
        }
    }

    #[must_use]
    pub fn is_all_default(&self) -> bool {
        self.fluid_type.iter().all(|&v| v == 0)
            && self.fluid_level.iter().all(|&v| v == 0)
            && self.temperature.iter().all(|&v| v == DEFAULT_TEMPERATURE_K)
            && self.pressure.iter().all(|&v| v == 0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkData {
    coord: ChunkCoord,
    pub material: Box<[MaterialId; CHUNK_VOLUME]>,
    pub ext: Option<Box<ChunkExtData>>,
}

impl ChunkData {
    #[must_use]
    pub fn new(coord: ChunkCoord) -> Self {
        Self {
            coord,
            material: Box::new([0; CHUNK_VOLUME]),
            ext: None,
        }
    }

    #[must_use]
    pub fn from_parts(
        coord: ChunkCoord,
        material: Box<[MaterialId; CHUNK_VOLUME]>,
        ext: Option<Box<ChunkExtData>>,
    ) -> Self {
        Self {
            coord,
            material,
            ext,
        }
    }

    #[must_use]
    pub fn coord(&self) -> ChunkCoord {
        self.coord
    }

    #[must_use]
    pub fn get(&self, local_pos: LocalPos) -> Voxel {
        let index = local_pos.to_index();
        let material = self.material[index];

        let Some(ext) = self.ext.as_deref() else {
            return Voxel {
                material,
                fluid_type: 0,
                fluid_level: 0,
                temperature: DEFAULT_TEMPERATURE_K,
                pressure: 0,
            };
        };

        Voxel {
            material,
            fluid_type: ext.fluid_type[index],
            fluid_level: ext.fluid_level[index],
            temperature: ext.temperature[index],
            pressure: ext.pressure[index],
        }
    }

    pub fn set(&mut self, local_pos: LocalPos, voxel: Voxel) -> Voxel {
        let index = local_pos.to_index();
        let prev = self.get(local_pos);

        self.material[index] = voxel.material;

        let needs_ext = voxel.fluid_type != 0
            || voxel.fluid_level != 0
            || voxel.temperature != DEFAULT_TEMPERATURE_K
            || voxel.pressure != 0;

        if needs_ext {
            let ext = self
                .ext
                .get_or_insert_with(|| Box::new(ChunkExtData::new_default()));
            ext.fluid_type[index] = voxel.fluid_type;
            ext.fluid_level[index] = voxel.fluid_level;
            ext.temperature[index] = voxel.temperature;
            ext.pressure[index] = voxel.pressure;
        } else if let Some(ext) = self.ext.as_deref_mut() {
            // Preserve invariant: ext is optional, but if present keep it consistent.
            ext.fluid_type[index] = 0;
            ext.fluid_level[index] = 0;
            ext.temperature[index] = DEFAULT_TEMPERATURE_K;
            ext.pressure[index] = 0;

            if ext.is_all_default() {
                self.ext = None;
            }
        }

        prev
    }

    pub fn fill_material(&mut self, material: MaterialId) {
        self.material.fill(material);
        if let Some(ext) = self.ext.as_deref() {
            if !ext.is_all_default() {
                panic!("fill_material called but ext contains non-default values");
            }
        }
        self.ext = None;
    }

    #[must_use]
    pub fn is_uniform(&self) -> bool {
        let Some((&first, rest)) = self.material.split_first() else {
            return true;
        };

        if !rest.iter().all(|&m| m == first) {
            return false;
        }

        self.ext.as_deref().is_none_or(ChunkExtData::is_all_default)
    }
}
