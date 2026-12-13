use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_core::voxel::{
    DEFAULT_TEMPERATURE_KELVIN, MaterialId, Voxel, decode_pressure_pascal,
    decode_temperature_kelvin, encode_pressure_pascal, encode_temperature_kelvin,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkExtData {
    pub fluid_type: [MaterialId; CHUNK_VOLUME],
    pub fluid_level: [u8; CHUNK_VOLUME],
    pub temperature: [u16; CHUNK_VOLUME],
    pub pressure: [u16; CHUNK_VOLUME],
}

impl ChunkExtData {
    #[must_use]
    pub fn new_default() -> Self {
        let default_temp = encode_temperature_kelvin(DEFAULT_TEMPERATURE_KELVIN);
        Self {
            fluid_type: [0; CHUNK_VOLUME],
            fluid_level: [0; CHUNK_VOLUME],
            temperature: [default_temp; CHUNK_VOLUME],
            pressure: [0; CHUNK_VOLUME],
        }
    }

    #[must_use]
    pub fn is_all_default(&self) -> bool {
        let default_temp = encode_temperature_kelvin(DEFAULT_TEMPERATURE_KELVIN);
        self.fluid_type.iter().all(|&v| v == 0)
            && self.fluid_level.iter().all(|&v| v == 0)
            && self.temperature.iter().all(|&v| v == default_temp)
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
            return Voxel::solid(material);
        };

        Voxel::new(
            material,
            ext.fluid_type[index],
            ext.fluid_level[index],
            decode_temperature_kelvin(ext.temperature[index]),
            decode_pressure_pascal(ext.pressure[index]),
        )
    }

    pub fn set(&mut self, local_pos: LocalPos, voxel: Voxel) -> Voxel {
        let index = local_pos.to_index();
        let prev = self.get(local_pos);

        self.material[index] = voxel.material;

        let default_temp = encode_temperature_kelvin(DEFAULT_TEMPERATURE_KELVIN);
        let temp_raw = encode_temperature_kelvin(voxel.temperature_kelvin());
        let pressure_raw = encode_pressure_pascal(voxel.pressure_pascal());

        let needs_ext = voxel.fluid_type != 0
            || voxel.fluid_level != 0
            || temp_raw != default_temp
            || pressure_raw != 0;

        if needs_ext {
            let ext = self
                .ext
                .get_or_insert_with(|| Box::new(ChunkExtData::new_default()));
            ext.fluid_type[index] = voxel.fluid_type;
            ext.fluid_level[index] = voxel.fluid_level;
            ext.temperature[index] = temp_raw;
            ext.pressure[index] = pressure_raw;
        } else if let Some(ext) = self.ext.as_deref_mut() {
            // Preserve invariant: ext is optional, but if present keep it consistent.
            ext.fluid_type[index] = 0;
            ext.fluid_level[index] = 0;
            ext.temperature[index] = default_temp;
            ext.pressure[index] = 0;

            if ext.is_all_default() {
                self.ext = None;
            }
        }

        prev
    }

    pub fn fill_material(&mut self, material: MaterialId) {
        self.material.fill(material);
        if let Some(ext) = self.ext.as_deref()
            && !ext.is_all_default()
        {
            panic!("fill_material called but ext contains non-default values");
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
