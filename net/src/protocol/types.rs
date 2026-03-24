use bitcode::{Decode, Encode};
use cosmos_core::actor::ActorPose;
use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, WorldPos};
use cosmos_core::creature::{BodyVariation, DropEntry};
use cosmos_core::script::{ComputeChip, ScriptLanguage};
use cosmos_core::voxel::MaterialId;
use cosmos_voxel::{ChunkData, ChunkExtData};
use serde::{Deserialize, Serialize};

use crate::protocol::{ChunkSnapshotField, ProtocolError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct SessionId(pub u64);

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Encode, Decode,
)]
pub struct Tick(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct ScriptId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct PlayerId(pub u64);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct ScriptData {
    pub pos: WorldPos,
    pub chip: ComputeChip,
    pub language: ScriptLanguage,
    pub running: bool,
    pub source_code: String,
    pub wasm_bytes: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct SubscribeRegion {
    pub center: ChunkCoord,
    pub radius: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct Vec3Wire {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3Wire {
    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct ChunkDataPacket {
    pub coord: ChunkCoord,
    pub compressed_bytes: Vec<u8>,
}

impl ChunkDataPacket {
    #[must_use]
    pub fn from_uncompressed(coord: ChunkCoord, bytes: &[u8]) -> Self {
        Self {
            coord,
            compressed_bytes: lz4_flex::compress_prepend_size(bytes),
        }
    }

    pub fn decompress(&self) -> Result<Vec<u8>, lz4_flex::block::DecompressError> {
        lz4_flex::decompress_size_prepended(&self.compressed_bytes)
    }

    pub fn encode_chunk(chunk: &ChunkData) -> Result<Self, ProtocolError> {
        let ext = chunk.ext.as_deref();
        let record = ChunkSnapshot {
            material: chunk.material.as_slice().to_vec(),
            fluid_type: ext.map_or_else(Vec::new, |ext| ext.fluid_type.to_vec()),
            fluid_level: ext.map_or_else(Vec::new, |ext| ext.fluid_level.to_vec()),
            temperature: ext.map_or_else(Vec::new, |ext| ext.temperature.to_vec()),
            pressure: ext.map_or_else(Vec::new, |ext| ext.pressure.to_vec()),
        };
        Ok(Self::from_uncompressed(
            chunk.coord(),
            &bitcode::encode(&record),
        ))
    }

    pub fn decode_chunk(&self) -> Result<ChunkData, ProtocolError> {
        let bytes = self.decompress()?;
        let record = bitcode::decode::<ChunkSnapshot>(&bytes)
            .map_err(|error| ProtocolError::ChunkSnapshotDecode(error.to_string()))?;
        record.into_chunk(self.coord)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct VoxelChange {
    pub pos: WorldPos,
    pub material: u16,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct CreatureSpawn {
    pub creature_id: u64,
    pub species_name: String,
    pub pose: ActorPose,
    pub material: MaterialId,
    pub variation: BodyVariation,
    pub health: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct CreatureUpdate {
    pub creature_id: u64,
    pub pose: ActorPose,
    pub health: f32,
    pub hunger: f32,
    pub fear: f32,
    pub fatigue: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct CreatureDeath {
    pub creature_id: u64,
    pub pose: ActorPose,
    pub drops: Vec<DropEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
struct ChunkSnapshot {
    material: Vec<u16>,
    fluid_type: Vec<u8>,
    fluid_level: Vec<u8>,
    temperature: Vec<u16>,
    pressure: Vec<u16>,
}

impl ChunkSnapshot {
    fn into_chunk(self, coord: ChunkCoord) -> Result<ChunkData, ProtocolError> {
        let material: Box<[u16; CHUNK_VOLUME]> =
            self.material.try_into().map_err(|values: Vec<u16>| {
                ProtocolError::chunk_snapshot_len(
                    ChunkSnapshotField::Material,
                    CHUNK_VOLUME,
                    values.len(),
                )
            })?;
        let ext = if self.fluid_type.is_empty()
            && self.fluid_level.is_empty()
            && self.temperature.is_empty()
            && self.pressure.is_empty()
        {
            None
        } else {
            Some(Box::new(ChunkExtData {
                fluid_type: self.fluid_type.try_into().map_err(|values: Vec<u8>| {
                    ProtocolError::chunk_snapshot_len(
                        ChunkSnapshotField::FluidType,
                        CHUNK_VOLUME,
                        values.len(),
                    )
                })?,
                fluid_level: self.fluid_level.try_into().map_err(|values: Vec<u8>| {
                    ProtocolError::chunk_snapshot_len(
                        ChunkSnapshotField::FluidLevel,
                        CHUNK_VOLUME,
                        values.len(),
                    )
                })?,
                temperature: self.temperature.try_into().map_err(|values: Vec<u16>| {
                    ProtocolError::chunk_snapshot_len(
                        ChunkSnapshotField::Temperature,
                        CHUNK_VOLUME,
                        values.len(),
                    )
                })?,
                pressure: self.pressure.try_into().map_err(|values: Vec<u16>| {
                    ProtocolError::chunk_snapshot_len(
                        ChunkSnapshotField::Pressure,
                        CHUNK_VOLUME,
                        values.len(),
                    )
                })?,
            }))
        };
        Ok(ChunkData::from_parts(coord, material, ext))
    }
}
