use std::io::Read;
use std::sync::Arc;

use bitcode::{Decode, Encode};
use cosmos_core::coord::{CHUNK_SIZE, ChunkCoord, LocalPos};
use cosmos_voxel::packed::{PackedChunk, UnpackError};
pub use cosmos_voxel::packed::{rle_encode_u8, rle_encode_u16};
use cosmos_voxel::{ChunkData, ChunkPool};
use rustc_hash::FxHashMap;

use crate::error::CodecError;
use crate::record::{ChunkAgriRecord, ChunkRecord, CropStateRecord, SoilStateRecord};

/// Default zstd compression level used for chunk persistence.
pub const ZSTD_COMPRESSION_LEVEL: i32 = 3;

/// Maximum allowed decompressed byte length of a single `CHUNK_TABLE` payload.
pub const MAX_DECOMPRESSED_CHUNK_BYTES: usize = 2 * 1024 * 1024;

const CHUNK_WIRE_VERSION: u8 = 1;

/// Full persisted chunk state decoded from a [`ChunkRecord`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedChunkBundle {
    /// Chunk voxel data together with its `latent_heat_j` and `ChunkBlockEntities` overlays.
    pub chunk: ChunkData,
    /// Sparse per-chunk agriculture crop and soil overlay.
    pub agri: ChunkAgriRecord,
}

#[derive(Encode, Decode)]
struct ChunkWirePayload {
    version: u8,
    coord: ChunkCoord,
    voxels: Arc<PackedChunk>,
    crops: Vec<(LocalPos, CropStateRecord)>,
    soils: Vec<(LocalPos, SoilStateRecord)>,
}

impl From<UnpackError> for CodecError {
    fn from(value: UnpackError) -> Self {
        match value {
            UnpackError::InvalidRle(text) => Self::InvalidRle(text),
            UnpackError::InvalidOverlay(text) => Self::BitcodeDecode(text),
        }
    }
}

/// Decode a stream of `u16` values, checking the exact output size.
///
/// # Errors
/// Returns [`CodecError::InvalidRle`] on malformed data or a length mismatch.
pub fn rle_decode_u16(bytes: &[u8], expected_len: usize) -> Result<Vec<u16>, CodecError> {
    let mut values = vec![0; expected_len];
    cosmos_voxel::packed::rle_decode_u16(bytes, &mut values)?;
    Ok(values)
}

/// Decode a stream of `u8` values, checking the exact output size.
///
/// # Errors
/// Returns [`CodecError::InvalidRle`] on malformed data or a length mismatch.
pub fn rle_decode_u8(bytes: &[u8], expected_len: usize) -> Result<Vec<u8>, CodecError> {
    let mut values = vec![0; expected_len];
    cosmos_voxel::packed::rle_decode_u8(bytes, &mut values)?;
    Ok(values)
}

/// Encodes a [`ChunkData`] and optional [`ChunkAgriRecord`] via RLE + `zstd`.
///
/// Persists materials, [`cosmos_voxel::ChunkExtData`], sparse `latent_heat_j`, and sparse
/// [`cosmos_voxel::ChunkBlockEntities`] together inside a single compressed bundle.
///
/// # Errors
/// Returns [`CodecError::Zstd`] if compression fails.
pub fn encode_chunk_bundle(
    chunk: &ChunkData,
    agri: Option<&ChunkAgriRecord>,
) -> Result<ChunkRecord, CodecError> {
    encode_packed_chunk(chunk.coord(), Arc::new(PackedChunk::from(chunk)), agri)
}

/// Serialize an evicted chunk without allocating or expanding its voxel arrays.
///
/// # Errors
/// Returns [`CodecError::Zstd`] if compression fails.
pub fn encode_packed_chunk(
    coord: ChunkCoord,
    voxels: Arc<PackedChunk>,
    agri: Option<&ChunkAgriRecord>,
) -> Result<ChunkRecord, CodecError> {
    let mut crop_vec = agri.map_or_default(|a| {
        a.crops
            .iter()
            .map(|(pos, crop)| (*pos, crop.clone()))
            .collect::<Vec<_>>()
    });
    crop_vec.sort_by_key(|(pos, _)| pos.to_index());

    let mut soil_vec = agri.map_or_default(|a| {
        a.soils
            .iter()
            .map(|(pos, soil)| (*pos, soil.clone()))
            .collect::<Vec<_>>()
    });
    soil_vec.sort_by_key(|(pos, _)| pos.to_index());

    let payload = ChunkWirePayload {
        version: CHUNK_WIRE_VERSION,
        coord,
        voxels,
        crops: crop_vec,
        soils: soil_vec,
    };

    let raw = bitcode::encode(&payload);
    let compressed_chunk = zstd::bulk::compress(&raw, ZSTD_COMPRESSION_LEVEL)
        .map_err(|err| CodecError::Zstd(err.to_string()))?;

    Ok(ChunkRecord {
        coord,
        compressed_chunk,
    })
}

/// Decompresses `zstd` + RLE streams and reconstructs the [`ChunkData`] (with `latent_heat_j`
/// and `ChunkBlockEntities`) plus its [`ChunkAgriRecord`] overlay.
///
/// # Errors
/// Returns [`CodecError`] if zstd decompression, payload size bounds, bitcode decoding, RLE
/// reconstruction, or bounds/finite validation fails.
pub fn decode_chunk_bundle(record: &ChunkRecord) -> Result<DecodedChunkBundle, CodecError> {
    let mut decoder = zstd::stream::Decoder::new(record.compressed_chunk.as_slice())
        .map_err(|err| CodecError::Zstd(err.to_string()))?;
    let mut decompressed = Vec::new();
    let limit = MAX_DECOMPRESSED_CHUNK_BYTES as u64;
    decoder
        .by_ref()
        .take(limit + 1)
        .read_to_end(&mut decompressed)
        .map_err(|err| CodecError::Zstd(err.to_string()))?;
    if decompressed.len() > MAX_DECOMPRESSED_CHUNK_BYTES {
        return Err(CodecError::DecompressedTooLarge {
            limit: MAX_DECOMPRESSED_CHUNK_BYTES,
        });
    }

    let payload = bitcode::decode::<ChunkWirePayload>(&decompressed)
        .map_err(|err| CodecError::BitcodeDecode(err.to_string()))?;
    if payload.version != CHUNK_WIRE_VERSION {
        return Err(CodecError::BitcodeDecode(format!(
            "unsupported chunk payload version {}",
            payload.version
        )));
    }
    if payload.coord != record.coord {
        return Err(CodecError::BitcodeDecode(format!(
            "chunk coordinate mismatch: record {:?} vs payload {:?}",
            record.coord, payload.coord
        )));
    }

    let chunk = payload
        .voxels
        .unpack(payload.coord, &mut ChunkPool::default())?;
    let mut crops = FxHashMap::default();
    for (pos, crop) in payload.crops {
        validate_local_pos(pos, "agri.crops")?;
        validate_finite(crop.water_deficit, "crop.water_deficit")?;
        validate_finite(crop.nutrient_deficit, "crop.nutrient_deficit")?;
        if crops.insert(pos, crop).is_some() {
            return Err(CodecError::BitcodeDecode(format!(
                "duplicate crop entry at {pos:?}"
            )));
        }
    }

    let mut soils = FxHashMap::default();
    for (pos, soil) in payload.soils {
        validate_local_pos(pos, "agri.soils")?;
        validate_finite(soil.moisture, "soil.moisture")?;
        validate_finite(soil.nutrient, "soil.nutrient")?;
        if soils.insert(pos, soil).is_some() {
            return Err(CodecError::BitcodeDecode(format!(
                "duplicate soil entry at {pos:?}"
            )));
        }
    }

    Ok(DecodedChunkBundle {
        chunk,
        agri: ChunkAgriRecord { crops, soils },
    })
}

fn validate_local_pos(pos: LocalPos, field: &'static str) -> Result<(), CodecError> {
    if usize::from(pos.x) >= CHUNK_SIZE
        || usize::from(pos.y) >= CHUNK_SIZE
        || usize::from(pos.z) >= CHUNK_SIZE
    {
        return Err(CodecError::BitcodeDecode(format!(
            "out-of-bounds LocalPos {pos:?} in {field}"
        )));
    }
    Ok(())
}

fn validate_finite(value: f32, field: &'static str) -> Result<(), CodecError> {
    if !value.is_finite() {
        return Err(CodecError::BitcodeDecode(format!(
            "non-finite f32 {value} in {field}"
        )));
    }
    Ok(())
}
