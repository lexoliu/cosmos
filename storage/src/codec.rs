use std::io::Read;

use bitcode::{Decode, Encode};
use cosmos_core::coord::{CHUNK_SIZE, CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_voxel::{ChunkData, ChunkExtData};
use rustc_hash::FxHashMap;

use crate::error::CodecError;
use crate::record::{
    BlockEntityRecord, ChunkAgriRecord, ChunkBlockEntitiesRecord, ChunkRecord, CropStateRecord,
    SoilStateRecord,
};

/// Default zstd compression level used for chunk persistence.
pub const ZSTD_COMPRESSION_LEVEL: i32 = 3;

/// Maximum allowed decompressed byte length of a single `CHUNK_TABLE` payload.
pub const MAX_DECOMPRESSED_CHUNK_BYTES: usize = 2 * 1024 * 1024;

const CHUNK_WIRE_VERSION: u8 = 1;

/// Full persisted chunk state decoded from a [`ChunkRecord`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedChunkBundle {
    /// Core voxel materials and optional extended fluid/thermal/pressure arrays.
    pub chunk: ChunkData,
    /// Sparse sub-step phase-transition enthalpy accumulator in joules.
    pub latent_heat_j: FxHashMap<LocalPos, f32>,
    /// Sparse per-chunk block entity overlay.
    pub block_entities: ChunkBlockEntitiesRecord,
    /// Sparse per-chunk agriculture crop and soil overlay.
    pub agri: ChunkAgriRecord,
}

#[derive(Debug, Clone, PartialEq, Encode, Decode)]
struct ChunkExtWirePayload {
    fluid_type: Vec<u8>,
    fluid_level: Vec<u8>,
    temperature: Vec<u8>,
    pressure: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Encode, Decode)]
struct ChunkWirePayload {
    version: u8,
    coord: ChunkCoord,
    material_rle: Vec<u8>,
    ext: Option<ChunkExtWirePayload>,
    latent_heat_j: Vec<(LocalPos, f32)>,
    block_entities: Vec<(LocalPos, BlockEntityRecord)>,
    crops: Vec<(LocalPos, CropStateRecord)>,
    soils: Vec<(LocalPos, SoilStateRecord)>,
}

fn push_repeat_header(out: &mut Vec<u8>, run_len: usize) {
    if run_len <= 128 {
        #[allow(clippy::cast_possible_truncation)]
        let tag = 0x80u8 + ((run_len - 2) as u8);
        out.push(tag);
    } else {
        out.push(0xFF);
        #[allow(clippy::cast_possible_truncation)]
        let len_u16 = run_len.min(usize::from(u16::MAX)) as u16;
        out.extend_from_slice(&len_u16.to_le_bytes());
    }
}

/// Run-length encodes a slice of `u16` values into a compact byte stream.
#[must_use]
pub fn rle_encode_u16(input: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len().min(512));
    let mut i = 0;
    while i < input.len() {
        let value = input[i];
        let mut run_len = 1usize;
        while i + run_len < input.len()
            && run_len < usize::from(u16::MAX)
            && input[i + run_len] == value
        {
            run_len += 1;
        }
        if run_len >= 2 {
            push_repeat_header(&mut out, run_len);
            out.extend_from_slice(&value.to_le_bytes());
            i += run_len;
        } else {
            let mut lit_len = 1usize;
            while i + lit_len < input.len() && lit_len < 127 {
                let next_idx = i + lit_len;
                if next_idx + 1 < input.len() && input[next_idx] == input[next_idx + 1] {
                    break;
                }
                lit_len += 1;
            }
            #[allow(clippy::cast_possible_truncation)]
            out.push(lit_len as u8);
            for &lit in &input[i..i + lit_len] {
                out.extend_from_slice(&lit.to_le_bytes());
            }
            i += lit_len;
        }
    }
    out
}

/// Decodes a `u16` RLE byte stream of exact length `expected_len`.
///
/// # Errors
/// Returns [`CodecError::InvalidRle`] if the stream is truncated, malformed, or mismatches `expected_len`.
pub fn rle_decode_u16(bytes: &[u8], expected_len: usize) -> Result<Vec<u16>, CodecError> {
    let mut out = Vec::with_capacity(expected_len);
    let mut pos = 0usize;
    while pos < bytes.len() {
        let tag = bytes[pos];
        pos += 1;
        if tag == 0 {
            return Err(CodecError::InvalidRle("encountered zero tag".to_owned()));
        }
        if tag <= 0x7F {
            let count = usize::from(tag);
            if out.len() + count > expected_len {
                return Err(CodecError::InvalidRle(
                    "literal run exceeds expected output length".to_owned(),
                ));
            }
            let needed_bytes = count * 2;
            if pos + needed_bytes > bytes.len() {
                return Err(CodecError::InvalidRle(
                    "truncated literal run in u16 RLE stream".to_owned(),
                ));
            }
            let (pairs, _) = bytes[pos..pos + needed_bytes].as_chunks::<2>();
            for pair in pairs {
                out.push(u16::from_le_bytes(*pair));
            }
            pos += needed_bytes;
        } else if tag <= 0xFE {
            let count = usize::from(tag - 0x80) + 2;
            if out.len() + count > expected_len {
                return Err(CodecError::InvalidRle(
                    "repeat run exceeds expected output length".to_owned(),
                ));
            }
            if pos + 2 > bytes.len() {
                return Err(CodecError::InvalidRle(
                    "truncated repeat value in u16 RLE stream".to_owned(),
                ));
            }
            let value = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            pos += 2;
            out.resize(out.len() + count, value);
        } else {
            if pos + 4 > bytes.len() {
                return Err(CodecError::InvalidRle(
                    "truncated extended repeat run in u16 RLE stream".to_owned(),
                ));
            }
            let count = usize::from(u16::from_le_bytes([bytes[pos], bytes[pos + 1]]));
            pos += 2;
            if count == 0 || out.len() + count > expected_len {
                return Err(CodecError::InvalidRle(
                    "extended repeat run out of bounds".to_owned(),
                ));
            }
            let value = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            pos += 2;
            out.resize(out.len() + count, value);
        }
    }
    if out.len() != expected_len {
        return Err(CodecError::InvalidRle(format!(
            "decoded {} u16 elements, expected {expected_len}",
            out.len()
        )));
    }
    Ok(out)
}

/// Run-length encodes a slice of `u8` values into a compact byte stream.
#[must_use]
pub fn rle_encode_u8(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len().min(512));
    let mut i = 0;
    while i < input.len() {
        let value = input[i];
        let mut run_len = 1usize;
        while i + run_len < input.len()
            && run_len < usize::from(u16::MAX)
            && input[i + run_len] == value
        {
            run_len += 1;
        }
        if run_len >= 2 {
            push_repeat_header(&mut out, run_len);
            out.push(value);
            i += run_len;
        } else {
            let mut lit_len = 1usize;
            while i + lit_len < input.len() && lit_len < 127 {
                let next_idx = i + lit_len;
                if next_idx + 1 < input.len() && input[next_idx] == input[next_idx + 1] {
                    break;
                }
                lit_len += 1;
            }
            #[allow(clippy::cast_possible_truncation)]
            out.push(lit_len as u8);
            out.extend_from_slice(&input[i..i + lit_len]);
            i += lit_len;
        }
    }
    out
}

/// Decodes a `u8` RLE byte stream of exact length `expected_len`.
///
/// # Errors
/// Returns [`CodecError::InvalidRle`] if the stream is truncated, malformed, or mismatches `expected_len`.
pub fn rle_decode_u8(bytes: &[u8], expected_len: usize) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::with_capacity(expected_len);
    let mut pos = 0usize;
    while pos < bytes.len() {
        let tag = bytes[pos];
        pos += 1;
        if tag == 0 {
            return Err(CodecError::InvalidRle("encountered zero tag".to_owned()));
        }
        if tag <= 0x7F {
            let count = usize::from(tag);
            if out.len() + count > expected_len {
                return Err(CodecError::InvalidRle(
                    "literal run exceeds expected output length".to_owned(),
                ));
            }
            if pos + count > bytes.len() {
                return Err(CodecError::InvalidRle(
                    "truncated literal run in u8 RLE stream".to_owned(),
                ));
            }
            out.extend_from_slice(&bytes[pos..pos + count]);
            pos += count;
        } else if tag <= 0xFE {
            let count = usize::from(tag - 0x80) + 2;
            if out.len() + count > expected_len {
                return Err(CodecError::InvalidRle(
                    "repeat run exceeds expected output length".to_owned(),
                ));
            }
            if pos >= bytes.len() {
                return Err(CodecError::InvalidRle(
                    "truncated repeat value in u8 RLE stream".to_owned(),
                ));
            }
            let value = bytes[pos];
            pos += 1;
            out.resize(out.len() + count, value);
        } else {
            if pos + 3 > bytes.len() {
                return Err(CodecError::InvalidRle(
                    "truncated extended repeat run in u8 RLE stream".to_owned(),
                ));
            }
            let count = usize::from(u16::from_le_bytes([bytes[pos], bytes[pos + 1]]));
            pos += 2;
            if count == 0 || out.len() + count > expected_len {
                return Err(CodecError::InvalidRle(
                    "extended repeat run out of bounds".to_owned(),
                ));
            }
            let value = bytes[pos];
            pos += 1;
            out.resize(out.len() + count, value);
        }
    }
    if out.len() != expected_len {
        return Err(CodecError::InvalidRle(format!(
            "decoded {} u8 elements, expected {expected_len}",
            out.len()
        )));
    }
    Ok(out)
}

/// Encodes a chunk and its sparse overlays (`latent_heat_j`, block entities, agriculture)
/// using an RLE pre-pass followed by `zstd` compression.
///
/// # Errors
/// Returns [`CodecError::Zstd`] if compression fails.
#[allow(clippy::implicit_hasher)]
pub fn encode_chunk_bundle(
    chunk: &ChunkData,
    latent_heat_j: Option<&FxHashMap<LocalPos, f32>>,
    block_entities: Option<&ChunkBlockEntitiesRecord>,
    agri: Option<&ChunkAgriRecord>,
) -> Result<ChunkRecord, CodecError> {
    let material_rle = rle_encode_u16(chunk.material.as_slice());

    let ext = chunk.ext.as_deref().map(|ext| {
        let fluid_types: Vec<u16> = ext.fluid_type.iter().copied().map(u16::from).collect();
        ChunkExtWirePayload {
            fluid_type: rle_encode_u16(&fluid_types),
            fluid_level: rle_encode_u8(&ext.fluid_level),
            temperature: rle_encode_u16(&ext.temperature),
            pressure: rle_encode_u16(&ext.pressure),
        }
    });

    let mut latent_vec = latent_heat_j
        .map_or_default(|map| map.iter().map(|(&pos, &j)| (pos, j)).collect::<Vec<_>>());
    latent_vec.sort_by_key(|(pos, _)| pos.to_index());

    let mut entity_vec = block_entities.map_or_default(|be| {
        be.entities
            .iter()
            .map(|(pos, entity)| (*pos, entity.clone()))
            .collect::<Vec<_>>()
    });
    entity_vec.sort_by_key(|(pos, _)| pos.to_index());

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
        coord: chunk.coord(),
        material_rle,
        ext,
        latent_heat_j: latent_vec,
        block_entities: entity_vec,
        crops: crop_vec,
        soils: soil_vec,
    };

    let raw = bitcode::encode(&payload);
    let compressed_chunk = zstd::bulk::compress(&raw, ZSTD_COMPRESSION_LEVEL)
        .map_err(|err| CodecError::Zstd(err.to_string()))?;

    Ok(ChunkRecord {
        coord: chunk.coord(),
        compressed_chunk,
    })
}

fn box_array_u16(
    vec: Vec<u16>,
    field: &'static str,
) -> Result<Box<[u16; CHUNK_VOLUME]>, CodecError> {
    vec.into_boxed_slice()
        .try_into()
        .map_err(|boxed: Box<[u16]>| CodecError::LengthMismatch {
            field,
            expected: CHUNK_VOLUME,
            actual: boxed.len(),
        })
}

fn box_array_u8(vec: Vec<u8>, field: &'static str) -> Result<Box<[u8; CHUNK_VOLUME]>, CodecError> {
    vec.into_boxed_slice()
        .try_into()
        .map_err(|boxed: Box<[u8]>| CodecError::LengthMismatch {
            field,
            expected: CHUNK_VOLUME,
            actual: boxed.len(),
        })
}

fn decode_chunk_ext(ext_payload: &ChunkExtWirePayload) -> Result<Box<ChunkExtData>, CodecError> {
    let fluid_type_u16 = rle_decode_u16(&ext_payload.fluid_type, CHUNK_VOLUME)?;
    let mut fluid_type_u8 = Vec::with_capacity(CHUNK_VOLUME);
    for ft in fluid_type_u16 {
        let narrowed = u8::try_from(ft).map_err(|_| {
            CodecError::BitcodeDecode(format!(
                "fluid_type {ft} exceeds current u8 voxel payload width"
            ))
        })?;
        fluid_type_u8.push(narrowed);
    }
    let fluid_type = box_array_u8(fluid_type_u8, "fluid_type")?;
    let fluid_level = box_array_u8(
        rle_decode_u8(&ext_payload.fluid_level, CHUNK_VOLUME)?,
        "fluid_level",
    )?;
    let temperature = box_array_u16(
        rle_decode_u16(&ext_payload.temperature, CHUNK_VOLUME)?,
        "temperature",
    )?;
    let pressure = box_array_u16(
        rle_decode_u16(&ext_payload.pressure, CHUNK_VOLUME)?,
        "pressure",
    )?;

    Ok(Box::new(ChunkExtData {
        fluid_type: *fluid_type,
        fluid_level: *fluid_level,
        temperature: *temperature,
        pressure: *pressure,
    }))
}

/// Decompresses `zstd` + RLE streams and reconstructs the chunk and its sparse overlays.
///
/// # Errors
/// Returns [`CodecError`] if zstd decompression, payload size bounds, bitcode decoding, or RLE
/// reconstruction fails.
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

    let material = box_array_u16(
        rle_decode_u16(&payload.material_rle, CHUNK_VOLUME)?,
        "material",
    )?;
    let ext = payload.ext.as_ref().map(decode_chunk_ext).transpose()?;

    let chunk = ChunkData::from_parts(payload.coord, material, ext);

    let mut latent_heat_j = FxHashMap::default();
    for (pos, joules) in payload.latent_heat_j {
        validate_local_pos(pos, "latent_heat_j")?;
        validate_finite(joules, "latent_heat_j")?;
        if latent_heat_j.insert(pos, joules).is_some() {
            return Err(CodecError::BitcodeDecode(format!(
                "duplicate latent_heat_j entry at {pos:?}"
            )));
        }
    }

    let mut entities = FxHashMap::default();
    for (pos, entity) in payload.block_entities {
        validate_local_pos(pos, "block_entities")?;
        validate_block_entity(&entity)?;
        if entities.insert(pos, entity).is_some() {
            return Err(CodecError::BitcodeDecode(format!(
                "duplicate block_entity entry at {pos:?}"
            )));
        }
    }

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
        latent_heat_j,
        block_entities: ChunkBlockEntitiesRecord { entities },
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

fn validate_block_entity(entity: &BlockEntityRecord) -> Result<(), CodecError> {
    match entity {
        BlockEntityRecord::Machine(m) => validate_finite(m.temperature_k, "machine.temperature_k"),
        BlockEntityRecord::Mechanical(m) => {
            validate_finite(m.current_value, "mechanical.current_value")?;
            validate_finite(m.target_value, "mechanical.target_value")?;
            match m.kind {
                crate::record::MechanicalKindRecord::Motor {
                    max_angular_velocity_rad_per_s,
                } => validate_finite(
                    max_angular_velocity_rad_per_s,
                    "mechanical.max_angular_velocity_rad_per_s",
                ),
                crate::record::MechanicalKindRecord::Hinge { max_angle_rad } => {
                    validate_finite(max_angle_rad, "mechanical.max_angle_rad")
                }
                _ => Ok(()),
            }
        }
        BlockEntityRecord::Composite(slots) => {
            for slot in slots {
                match &slot.facet {
                    crate::record::BlockEntityFacetRecord::Machine(m) => {
                        validate_finite(m.temperature_k, "composite.machine.temperature_k")?;
                    }
                    crate::record::BlockEntityFacetRecord::Mechanical(m) => {
                        validate_finite(m.current_value, "composite.mechanical.current_value")?;
                        validate_finite(m.target_value, "composite.mechanical.target_value")?;
                    }
                    _ => {}
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}
