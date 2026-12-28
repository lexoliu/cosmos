//! Lossless run-length encoding shared by cold terrain, snapshots, and save records.
use bitcode::{Decode, Encode};
use cosmos_core::coord::{CHUNK_SIZE, ChunkCoord, LocalPos};
use rustc_hash::FxHashMap;

use crate::{BlockEntity, ChunkBlockEntitiesRecord, ChunkData, ChunkPool};

/// Failure to reconstruct a chunk from its runs and sparse overlays.
#[derive(Debug, thiserror::Error)]
pub enum UnpackError {
    /// A stream was truncated, malformed or exceeded its output bounds.
    #[error("invalid RLE stream: {0}")]
    InvalidRle(String),
    /// A sparse entry is not a valid component of this chunk.
    #[error("invalid chunk overlay: {0}")]
    InvalidOverlay(String),
}

#[derive(Debug, Clone, PartialEq, Encode, Decode)]
struct ExtRuns {
    fluid_type: Vec<u8>,
    fluid_level: Vec<u8>,
    temperature: Vec<u8>,
    pressure: Vec<u8>,
}

/// Dense chunk arrays in the run order used by both persistence codecs.
#[derive(Debug, Clone, PartialEq, Encode, Decode)]
pub struct DenseRuns {
    material_rle: Vec<u8>,
    ext: Option<ExtRuns>,
}

impl From<&ChunkData> for DenseRuns {
    fn from(chunk: &ChunkData) -> Self {
        Self {
            material_rle: rle_encode_u16(chunk.material.as_slice()),
            ext: chunk.ext.as_deref().map(|ext| ExtRuns {
                fluid_type: rle_encode_u16(&ext.fluid_type),
                fluid_level: rle_encode_u8(&ext.fluid_level),
                temperature: rle_encode_u16(&ext.temperature),
                pressure: rle_encode_u16(&ext.pressure),
            }),
        }
    }
}

/// Dormant chunk with full physical state and deterministic sparse entries.
#[derive(Debug, Clone, PartialEq, Encode, Decode)]
pub struct PackedChunk {
    /// Material and physical array runs.
    pub dense: DenseRuns,
    /// Nonzero residual heat in joules.
    pub latent_heat_j: Vec<(LocalPos, f32)>,
    /// Entities attached to voxels in this chunk.
    pub block_entities: Vec<(LocalPos, BlockEntity)>,
}

impl From<&ChunkData> for PackedChunk {
    fn from(chunk: &ChunkData) -> Self {
        Self {
            dense: chunk.into(),
            latent_heat_j: chunk.latent_heat_entries(),
            block_entities: chunk.block_entity_entries(),
        }
    }
}

impl PackedChunk {
    /// Expand runs directly into recycled slabs, including the sparse overlays.
    ///
    /// # Errors
    /// Rejects invalid runs, duplicate or out-of-bounds entries and non-finite values.
    pub fn unpack(
        &self,
        coord: ChunkCoord,
        pool: &mut ChunkPool,
    ) -> Result<ChunkData, UnpackError> {
        let mut latent_heat_j = FxHashMap::default();
        for &(pos, joules) in &self.latent_heat_j {
            if [pos.x, pos.y, pos.z]
                .into_iter()
                .any(|c| usize::from(c) >= CHUNK_SIZE)
                || !joules.is_finite()
                || latent_heat_j.insert(pos, joules).is_some()
            {
                return Err(UnpackError::InvalidOverlay(format!(
                    "invalid latent heat at {pos:?}: {joules}"
                )));
            }
        }
        let entities = ChunkBlockEntitiesRecord {
            entries: self.block_entities.clone(),
        }
        .into_map()
        .map_err(|e| UnpackError::InvalidOverlay(e.to_string()))?;
        let mut material = pool.acquire_material();
        rle_decode_u16(&self.dense.material_rle, material.as_mut_slice())?;
        let ext = if let Some(runs) = &self.dense.ext {
            let mut ext = pool.acquire_ext();
            rle_decode_u16(&runs.fluid_type, &mut ext.fluid_type)?;
            rle_decode_u8(&runs.fluid_level, &mut ext.fluid_level)?;
            rle_decode_u16(&runs.temperature, &mut ext.temperature)?;
            rle_decode_u16(&runs.pressure, &mut ext.pressure)?;
            Some(ext)
        } else {
            None
        };
        Ok(ChunkData::from_parts_full(
            coord,
            material,
            ext,
            (!latent_heat_j.is_empty()).then_some(latent_heat_j),
            (!entities.is_empty()).then(|| Box::new(entities)),
        ))
    }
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
    encode_runs(input, u16::to_le_bytes)
}

/// Run-length encodes a slice of single-byte values.
#[must_use]
pub fn rle_encode_u8(input: &[u8]) -> Vec<u8> {
    encode_runs(input, u8::to_le_bytes)
}

fn encode_runs<T: Copy + Eq, const WIDTH: usize>(
    input: &[T],
    encode: fn(T) -> [u8; WIDTH],
) -> Vec<u8> {
    // Uniform slabs need only a run header and one value. Avoid retaining
    // five oversized allocations per archived chunk.
    let mut out = Vec::new();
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
            out.extend_from_slice(&encode(value));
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
                out.extend_from_slice(&encode(lit));
            }
            i += lit_len;
        }
    }
    out
}

fn decode_runs<T: Copy, const WIDTH: usize>(
    mut bytes: &[u8],
    out: &mut [T],
    decode: fn([u8; WIDTH]) -> T,
) -> Result<(), UnpackError> {
    let mut remaining = out;
    while let Some((&tag, tail)) = bytes.split_first() {
        bytes = tail;
        let count = match tag {
            0 => return Err(UnpackError::InvalidRle("zero tag".into())),
            1..=0x7f => usize::from(tag),
            0x80..=0xfe => usize::from(tag - 0x80) + 2,
            0xff => {
                let (len, tail) = bytes
                    .split_first_chunk::<2>()
                    .ok_or_else(|| UnpackError::InvalidRle("truncated run length".into()))?;
                bytes = tail;
                usize::from(u16::from_le_bytes(*len))
            }
        };
        if count == 0 || count > remaining.len() {
            return Err(UnpackError::InvalidRle("run outside output bounds".into()));
        }
        let (run, rest) = remaining.split_at_mut(count);
        remaining = rest;
        if tag < 0x80 {
            let (literal, tail) = bytes
                .split_at_checked(count * WIDTH)
                .ok_or_else(|| UnpackError::InvalidRle("truncated literal run".into()))?;
            for (slot, value) in run.iter_mut().zip(literal.as_chunks::<WIDTH>().0) {
                *slot = decode(*value);
            }
            bytes = tail;
        } else {
            let (value, tail) = bytes
                .split_first_chunk::<WIDTH>()
                .ok_or_else(|| UnpackError::InvalidRle("truncated repeated value".into()))?;
            run.fill(decode(*value));
            bytes = tail;
        }
    }
    if !remaining.is_empty() {
        return Err(UnpackError::InvalidRle(format!(
            "{} elements missing",
            remaining.len()
        )));
    }
    Ok(())
}

/// Decode exactly `out.len()` u16 elements into the supplied buffer.
///
/// # Errors
/// Rejects malformed streams and lengths.
pub fn rle_decode_u16(bytes: &[u8], out: &mut [u16]) -> Result<(), UnpackError> {
    decode_runs(bytes, out, u16::from_le_bytes)
}

/// Decode exactly `out.len()` u8 elements into the supplied buffer.
///
/// # Errors
/// Rejects malformed streams and lengths.
pub fn rle_decode_u8(bytes: &[u8], out: &mut [u8]) -> Result<(), UnpackError> {
    decode_runs(bytes, out, u8::from_le_bytes)
}
