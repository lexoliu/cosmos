//! Off-thread RLE + `zstd`/`lz4` chunk encoding and async `StorageDatabase` persistence worker.

use std::sync::Arc;

use bitcode::{Decode, Encode};
use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_storage::{ChunkRecord, DirtyChunk, StorageDatabase, world_pos_key};
use cosmos_voxel::ChunkData;
use tokio::sync::mpsc;

use crate::error::EngineError;
use crate::protocol::PersistenceBatch;

/// Compact run-length encoded chunk payload stored inside `zstd` (persistence) or `lz4` (network).
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
struct RleChunkPayload {
    material_runs: Vec<(u32, MaterialId)>,
    ext: Option<RleChunkExtPayload>,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
struct RleChunkExtPayload {
    fluid_type: Vec<(u32, u8)>,
    fluid_level: Vec<(u32, u8)>,
    temperature: Vec<(u32, u16)>,
    pressure: Vec<(u32, u16)>,
}

/// Encodes a [`ChunkData`] using a run-length encoding pre-pass followed by `zstd` compression
/// for compact `redb` persistence (`specs/07`).
///
/// # Errors
///
/// Returns [`EngineError::Storage`] if `zstd` compression fails.
pub fn encode_chunk_rle_zstd(chunk: &ChunkData) -> Result<ChunkRecord, EngineError> {
    let payload = build_rle_payload(chunk);
    let encoded = bitcode::encode(&payload);
    let compressed_chunk = zstd::bulk::compress(&encoded, 3)
        .map_err(|err| EngineError::Storage(format!("zstd compress chunk: {err}")))?;
    Ok(ChunkRecord {
        coord: chunk.coord(),
        compressed_chunk,
    })
}

/// Decodes a [`ChunkRecord`] previously produced by [`encode_chunk_rle_zstd`].
///
/// # Errors
///
/// Returns [`EngineError::Storage`] if decompression, decoding, or run lengths are invalid.
pub fn decode_chunk_rle_zstd(record: &ChunkRecord) -> Result<ChunkData, EngineError> {
    let decompressed = zstd::stream::decode_all(record.compressed_chunk.as_slice())
        .map_err(|err| EngineError::Storage(format!("zstd decompress chunk: {err}")))?;
    decode_rle_payload(record.coord, &decompressed)
}

/// Encodes a [`ChunkData`] using a run-length encoding pre-pass followed by `lz4_flex`
/// compression for low-latency QUIC chunk streaming (`specs/07`).
#[must_use]
pub fn encode_chunk_rle_lz4(chunk: &ChunkData) -> Vec<u8> {
    let payload = build_rle_payload(chunk);
    let encoded = bitcode::encode(&payload);
    lz4_flex::compress_prepend_size(&encoded)
}

/// Decodes a [`ChunkData`] previously produced by [`encode_chunk_rle_lz4`].
///
/// # Errors
///
/// Returns [`EngineError::Storage`] if `lz4_flex` decompression or RLE decoding fails.
pub fn decode_chunk_rle_lz4(coord: ChunkCoord, bytes: &[u8]) -> Result<ChunkData, EngineError> {
    let decompressed = lz4_flex::decompress_size_prepended(bytes)
        .map_err(|err| EngineError::Storage(format!("lz4 decompress chunk: {err}")))?;
    decode_rle_payload(coord, &decompressed)
}

fn build_rle_payload(chunk: &ChunkData) -> RleChunkPayload {
    let material_runs = rle_encode(chunk.material.as_slice());
    let ext = chunk.ext.as_deref().map(|ext| RleChunkExtPayload {
        fluid_type: rle_encode(&ext.fluid_type),
        fluid_level: rle_encode(&ext.fluid_level),
        temperature: rle_encode(&ext.temperature),
        pressure: rle_encode(&ext.pressure),
    });
    RleChunkPayload { material_runs, ext }
}

fn decode_rle_payload(coord: ChunkCoord, bytes: &[u8]) -> Result<ChunkData, EngineError> {
    let payload = bitcode::decode::<RleChunkPayload>(bytes)
        .map_err(|err| EngineError::Storage(format!("decode rle chunk payload: {err}")))?;
    let material_vec = rle_decode(&payload.material_runs, CHUNK_VOLUME)?;
    let material: Box<[MaterialId; CHUNK_VOLUME]> = material_vec
        .into_boxed_slice()
        .try_into()
        .map_err(|_| EngineError::Storage("decoded material length mismatch".to_owned()))?;

    let mut chunk = ChunkData::from_parts(coord, material, None);

    if let Some(ext_payload) = payload.ext {
        let fluid_type = rle_decode(&ext_payload.fluid_type, CHUNK_VOLUME)?;
        let fluid_level = rle_decode(&ext_payload.fluid_level, CHUNK_VOLUME)?;
        let temperature = rle_decode(&ext_payload.temperature, CHUNK_VOLUME)?;
        let pressure = rle_decode(&ext_payload.pressure, CHUNK_VOLUME)?;
        for index in 0..CHUNK_VOLUME {
            if fluid_type[index] != 0
                || fluid_level[index] != 0
                || temperature[index] != 293
                || pressure[index] != 0
            {
                let local = LocalPos::from_index(index);
                let _ = chunk.set(
                    local,
                    Voxel {
                        material: chunk.material[index],
                        fluid_type: fluid_type[index],
                        fluid_level: fluid_level[index],
                        temperature: temperature[index],
                        pressure: pressure[index],
                    },
                );
            }
        }
    }

    Ok(chunk)
}

fn rle_encode<T: Copy + Eq>(slice: &[T]) -> Vec<(u32, T)> {
    let mut runs = Vec::new();
    let mut iter = slice.iter().copied();
    let Some(mut current) = iter.next() else {
        return runs;
    };
    let mut count = 1_u32;
    for value in iter {
        if value == current && count < u32::MAX {
            count += 1;
        } else {
            runs.push((count, current));
            current = value;
            count = 1;
        }
    }
    runs.push((count, current));
    runs
}

fn rle_decode<T: Copy>(runs: &[(u32, T)], expected_len: usize) -> Result<Vec<T>, EngineError> {
    let mut out = Vec::with_capacity(expected_len);
    for &(count, value) in runs {
        let count_usize = usize::try_from(count)
            .map_err(|_| EngineError::Storage("rle run count overflow".to_owned()))?;
        if out.len().saturating_add(count_usize) > expected_len {
            return Err(EngineError::Storage(format!(
                "rle chunk exceeds expected length {expected_len}"
            )));
        }
        out.extend(std::iter::repeat_n(value, count_usize));
    }
    if out.len() != expected_len {
        return Err(EngineError::Storage(format!(
            "rle chunk decoded {} elements, expected {expected_len}",
            out.len()
        )));
    }
    Ok(out)
}

/// Statistics produced by [`run_persistence_worker`] upon channel completion.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PersistenceWorkerStats {
    /// Total number of `PersistenceBatch` payloads committed.
    pub batches_committed: usize,
    /// Total number of chunks persisted.
    pub chunks_persisted: usize,
    /// Total number of WAL events persisted.
    pub wal_events_persisted: usize,
    /// Total number of script records persisted.
    pub scripts_persisted: usize,
}

/// Executes an asynchronous persistence worker loop that commits [`PersistenceBatch`] payloads
/// to `redb` via `tokio::task::spawn_blocking` so disk IO never touches the game thread.
///
/// # Errors
///
/// Returns [`EngineError::Storage`] if any compression or `redb` commit fails.
pub async fn run_persistence_worker(
    mut rx: mpsc::Receiver<PersistenceBatch>,
    db: StorageDatabase,
) -> Result<PersistenceWorkerStats, EngineError> {
    let db = Arc::new(db);
    let mut stats = PersistenceWorkerStats::default();
    let mut next_event_id = 0_u64;

    while let Some(batch) = rx.recv().await {
        let db_handle = Arc::clone(&db);
        let start_event_id = next_event_id;
        let batch_chunks = batch.dirty_chunks.len();
        let batch_events = batch.wal_events.len();
        let batch_scripts = batch.scripts.len();

        let written_events = tokio::task::spawn_blocking(move || -> Result<u64, EngineError> {
            let mut dirty_records = Vec::with_capacity(batch.dirty_chunks.len());
            for (_coord, chunk) in &batch.dirty_chunks {
                let record = encode_chunk_rle_zstd(chunk)?;
                dirty_records.push(DirtyChunk { record });
            }
            if !dirty_records.is_empty() {
                db_handle
                    .write_chunk_batch(&dirty_records)
                    .map_err(|err| EngineError::Storage(format!("write chunk batch: {err}")))?;
            }

            let mut event_id = start_event_id;
            for event in &batch.wal_events {
                let bytes = bitcode::encode(event);
                db_handle
                    .append_event(event_id, &bytes)
                    .map_err(|err| EngineError::Storage(format!("append wal event: {err}")))?;
                event_id += 1;
            }

            for script in &batch.scripts {
                db_handle
                    .write_script(world_pos_key(script.pos), script)
                    .map_err(|err| EngineError::Storage(format!("write script record: {err}")))?;
            }

            Ok(event_id)
        })
        .await
        .map_err(|err| EngineError::Storage(format!("persistence task join error: {err}")))??;

        next_event_id = written_events;
        stats.batches_committed += 1;
        stats.chunks_persisted += batch_chunks;
        stats.wal_events_persisted += batch_events;
        stats.scripts_persisted += batch_scripts;
    }

    Ok(stats)
}
