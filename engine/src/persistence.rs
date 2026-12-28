//! Off-thread RLE + `zstd`/`lz4` chunk encoding and async `StorageDatabase` persistence worker.

use std::sync::Arc;

use bitcode::{Decode, Encode};
use cosmos_core::coord::{ChunkCoord, LocalPos};
use cosmos_storage::{
    ChunkRecord, DirtyChunk, StorageDatabase, decode_chunk_bundle, encode_chunk_bundle,
    world_pos_key,
};
use cosmos_voxel::packed::{DenseRuns, PackedChunk};
use cosmos_voxel::{ChunkBlockEntitiesRecord, ChunkData, ChunkPool, encode_block_entities};
use tokio::sync::mpsc;

use crate::error::EngineError;
use crate::protocol::PersistenceBatch;

/// LZ4 snapshots carry the same dense slabs as saves, with a separate
/// bitcode stream for sparse block entities.
#[derive(Encode, Decode)]
struct Lz4ChunkPayload {
    dense: DenseRuns,
    latent_heat_j: Vec<(LocalPos, f32)>,
    block_entities: Vec<u8>,
}

/// Encodes a [`ChunkData`] using `cosmos-storage`'s canonical RLE + `zstd` chunk bundle
/// codec for compact `redb` persistence (`specs/07`).
///
/// # Errors
///
/// Returns [`EngineError::Storage`] if `zstd` compression fails.
pub fn encode_chunk_rle_zstd(chunk: &ChunkData) -> Result<ChunkRecord, EngineError> {
    encode_chunk_bundle(chunk, None)
        .map_err(|err| EngineError::Storage(format!("encode chunk bundle: {err}")))
}

/// Decodes a [`ChunkRecord`] previously produced by [`encode_chunk_rle_zstd`] (or
/// [`cosmos_storage::encode_chunk_bundle`]).
///
/// # Errors
///
/// Returns [`EngineError::Storage`] if decompression, decoding, or run lengths are invalid.
pub fn decode_chunk_rle_zstd(record: &ChunkRecord) -> Result<ChunkData, EngineError> {
    decode_chunk_bundle(record)
        .map(|bundle| bundle.chunk)
        .map_err(|err| EngineError::Storage(format!("decode chunk bundle: {err}")))
}

/// Encodes a [`ChunkData`] using a run-length encoding pre-pass followed by `lz4_flex`
/// compression for low-latency QUIC chunk streaming (`specs/07`).
#[must_use]
pub fn encode_chunk_rle_lz4(chunk: &ChunkData) -> Vec<u8> {
    let payload = Lz4ChunkPayload {
        dense: DenseRuns::from(chunk),
        latent_heat_j: chunk.latent_heat_entries(),
        block_entities: chunk
            .block_entities()
            .filter(|m| !m.is_empty())
            .map_or_default(encode_block_entities),
    };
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
    let payload = bitcode::decode::<Lz4ChunkPayload>(&decompressed)
        .map_err(|err| EngineError::Storage(format!("decode lz4 chunk payload: {err}")))?;
    let block_entities = if payload.block_entities.is_empty() {
        Vec::new()
    } else {
        bitcode::decode::<ChunkBlockEntitiesRecord>(&payload.block_entities)
            .map_err(|err| EngineError::Storage(format!("decode chunk block entities: {err}")))?
            .entries
    };
    PackedChunk {
        dense: payload.dense,
        latent_heat_j: payload.latent_heat_j,
        block_entities,
    }
    .unpack(coord, &mut ChunkPool::default())
    .map_err(|err| EngineError::Storage(format!("unpack lz4 chunk: {err}")))
}

/// Statistics produced by [`run_persistence_worker`] upon channel completion.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PersistenceWorkerStats {
    /// Total number of `PersistenceBatch` payloads committed.
    pub batches_committed: usize,
    /// Total number of chunks persisted.
    pub chunks_persisted: usize,
    /// Events covered by the committed checkpoints.
    pub wal_events_checkpointed: usize,
    /// Total number of script records persisted.
    pub scripts_persisted: usize,
    /// Total number of creature records persisted to `CREATURE_TABLE`.
    pub creatures_persisted: usize,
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

    while let Some(batch) = rx.recv().await {
        let db_handle = Arc::clone(&db);
        let batch_chunks = batch.dirty_chunks.len() + batch.unloaded.len();
        let batch_events = batch.wal_events.len();
        let batch_scripts = batch.scripts.len();
        let batch_creatures = batch.creatures.len();

        tokio::task::spawn_blocking(move || -> Result<(), EngineError> {
            let mut dirty_records = Vec::with_capacity(batch_chunks);
            for (_coord, chunk) in &batch.dirty_chunks {
                let record = encode_chunk_rle_zstd(chunk)?;
                dirty_records.push(DirtyChunk { record });
            }
            for (coord, packed) in &batch.unloaded {
                let record = cosmos_storage::encode_packed_chunk(*coord, Arc::clone(packed), None)
                    .map_err(|err| EngineError::Storage(format!("encode unloaded chunk: {err}")))?;
                dirty_records.push(DirtyChunk { record });
            }
            db_handle
                .write_terrain(
                    batch.tick,
                    &dirty_records,
                    &batch.placed,
                    &batch.falling,
                    batch_events,
                )
                .map_err(|err| EngineError::Storage(format!("commit terrain checkpoint: {err}")))?;

            for script in &batch.scripts {
                db_handle
                    .write_script(world_pos_key(script.pos), script)
                    .map_err(|err| EngineError::Storage(format!("write script record: {err}")))?;
            }

            if !batch.creatures.is_empty() {
                db_handle
                    .replace_creatures(&batch.creatures)
                    .map_err(|err| EngineError::Storage(format!("write creature table: {err}")))?;
            }

            Ok(())
        })
        .await
        .map_err(|err| EngineError::Storage(format!("persistence task join error: {err}")))??;

        stats.batches_committed += 1;
        stats.chunks_persisted += batch_chunks;
        stats.wal_events_checkpointed += batch_events;
        stats.scripts_persisted += batch_scripts;
        stats.creatures_persisted += batch_creatures;
    }

    Ok(stats)
}
