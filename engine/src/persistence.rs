//! Off-thread RLE + `zstd`/`lz4` chunk encoding and async `StorageDatabase` persistence worker.

use std::sync::Arc;

use bitcode::{Decode, Encode};
use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_core::voxel::DEFAULT_TEMPERATURE_KELVIN;
use cosmos_storage::{
    ChunkRecord, DirtyChunk, StorageDatabase, WorldEvent, WorldEventKind, decode_chunk_bundle,
    encode_chunk_bundle, rle_decode_u8, rle_decode_u16, rle_encode_u8, rle_encode_u16,
    world_pos_key,
};
use cosmos_voxel::pool::alloc_zeroed_material_buffer;
use cosmos_voxel::{ChunkData, ChunkExtData, decode_block_entities, encode_block_entities};
use rustc_hash::FxHashMap;
use tokio::sync::mpsc;

use crate::error::EngineError;
use crate::protocol::{EngineWalEvent, PersistenceBatch};

/// Compact run-length encoded chunk payload stored inside `lz4_flex` for low-latency QUIC
/// chunk streaming (`specs/07`), reusing `cosmos_storage::codec`'s RLE primitives.
#[derive(Debug, Clone, PartialEq, Encode, Decode)]
struct Lz4ChunkPayload {
    material_rle: Vec<u8>,
    ext: Option<Lz4ChunkExtPayload>,
    latent_heat_j: Vec<(LocalPos, f32)>,
    block_entities: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
struct Lz4ChunkExtPayload {
    fluid_type: Vec<u8>,
    fluid_level: Vec<u8>,
    temperature: Vec<u8>,
    pressure: Vec<u8>,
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
    let payload = build_lz4_payload(chunk);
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
    decode_lz4_payload(coord, &decompressed)
}

fn build_lz4_payload(chunk: &ChunkData) -> Lz4ChunkPayload {
    let material_rle = rle_encode_u16(chunk.material.as_slice());
    let ext = chunk.ext.as_deref().map(|ext| Lz4ChunkExtPayload {
        fluid_type: rle_encode_u16(&ext.fluid_type),
        fluid_level: rle_encode_u8(&ext.fluid_level),
        temperature: rle_encode_u16(&ext.temperature),
        pressure: rle_encode_u16(&ext.pressure),
    });
    let latent_heat_j = chunk.latent_heat_entries();
    let block_entities = chunk
        .block_entities()
        .filter(|map| !map.is_empty())
        .map_or_else(Vec::new, encode_block_entities);
    Lz4ChunkPayload {
        material_rle,
        ext,
        latent_heat_j,
        block_entities,
    }
}

fn decode_lz4_payload(coord: ChunkCoord, bytes: &[u8]) -> Result<ChunkData, EngineError> {
    let payload = bitcode::decode::<Lz4ChunkPayload>(bytes)
        .map_err(|err| EngineError::Storage(format!("decode lz4 chunk payload: {err}")))?;
    let material_vec = rle_decode_u16(&payload.material_rle, CHUNK_VOLUME)
        .map_err(|err| EngineError::Storage(format!("decode material rle: {err}")))?;
    let mut material = alloc_zeroed_material_buffer();
    material.copy_from_slice(&material_vec);

    let ext = if let Some(ext_payload) = payload.ext {
        let fluid_type = rle_decode_u16(&ext_payload.fluid_type, CHUNK_VOLUME)
            .map_err(|err| EngineError::Storage(format!("decode fluid_type rle: {err}")))?;
        let fluid_level = rle_decode_u8(&ext_payload.fluid_level, CHUNK_VOLUME)
            .map_err(|err| EngineError::Storage(format!("decode fluid_level rle: {err}")))?;
        let temperature = rle_decode_u16(&ext_payload.temperature, CHUNK_VOLUME)
            .map_err(|err| EngineError::Storage(format!("decode temperature rle: {err}")))?;
        let pressure = rle_decode_u16(&ext_payload.pressure, CHUNK_VOLUME)
            .map_err(|err| EngineError::Storage(format!("decode pressure rle: {err}")))?;
        let mut boxed = ChunkExtData::new_default_boxed();
        boxed.fluid_type.copy_from_slice(&fluid_type);
        boxed.fluid_level.copy_from_slice(&fluid_level);
        boxed.temperature.copy_from_slice(&temperature);
        boxed.pressure.copy_from_slice(&pressure);
        if boxed.is_all_default() {
            None
        } else {
            Some(boxed)
        }
    } else {
        None
    };

    let latent_heat_j = if payload.latent_heat_j.is_empty() {
        None
    } else {
        let mut map = FxHashMap::default();
        for (local, joules) in payload.latent_heat_j {
            if !joules.is_finite() {
                return Err(EngineError::Storage(
                    "decoded non-finite latent heat entry".to_owned(),
                ));
            }
            if joules != 0.0 {
                map.insert(local, joules);
            }
        }
        Some(map)
    };

    let block_entities = if payload.block_entities.is_empty() {
        None
    } else {
        let decoded = decode_block_entities(&payload.block_entities)
            .map_err(|err| EngineError::Storage(format!("decode chunk block entities: {err}")))?;
        Some(Box::new(decoded))
    };

    Ok(ChunkData::from_parts_full(
        coord,
        material,
        ext,
        latent_heat_j,
        block_entities,
    ))
}

const fn wal_event_to_storage_event(event: &EngineWalEvent) -> WorldEvent {
    match *event {
        EngineWalEvent::VoxelMutated {
            tick,
            pos,
            material,
        } => {
            let kind = if material == 0 {
                WorldEventKind::ClearVoxel { pos }
            } else {
                WorldEventKind::SetVoxel {
                    pos,
                    material,
                    fluid_type: 0,
                    fluid_level: 0,
                    temperature_k: DEFAULT_TEMPERATURE_KELVIN,
                    pressure_pa: 0.0,
                }
            };
            WorldEvent { tick, kind }
        }
        EngineWalEvent::PlayerJoined { tick, .. }
        | EngineWalEvent::PlayerLeft { tick, .. }
        | EngineWalEvent::ScriptChanged { tick, .. } => WorldEvent {
            tick,
            kind: WorldEventKind::TickAdvance { world_tick: tick },
        },
    }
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
        let batch_chunks = batch.dirty_chunks.len();
        let batch_events = batch.wal_events.len();
        let batch_scripts = batch.scripts.len();
        let batch_creatures = batch.creatures.len();

        tokio::task::spawn_blocking(move || -> Result<(), EngineError> {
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

            if !batch.wal_events.is_empty() {
                let world_events: Vec<WorldEvent> = batch
                    .wal_events
                    .iter()
                    .map(wal_event_to_storage_event)
                    .collect();
                db_handle
                    .append_events(&world_events)
                    .map_err(|err| EngineError::Storage(format!("append wal events: {err}")))?;
            }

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
        stats.wal_events_persisted += batch_events;
        stats.scripts_persisted += batch_scripts;
        stats.creatures_persisted += batch_creatures;
    }

    Ok(stats)
}
