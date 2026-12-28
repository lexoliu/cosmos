use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::terrain::{FallingBody, FallingTerrain};
use cosmos_core::voxel::Voxel;
use cosmos_voxel::VoxelWorld;
use redb::{Database, ReadableDatabase, ReadableTable, ReadableTableMetadata, WriteTransaction};
use rustc_hash::{FxHashMap, FxHashSet};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

use crate::codec::{DecodedChunkBundle, decode_chunk_bundle};
use crate::error::{SchemaError, StorageError};
use crate::facade::{DirtyChunk, StorageCommand, StorageFacade};
use crate::migrations::{
    CHAT_TABLE, CHUNK_TABLE, CREATURE_TABLE, EVENT_TABLE, FALLING_TABLE, MACHINE_TABLE,
    META_CHECKPOINT_EVENT_SEQ, META_LAST_FALLING_ID, META_NEXT_CHAT_SEQ, META_NEXT_EVENT_SEQ,
    META_TABLE, META_WORLD_TICK, PLACED_VOXEL_TABLE, PLAYER_TABLE, SCRIPT_TABLE,
    initialize_fresh_schema, read_meta_u64, read_schema_version, validate_or_migrate,
};
use crate::record::{
    CHUNK_KEY_LEN, ChatRecord, ChunkAgriRecord, ChunkRecord, CreatureRecord, MachineRecord,
    PlayerPubkey, PlayerRecord, ScriptRecord, WORLD_POS_KEY_LEN, WorldEvent, WorldEventKind,
    chunk_coord_from_key, chunk_coord_key, voxel_from_si, world_blake3_hash, world_pos_from_key,
    world_pos_key,
};

/// Default bounded capacity of `CHAT_TABLE` before oldest messages are ring-pruned.
pub const DEFAULT_CHAT_HISTORY_LIMIT: usize = 100_000;

/// Batching and retention policy for [`StorageWorker`] and [`StorageDatabase`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StorageBatchPolicy {
    /// Maximum dirty chunks buffered before forcing a `CHUNK_TABLE` flush.
    pub max_dirty_chunks: usize,
    /// Maximum interval in seconds before buffered dirty chunks are flushed.
    pub flush_interval_seconds: u64,
    /// Maximum number of messages retained in `CHAT_TABLE`.
    pub max_chat_history: usize,
}

impl Default for StorageBatchPolicy {
    fn default() -> Self {
        Self {
            max_dirty_chunks: 100,
            flush_interval_seconds: 5,
            max_chat_history: DEFAULT_CHAT_HISTORY_LIMIT,
        }
    }
}

/// World state reconstructed from the latest chunk checkpoint plus replayed `EVENT_TABLE` WAL.
#[derive(Debug, Default)]
pub struct RecoveredWorld {
    /// Recovered authoritative simulation tick.
    pub world_tick: u64,
    /// Recovered voxel chunks (including `latent_heat_j` and `ChunkBlockEntities`).
    pub world: VoxelWorld,
    /// Airborne shapes at the same checkpoint as the recovered chunks.
    pub falling: FallingTerrain,
    /// Recovered sparse per-chunk agriculture overlays.
    pub agri: FxHashMap<ChunkCoord, ChunkAgriRecord>,
    /// Number of WAL events replayed on top of the chunk checkpoint.
    pub replayed_events: usize,
}

impl RecoveredWorld {
    /// Applies a single deterministic [`WorldEvent`] onto this world state.
    pub fn apply_event(&mut self, event: &WorldEvent) {
        self.world_tick = self.world_tick.max(event.tick);
        match &event.kind {
            WorldEventKind::SetVoxel {
                pos,
                material,
                fluid_type,
                fluid_level,
                temperature_k,
                pressure_pa,
            } => {
                let voxel = voxel_from_si(
                    *material,
                    *fluid_type,
                    *fluid_level,
                    *temperature_k,
                    *pressure_pa,
                );
                let _ = self.world.set_voxel(*pos, voxel);
            }
            WorldEventKind::ClearVoxel { pos } => {
                let _ = self.world.set_voxel(*pos, Voxel::VACUUM);
            }
            WorldEventKind::SetLatentHeat { pos, joules } => {
                let (coord, local) = pos.to_chunk_and_local();
                let chunk = self.world.get_or_create_chunk(coord);
                chunk.set_latent_heat_j(local, *joules);
            }
            WorldEventKind::SetBlockEntity { pos, entity } => {
                let (coord, local) = pos.to_chunk_and_local();
                let chunk = self.world.get_or_create_chunk(coord);
                let _ = chunk.insert_block_entity(local, entity.clone());
            }
            WorldEventKind::RemoveBlockEntity { pos } => {
                let (coord, local) = pos.to_chunk_and_local();
                if let Some(chunk) = self.world.get_chunk_mut(coord) {
                    let _ = chunk.remove_block_entity(local);
                }
            }
            WorldEventKind::SetAgriState { pos, crop, soil } => {
                let (coord, local) = pos.to_chunk_and_local();
                let entry = self.agri.entry(coord).or_default();
                match crop {
                    Some(c) => {
                        entry.crops.insert(local, c.clone());
                    }
                    None => {
                        entry.crops.remove(&local);
                    }
                }
                match soil {
                    Some(s) => {
                        entry.soils.insert(local, s.clone());
                    }
                    None => {
                        entry.soils.remove(&local);
                    }
                }
                if entry.crops.is_empty() && entry.soils.is_empty() {
                    self.agri.remove(&coord);
                }
            }
            WorldEventKind::TickAdvance { world_tick } => {
                self.world_tick = self.world_tick.max(*world_tick);
            }
            WorldEventKind::TradeExecuted { .. } => {}
        }
    }

    /// Computes the deterministic `blake3` digest of the recovered world state.
    #[must_use]
    pub fn world_hash(&self) -> blake3::Hash {
        let grid = world_blake3_hash(self.world_tick, &self.world, &self.agri);
        let mut hash = blake3::Hasher::new();
        hash.update(grid.as_bytes());
        hash.update(&bitcode::encode(&self.falling));
        hash.finalize()
    }
}

fn write_chunks(write: &WriteTransaction, chunks: &[DirtyChunk]) -> Result<(), StorageError> {
    let mut table = write.open_table(CHUNK_TABLE)?;
    for chunk in chunks {
        let key = chunk_coord_key(chunk.record.coord);
        table.insert(key, chunk.record.compressed_chunk.as_slice())?;
    }
    Ok(())
}

fn write_placed(write: &WriteTransaction, positions: &[WorldPos]) -> Result<(), StorageError> {
    let mut table = write.open_table(PLACED_VOXEL_TABLE)?;
    let mut new = positions
        .iter()
        .copied()
        .map(world_pos_key)
        .collect::<FxHashSet<_>>();
    table.retain(|key, _| new.remove(&key))?;
    for key in new {
        table.insert(key, [1u8].as_slice())?;
    }
    Ok(())
}

/// Handle to the `redb` database with schema validation, migrations, and WAL operations.
#[derive(Debug, Clone)]
pub struct StorageDatabase {
    path: PathBuf,
    db: Arc<Database>,
    max_chat_history: usize,
}

impl StorageDatabase {
    /// Opens or creates a `world.redb` database at `path`, validating `META_TABLE` schema version
    /// and running sequential migrations if older than [`crate::migrations::CURRENT_SCHEMA_VERSION`].
    ///
    /// # Errors
    /// Returns [`StorageError`] if opening `redb`, schema validation, or migration fails.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StorageError> {
        Self::open_with_policy(path, StorageBatchPolicy::default())
    }

    /// Opens or creates a `world.redb` database using an explicit [`StorageBatchPolicy`].
    ///
    /// # Errors
    /// Returns [`StorageError`] if opening `redb`, schema validation, or migration fails.
    pub fn open_with_policy(
        path: impl AsRef<Path>,
        policy: StorageBatchPolicy,
    ) -> Result<Self, StorageError> {
        let path = path.as_ref().to_path_buf();
        let is_brand_new = !path.exists() || path.metadata().is_ok_and(|m| m.len() == 0);
        let db = Database::create(&path)?;
        if is_brand_new {
            initialize_fresh_schema(&db)?;
        } else {
            validate_or_migrate(&db)?;
        }
        Ok(Self {
            path,
            db: Arc::new(db),
            max_chat_history: policy.max_chat_history,
        })
    }

    /// Returns a copy of this handle with a custom bounded chat history capacity.
    #[must_use]
    pub const fn with_max_chat_history(mut self, max_chat_history: usize) -> Self {
        self.max_chat_history = max_chat_history;
        self
    }

    /// Filesystem path of the underlying `redb` database.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Reads the database schema version from `META_TABLE`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if `META_TABLE` cannot be read or `"schema_version"` is missing.
    pub fn schema_version(&self) -> Result<u32, StorageError> {
        read_schema_version(&self.db)?.ok_or(StorageError::Schema(SchemaError::SchemaMissing))
    }

    /// Reads the latest persisted `world_tick` from `META_TABLE`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if `META_TABLE` cannot be read or is corrupt.
    pub fn world_tick(&self) -> Result<u64, StorageError> {
        let read = self.db.begin_read()?;
        let meta = read.open_table(META_TABLE)?;
        read_meta_u64(&meta, META_WORLD_TICK)
    }

    /// Reads the next monotonic `CHAT_TABLE` sequence ID from `META_TABLE`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if `META_TABLE` cannot be read or is corrupt.
    pub fn next_chat_seq(&self) -> Result<u64, StorageError> {
        let read = self.db.begin_read()?;
        let meta = read.open_table(META_TABLE)?;
        read_meta_u64(&meta, META_NEXT_CHAT_SEQ)
    }

    /// Reads the next monotonic `EVENT_TABLE` sequence ID from `META_TABLE`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if `META_TABLE` cannot be read or is corrupt.
    pub fn next_event_seq(&self) -> Result<u64, StorageError> {
        let read = self.db.begin_read()?;
        let meta = read.open_table(META_TABLE)?;
        read_meta_u64(&meta, META_NEXT_EVENT_SEQ)
    }

    /// Reads the checkpoint WAL watermark `checkpoint_event_seq` from `META_TABLE`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if `META_TABLE` cannot be read or is corrupt.
    pub fn checkpoint_event_seq(&self) -> Result<u64, StorageError> {
        let read = self.db.begin_read()?;
        let meta = read.open_table(META_TABLE)?;
        read_meta_u64(&meta, META_CHECKPOINT_EVENT_SEQ)
    }

    /// Writes a batch of compressed dirty chunks into `CHUNK_TABLE`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if the write transaction fails.
    pub fn write_chunk_batch(&self, chunks: &[DirtyChunk]) -> Result<(), StorageError> {
        if chunks.is_empty() {
            return Ok(());
        }
        let write = self.db.begin_write()?;
        write_chunks(&write, chunks)?;
        write.commit()?;
        Ok(())
    }

    /// Commit voxel edits, ownership and detached solids together. Motion
    /// changes even on ticks on which no voxel crosses a cell boundary.
    /// `covered_events` counts new events represented by this checkpoint.
    /// Advance their sequence in this transaction without first serializing
    /// and inserting records that would be pruned before commit.
    ///
    /// # Errors
    /// Returns an error if any part of the transaction fails.
    pub fn write_terrain(
        &self,
        world_tick: u64,
        chunks: &[DirtyChunk],
        placed: &[WorldPos],
        falling: &FallingTerrain,
        covered_events: usize,
    ) -> Result<(), StorageError> {
        let write = self.db.begin_write()?;
        write_chunks(&write, chunks)?;
        write_placed(&write, placed)?;
        write.open_table(META_TABLE)?.insert(
            META_LAST_FALLING_ID,
            falling.last_id.to_le_bytes().as_slice(),
        )?;
        {
            let mut table = write.open_table(FALLING_TABLE)?;
            table.retain(|id, _| {
                falling
                    .bodies
                    .binary_search_by_key(&id, |b| b.pose.id)
                    .is_ok()
            })?;
            for body in &falling.bodies {
                table.insert(body.pose.id, bitcode::encode(body).as_slice())?;
            }
        }
        mark_checkpoint(&write, world_tick, covered_events)?;
        write.commit()?;
        Ok(())
    }

    /// Load detached solids. Only the absence of a record means an old save.
    ///
    /// # Errors
    /// Returns an error on invalid motion or a database read failure.
    pub fn load_falling_terrain(&self) -> Result<FallingTerrain, StorageError> {
        let read = self.db.begin_read()?;
        let meta = read.open_table(META_TABLE)?;
        let table = read.open_table(FALLING_TABLE)?;
        let mut falling = FallingTerrain {
            last_id: read_meta_u64(&meta, META_LAST_FALLING_ID)?,
            bodies: Vec::new(),
        };
        for row in table.iter()? {
            let (key, raw) = row?;
            let body: FallingBody = bitcode::decode(raw.value())?;
            let pose = body.pose;
            if pose.id == 0
                || pose.id != key.value()
                || pose.id > falling.last_id
                || !pose
                    .position_m
                    .into_iter()
                    .chain(pose.previous_position_m)
                    .chain(pose.velocity_m_s)
                    .chain(body.center_of_mass_m)
                    .all(f64::is_finite)
                || !valid_shape(&body)
            {
                return Err(StorageError::Serialization(format!(
                    "invalid falling body {}",
                    pose.id
                )));
            }
            falling.bodies.push(body);
        }
        Ok(falling)
    }

    /// Atomically persists a chunk checkpoint at `world_tick`, updates `META_WORLD_TICK`,
    /// advances `META_CHECKPOINT_EVENT_SEQ`, and prunes superseded WAL events from `EVENT_TABLE`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if the write transaction fails.
    pub fn commit_checkpoint(
        &self,
        world_tick: u64,
        chunks: &[DirtyChunk],
    ) -> Result<(), StorageError> {
        let write = self.db.begin_write()?;
        write_chunks(&write, chunks)?;
        mark_checkpoint(&write, world_tick, 0)?;
        write.commit()?;
        Ok(())
    }

    /// Writes a single programmable script record by full 24-byte `WorldPos` key.
    ///
    /// # Errors
    /// Returns [`StorageError`] if the write transaction fails.
    pub fn write_script(
        &self,
        key: [u8; WORLD_POS_KEY_LEN],
        record: &ScriptRecord,
    ) -> Result<(), StorageError> {
        let write = self.db.begin_write()?;
        {
            let mut table = write.open_table(SCRIPT_TABLE)?;
            table.insert(key, bitcode::encode(record).as_slice())?;
        }
        write.commit()?;
        Ok(())
    }

    /// Replaces the contents of `SCRIPT_TABLE` with `scripts`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if the write transaction fails.
    pub fn replace_scripts(&self, scripts: &[ScriptRecord]) -> Result<(), StorageError> {
        let write = self.db.begin_write()?;
        {
            let mut table = write.open_table(SCRIPT_TABLE)?;
            let mut existing = Vec::new();
            for entry in table.iter()? {
                let (key, _) = entry?;
                existing.push(key.value());
            }
            for key in existing {
                if scripts
                    .iter()
                    .any(|record| world_pos_key(record.pos) == key)
                {
                    continue;
                }
                table.remove(key)?;
            }
            for record in scripts {
                table.insert(
                    world_pos_key(record.pos),
                    bitcode::encode(record).as_slice(),
                )?;
            }
        }
        write.commit()?;
        Ok(())
    }

    /// Replaces the contents of `MACHINE_TABLE` with `machines`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if the write transaction fails.
    pub fn replace_machines(&self, machines: &[MachineRecord]) -> Result<(), StorageError> {
        let write = self.db.begin_write()?;
        {
            let mut table = write.open_table(MACHINE_TABLE)?;
            let mut existing = Vec::new();
            for entry in table.iter()? {
                let (key, _) = entry?;
                existing.push(key.value());
            }
            for key in existing {
                if machines
                    .iter()
                    .any(|record| world_pos_key(record.pos) == key)
                {
                    continue;
                }
                table.remove(key)?;
            }
            for record in machines {
                table.insert(
                    world_pos_key(record.pos),
                    bitcode::encode(record).as_slice(),
                )?;
            }
        }
        write.commit()?;
        Ok(())
    }

    /// Appends a chat message under the next monotonic `u64` sequence ID, ring-pruning
    /// oldest messages when `CHAT_TABLE` exceeds `max_chat_history`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if the write transaction fails.
    pub fn append_chat(&self, record: &ChatRecord) -> Result<u64, StorageError> {
        let write = self.db.begin_write()?;
        let seq = append_chat_in_tx(&write, record, self.max_chat_history)?;
        write.commit()?;
        Ok(seq)
    }

    /// Appends a single [`WorldEvent`] to `EVENT_TABLE` under the next monotonic sequence ID.
    ///
    /// # Errors
    /// Returns [`StorageError`] if the write transaction fails.
    pub fn append_event(&self, event: &WorldEvent) -> Result<u64, StorageError> {
        let next = self.append_events(std::slice::from_ref(event))?;
        Ok(next - 1)
    }

    /// Appends a slice of [`WorldEvent`]s to `EVENT_TABLE` atomically in one transaction,
    /// returning the updated `next_event_seq`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if the write transaction fails.
    pub fn append_events(&self, events: &[WorldEvent]) -> Result<u64, StorageError> {
        let write = self.db.begin_write()?;
        let next_seq = append_events_in_tx(&write, events)?;
        write.commit()?;
        Ok(next_seq)
    }

    /// Replaces the contents of `CREATURE_TABLE` with `creatures`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if the write transaction fails.
    pub fn replace_creatures(&self, creatures: &[CreatureRecord]) -> Result<(), StorageError> {
        let write = self.db.begin_write()?;
        {
            let mut table = write.open_table(CREATURE_TABLE)?;
            let mut existing = Vec::new();
            for entry in table.iter()? {
                let (key, _) = entry?;
                existing.push(key.value());
            }
            for id in existing {
                if creatures.iter().any(|creature| creature.id == id) {
                    continue;
                }
                table.remove(id)?;
            }
            for creature in creatures {
                table.insert(creature.id, bitcode::encode(creature).as_slice())?;
            }
        }
        write.commit()?;
        Ok(())
    }

    /// Persists a player record keyed by full 32-byte Ed25519 public key.
    ///
    /// # Errors
    /// Returns [`StorageError`] if the write transaction fails.
    pub fn write_player(
        &self,
        pubkey: PlayerPubkey,
        record: &PlayerRecord,
    ) -> Result<(), StorageError> {
        let write = self.db.begin_write()?;
        {
            let mut table = write.open_table(PLAYER_TABLE)?;
            table.insert(pubkey, bitcode::encode(record).as_slice())?;
        }
        write.commit()?;
        Ok(())
    }

    /// Replaces the contents of `PLACED_VOXEL_TABLE` with full 24-byte `WorldPos` keys.
    ///
    /// # Errors
    /// Returns [`StorageError`] if the write transaction fails.
    pub fn replace_placed_voxels(&self, positions: &[WorldPos]) -> Result<(), StorageError> {
        let write = self.db.begin_write()?;
        write_placed(&write, positions)?;
        write.commit()?;
        Ok(())
    }

    /// Loads a raw compressed [`ChunkRecord`] from `CHUNK_TABLE`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if reading from `CHUNK_TABLE` fails.
    pub fn load_chunk(
        &self,
        key: [u8; CHUNK_KEY_LEN],
    ) -> Result<Option<ChunkRecord>, StorageError> {
        let read = self.db.begin_read()?;
        let table = read.open_table(CHUNK_TABLE)?;
        let Some(value) = table.get(key)? else {
            return Ok(None);
        };
        Ok(Some(ChunkRecord {
            coord: chunk_coord_from_key(key),
            compressed_chunk: value.value().to_vec(),
        }))
    }

    /// Loads and decodes a full chunk bundle (voxels, ext, `latent_heat_j`, block entities, agri).
    ///
    /// # Errors
    /// Returns [`StorageError`] if reading or decoding the chunk bundle fails.
    pub fn load_chunk_bundle(
        &self,
        coord: ChunkCoord,
    ) -> Result<Option<DecodedChunkBundle>, StorageError> {
        let Some(record) = self.load_chunk(chunk_coord_key(coord))? else {
            return Ok(None);
        };
        decode_chunk_bundle(&record).map(Some).map_err(Into::into)
    }

    /// Scans all compressed [`ChunkRecord`]s stored in `CHUNK_TABLE`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if reading `CHUNK_TABLE` fails.
    pub fn load_chunks(&self) -> Result<Vec<ChunkRecord>, StorageError> {
        let read = self.db.begin_read()?;
        let table = read.open_table(CHUNK_TABLE)?;
        let mut records = Vec::new();
        for entry in table.iter()? {
            let (key, value) = entry?;
            records.push(ChunkRecord {
                coord: chunk_coord_from_key(key.value()),
                compressed_chunk: value.value().to_vec(),
            });
        }
        Ok(records)
    }

    /// Loads all creature snapshots from `CREATURE_TABLE`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if reading or decoding `CREATURE_TABLE` fails.
    pub fn load_creatures(&self) -> Result<Vec<CreatureRecord>, StorageError> {
        let read = self.db.begin_read()?;
        let table = read.open_table(CREATURE_TABLE)?;
        let mut creatures = Vec::new();
        for entry in table.iter()? {
            let (_, value) = entry?;
            creatures.push(bitcode::decode::<CreatureRecord>(value.value())?);
        }
        Ok(creatures)
    }

    /// Loads all script records from `SCRIPT_TABLE`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if reading or decoding `SCRIPT_TABLE` fails.
    pub fn load_scripts(
        &self,
    ) -> Result<Vec<([u8; WORLD_POS_KEY_LEN], ScriptRecord)>, StorageError> {
        let read = self.db.begin_read()?;
        let table = read.open_table(SCRIPT_TABLE)?;
        let mut scripts = Vec::new();
        for entry in table.iter()? {
            let (key, value) = entry?;
            scripts.push((key.value(), bitcode::decode::<ScriptRecord>(value.value())?));
        }
        Ok(scripts)
    }

    /// Loads all machine records from `MACHINE_TABLE`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if reading or decoding `MACHINE_TABLE` fails.
    pub fn load_machines(&self) -> Result<Vec<MachineRecord>, StorageError> {
        let read = self.db.begin_read()?;
        let table = read.open_table(MACHINE_TABLE)?;
        let mut machines = Vec::new();
        for entry in table.iter()? {
            let (_, value) = entry?;
            machines.push(bitcode::decode::<MachineRecord>(value.value())?);
        }
        Ok(machines)
    }

    /// Loads the most recent `limit` chat messages with their monotonic sequence IDs.
    ///
    /// # Errors
    /// Returns [`StorageError`] if reading or decoding `CHAT_TABLE` fails.
    pub fn load_chat_entries(&self, limit: usize) -> Result<Vec<(u64, ChatRecord)>, StorageError> {
        let read = self.db.begin_read()?;
        let table = read.open_table(CHAT_TABLE)?;
        let mut history = Vec::new();
        for entry in table.iter()? {
            let (key, value) = entry?;
            history.push((key.value(), bitcode::decode::<ChatRecord>(value.value())?));
        }
        if history.len() > limit {
            let drain = history.len() - limit;
            history.drain(0..drain);
        }
        Ok(history)
    }

    /// Loads the most recent `limit` chat messages in monotonic order.
    ///
    /// # Errors
    /// Returns [`StorageError`] if reading or decoding `CHAT_TABLE` fails.
    pub fn load_chat_history(&self, limit: usize) -> Result<Vec<ChatRecord>, StorageError> {
        Ok(self
            .load_chat_entries(limit)?
            .into_iter()
            .map(|(_, record)| record)
            .collect())
    }

    /// Replaces `CHAT_TABLE` with `history` assigned fresh monotonic sequence IDs `0..N`,
    /// obeying `max_chat_history` ring pruning.
    ///
    /// # Errors
    /// Returns [`StorageError`] if the write transaction fails.
    pub fn replace_chat_history(&self, history: &[ChatRecord]) -> Result<(), StorageError> {
        let write = self.db.begin_write()?;
        {
            let mut table = write.open_table(CHAT_TABLE)?;
            let mut existing = Vec::new();
            for entry in table.iter()? {
                let (key, _) = entry?;
                existing.push(key.value());
            }
            for key in existing {
                table.remove(key)?;
            }
            let start = history.len().saturating_sub(self.max_chat_history);
            for (idx, record) in history[start..].iter().enumerate() {
                let seq = u64::try_from(idx).map_err(|_| {
                    StorageError::Serialization("chat sequence overflowed u64".to_owned())
                })?;
                table.insert(seq, bitcode::encode(record).as_slice())?;
            }
            let next_seq = u64::try_from(history.len() - start).map_err(|_| {
                StorageError::Serialization("chat sequence overflowed u64".to_owned())
            })?;
            let mut meta = write.open_table(META_TABLE)?;
            meta.insert(META_NEXT_CHAT_SEQ, next_seq.to_le_bytes().as_slice())?;
        }
        write.commit()?;
        Ok(())
    }

    /// Loads a player record by full 32-byte Ed25519 public key.
    ///
    /// # Errors
    /// Returns [`StorageError`] if reading or decoding `PLAYER_TABLE` fails.
    pub fn load_player(&self, pubkey: PlayerPubkey) -> Result<Option<PlayerRecord>, StorageError> {
        let read = self.db.begin_read()?;
        let table = read.open_table(PLAYER_TABLE)?;
        let Some(value) = table.get(pubkey)? else {
            return Ok(None);
        };
        Ok(Some(bitcode::decode::<PlayerRecord>(value.value())?))
    }

    /// Loads all placed voxel coordinates from `PLACED_VOXEL_TABLE`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if reading `PLACED_VOXEL_TABLE` fails.
    pub fn load_placed_voxels(&self) -> Result<Vec<WorldPos>, StorageError> {
        let read = self.db.begin_read()?;
        let table = read.open_table(PLACED_VOXEL_TABLE)?;
        let mut positions = Vec::new();
        for entry in table.iter()? {
            let (key, _) = entry?;
            positions.push(world_pos_from_key(key.value()));
        }
        Ok(positions)
    }

    /// Loads pending WAL [`WorldEvent`]s at or after `META_CHECKPOINT_EVENT_SEQ`, ordered by `seq`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if reading or decoding `EVENT_TABLE` fails.
    pub fn load_pending_events(&self) -> Result<Vec<(u64, WorldEvent)>, StorageError> {
        let read = self.db.begin_read()?;
        let meta = read.open_table(META_TABLE)?;
        let checkpoint_seq = read_meta_u64(&meta, META_CHECKPOINT_EVENT_SEQ)?;
        let table = read.open_table(EVENT_TABLE)?;
        let mut events = Vec::new();
        for entry in table.range(checkpoint_seq..)? {
            let (key, value) = entry?;
            events.push((key.value(), bitcode::decode::<WorldEvent>(value.value())?));
        }
        Ok(events)
    }

    /// Recovers the authoritative world state from the latest `CHUNK_TABLE` checkpoint
    /// plus deterministic replay of all pending `EVENT_TABLE` WAL records.
    ///
    /// # Errors
    /// Returns [`StorageError`] if loading chunks, decoding bundles, or replaying WAL fails.
    pub fn recover_world(&self) -> Result<RecoveredWorld, StorageError> {
        let world_tick = self.world_tick()?;
        let records = self.load_chunks()?;
        let mut recovered = RecoveredWorld {
            falling: self.load_falling_terrain()?,
            world_tick,
            ..RecoveredWorld::default()
        };

        for record in records {
            let bundle = decode_chunk_bundle(&record)?;
            let coord = bundle.chunk.coord();
            let _ = recovered.world.insert_chunk(bundle.chunk);
            if !bundle.agri.crops.is_empty() || !bundle.agri.soils.is_empty() {
                recovered.agri.insert(coord, bundle.agri);
            }
        }
        recovered.world.clear_render_dirty();
        recovered.world.clear_storage_dirty();

        let pending_events = self.load_pending_events()?;
        for (_, event) in &pending_events {
            recovered.apply_event(event);
        }
        recovered.replayed_events = pending_events.len();

        Ok(recovered)
    }

    /// Loads a chunk bundle off the Tokio async runtime via `spawn_blocking`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if the blocking task panics or decoding fails.
    pub async fn load_chunk_bundle_async(
        &self,
        coord: ChunkCoord,
    ) -> Result<Option<DecodedChunkBundle>, StorageError> {
        let db = self.clone();
        tokio::task::spawn_blocking(move || db.load_chunk_bundle(coord))
            .await
            .map_err(|err| StorageError::Io(format!("spawn_blocking join error: {err}")))?
    }

    /// Recovers the world off the Tokio async runtime via `spawn_blocking`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if the blocking task panics or recovery fails.
    pub async fn recover_world_async(&self) -> Result<RecoveredWorld, StorageError> {
        let db = self.clone();
        tokio::task::spawn_blocking(move || db.recover_world())
            .await
            .map_err(|err| StorageError::Io(format!("spawn_blocking join error: {err}")))?
    }
}

fn append_chat_in_tx(
    write: &WriteTransaction,
    record: &ChatRecord,
    max_chat_history: usize,
) -> Result<u64, StorageError> {
    let seq = {
        let mut meta = write.open_table(META_TABLE)?;
        let seq = read_meta_u64(&meta, META_NEXT_CHAT_SEQ)?;
        meta.insert(META_NEXT_CHAT_SEQ, (seq + 1).to_le_bytes().as_slice())?;
        seq
    };
    {
        let mut table = write.open_table(CHAT_TABLE)?;
        table.insert(seq, bitcode::encode(record).as_slice())?;
        if max_chat_history == 0 {
            let mut keys = Vec::new();
            for entry in table.iter()? {
                let (k, _) = entry?;
                keys.push(k.value());
            }
            for k in keys {
                table.remove(k)?;
            }
        } else {
            let len = usize::try_from(table.len()?).unwrap_or(usize::MAX);
            if len > max_chat_history {
                let to_prune = len - max_chat_history;
                let mut prune_keys = Vec::with_capacity(to_prune);
                for entry in table.iter()? {
                    if prune_keys.len() >= to_prune {
                        break;
                    }
                    let (k, _) = entry?;
                    prune_keys.push(k.value());
                }
                for k in prune_keys {
                    table.remove(k)?;
                }
            }
        }
    }
    Ok(seq)
}

fn valid_shape(body: &FallingBody) -> bool {
    // A body is packed relative to its component-wise minimum. Two
    // entries for one cell would overwrite one another on landing.
    let mut occupied = FxHashSet::default();
    let mut minimum = [i64::MAX; 3];
    for cell in body.cells.iter() {
        let p = cell.pos;
        if !occupied.insert(p) || cell.voxel.material == 0 || !cell.latent_heat_j.is_finite() {
            return false;
        }
        for (low, offset) in minimum.iter_mut().zip([p.x, p.y, p.z]) {
            *low = (*low).min(offset);
        }
    }
    minimum == [0; 3]
}

fn append_events_in_tx(
    write: &WriteTransaction,
    events: &[WorldEvent],
) -> Result<u64, StorageError> {
    let mut seq = {
        let meta = write.open_table(META_TABLE)?;
        read_meta_u64(&meta, META_NEXT_EVENT_SEQ)?
    };
    if !events.is_empty() {
        let mut table = write.open_table(EVENT_TABLE)?;
        for event in events {
            table.insert(seq, bitcode::encode(event).as_slice())?;
            seq += 1;
        }
        let mut meta = write.open_table(META_TABLE)?;
        meta.insert(META_NEXT_EVENT_SEQ, seq.to_le_bytes().as_slice())?;
    }
    Ok(seq)
}

fn mark_checkpoint(
    write: &WriteTransaction,
    world_tick: u64,
    covered_events: usize,
) -> Result<(), StorageError> {
    let next_event_seq = {
        let mut meta = write.open_table(META_TABLE)?;
        let next_event_seq = read_meta_u64(&meta, META_NEXT_EVENT_SEQ)?
            .checked_add(covered_events as u64)
            .ok_or_else(|| StorageError::Serialization("event sequence exhausted".to_owned()))?;
        if covered_events != 0 {
            meta.insert(META_NEXT_EVENT_SEQ, next_event_seq.to_le_bytes().as_slice())?;
        }
        meta.insert(META_WORLD_TICK, world_tick.to_le_bytes().as_slice())?;
        meta.insert(
            META_CHECKPOINT_EVENT_SEQ,
            next_event_seq.to_le_bytes().as_slice(),
        )?;
        next_event_seq
    };
    prune_events_before(write, next_event_seq)
}

fn prune_events_before(write: &WriteTransaction, up_to_seq: u64) -> Result<(), StorageError> {
    let mut table = write.open_table(EVENT_TABLE)?;
    let mut keys = Vec::new();
    for entry in table.range(..up_to_seq)? {
        let (k, _) = entry?;
        keys.push(k.value());
    }
    for k in keys {
        table.remove(k)?;
    }
    Ok(())
}

/// Non-chunk immediate mutations batched into one `spawn_blocking` write transaction.
#[derive(Default)]
struct ImmediateWriteBatch {
    events: Vec<WorldEvent>,
    scripts: Vec<([u8; WORLD_POS_KEY_LEN], ScriptRecord)>,
    players: Vec<(PlayerPubkey, Box<PlayerRecord>)>,
    chats: Vec<ChatRecord>,
    checkpoints: Vec<(u64, Vec<DirtyChunk>)>,
}

impl ImmediateWriteBatch {
    const fn is_empty(&self) -> bool {
        self.events.is_empty()
            && self.scripts.is_empty()
            && self.players.is_empty()
            && self.chats.is_empty()
            && self.checkpoints.is_empty()
    }
}

fn execute_blocking_flush(
    db: &StorageDatabase,
    chunks: &[DirtyChunk],
    immediate: &ImmediateWriteBatch,
) -> Result<usize, StorageError> {
    if chunks.is_empty() && immediate.is_empty() {
        return Ok(0);
    }

    let mut count = 0usize;
    let write = db.db.begin_write()?;

    if !chunks.is_empty() {
        let mut chunk_table = write.open_table(CHUNK_TABLE)?;
        for chunk in chunks {
            chunk_table.insert(
                chunk_coord_key(chunk.record.coord),
                chunk.record.compressed_chunk.as_slice(),
            )?;
            count += 1;
        }
    }

    if !immediate.scripts.is_empty() {
        let mut script_table = write.open_table(SCRIPT_TABLE)?;
        for (key, record) in &immediate.scripts {
            script_table.insert(*key, bitcode::encode(record).as_slice())?;
            count += 1;
        }
    }

    if !immediate.players.is_empty() {
        let mut player_table = write.open_table(PLAYER_TABLE)?;
        for (pubkey, record) in &immediate.players {
            player_table.insert(*pubkey, bitcode::encode(record.as_ref()).as_slice())?;
            count += 1;
        }
    }

    for chat in &immediate.chats {
        let _ = append_chat_in_tx(&write, chat, db.max_chat_history)?;
        count += 1;
    }

    if !immediate.events.is_empty() {
        let _ = append_events_in_tx(&write, &immediate.events)?;
        count += immediate.events.len();
    }

    for (world_tick, ckpt_chunks) in &immediate.checkpoints {
        write_chunks(&write, ckpt_chunks)?;
        count += ckpt_chunks.len();
        mark_checkpoint(&write, *world_tick, 0)?;
        count += 1;
    }

    write.commit()?;
    Ok(count)
}

/// Async channel actor that executes all synchronous `redb` transactions inside
/// `tokio::task::spawn_blocking`.
#[derive(Debug)]
pub struct StorageWorker {
    rx: mpsc::Receiver<StorageCommand>,
    policy: StorageBatchPolicy,
    db: StorageDatabase,
    chunk_batch: Vec<DirtyChunk>,
}

impl StorageWorker {
    /// Creates a new storage worker wrapping `rx`, `policy`, and `db`.
    #[must_use]
    pub const fn new(
        rx: mpsc::Receiver<StorageCommand>,
        policy: StorageBatchPolicy,
        db: StorageDatabase,
    ) -> Self {
        Self {
            rx,
            policy,
            db,
            chunk_batch: Vec::new(),
        }
    }

    /// Spawns the storage worker onto the active Tokio runtime and returns its [`StorageFacade`]
    /// and join handle.
    #[must_use]
    pub fn spawn(
        db: StorageDatabase,
        policy: StorageBatchPolicy,
        channel_capacity: usize,
    ) -> (StorageFacade, JoinHandle<Result<(), StorageError>>) {
        let (tx, rx) = mpsc::channel(channel_capacity.max(1));
        let worker = Self::new(rx, policy, db);
        let handle = tokio::spawn(worker.run());
        (StorageFacade::new(tx), handle)
    }

    /// Returns the active batch policy.
    #[must_use]
    pub const fn policy(&self) -> StorageBatchPolicy {
        self.policy
    }

    /// Returns a reference to the underlying [`StorageDatabase`].
    #[must_use]
    pub const fn database(&self) -> &StorageDatabase {
        &self.db
    }

    /// Receives a single command directly from the channel (primarily for unit tests).
    pub async fn recv(&mut self) -> Option<StorageCommand> {
        self.rx.recv().await
    }

    /// Runs the storage actor loop until all [`StorageFacade`] senders are dropped,
    /// flushing any buffered chunks before exiting.
    ///
    /// # Errors
    /// Returns [`StorageError`] if any background `redb` flush fails.
    pub async fn run(mut self) -> Result<(), StorageError> {
        let flush_interval = Duration::from_secs(self.policy.flush_interval_seconds.max(1));

        loop {
            let next_cmd = if self.chunk_batch.is_empty() {
                self.rx.recv().await
            } else if let Ok(cmd) = tokio::time::timeout(flush_interval, self.rx.recv()).await {
                cmd
            } else {
                let pending = std::mem::take(&mut self.chunk_batch);
                self.flush_in_blocking(pending, ImmediateWriteBatch::default())
                    .await?;
                continue;
            };

            let Some(first_cmd) = next_cmd else {
                break;
            };

            let mut immediate = ImmediateWriteBatch::default();
            let mut flush_chunks = false;
            let mut flush_acks: Vec<oneshot::Sender<Result<(), String>>> = Vec::new();
            let mut wal_acks: Vec<oneshot::Sender<Result<(), String>>> = Vec::new();

            self.ingest_command(
                first_cmd,
                &mut immediate,
                &mut flush_chunks,
                &mut flush_acks,
                &mut wal_acks,
            );

            while self.chunk_batch.len() < self.policy.max_dirty_chunks {
                match self.rx.try_recv() {
                    Ok(cmd) => self.ingest_command(
                        cmd,
                        &mut immediate,
                        &mut flush_chunks,
                        &mut flush_acks,
                        &mut wal_acks,
                    ),
                    Err(_) => break,
                }
            }

            if self.chunk_batch.len() >= self.policy.max_dirty_chunks {
                flush_chunks = true;
            }

            let chunks_to_write = if flush_chunks {
                std::mem::take(&mut self.chunk_batch)
            } else {
                Vec::new()
            };

            let result = self.flush_in_blocking(chunks_to_write, immediate).await;
            match result {
                Ok(_) => {
                    for ack in flush_acks.into_iter().chain(wal_acks) {
                        let _ = ack.send(Ok(()));
                    }
                }
                Err(err) => {
                    let msg = err.to_string();
                    for ack in flush_acks.into_iter().chain(wal_acks) {
                        let _ = ack.send(Err(msg.clone()));
                    }
                    return Err(err);
                }
            }
        }

        if !self.chunk_batch.is_empty() {
            let pending = std::mem::take(&mut self.chunk_batch);
            self.flush_in_blocking(pending, ImmediateWriteBatch::default())
                .await?;
        }
        Ok(())
    }

    /// Drains currently queued commands and flushes them inside `tokio::task::spawn_blocking`.
    ///
    /// # Errors
    /// Returns [`StorageError`] if the blocking task panics or `redb` commit fails.
    pub async fn drain_once(&mut self) -> Result<usize, StorageError> {
        let mut immediate = ImmediateWriteBatch::default();
        let mut flush_acks: Vec<oneshot::Sender<Result<(), String>>> = Vec::new();
        let mut wal_acks: Vec<oneshot::Sender<Result<(), String>>> = Vec::new();
        let mut flush_chunks = false;
        let timeout = Duration::from_secs(self.policy.flush_interval_seconds.max(1));

        while self.chunk_batch.len() < self.policy.max_dirty_chunks {
            let command = if self.chunk_batch.is_empty() && immediate.is_empty() {
                match tokio::time::timeout(timeout, self.rx.recv()).await {
                    Ok(cmd) => cmd,
                    Err(_) => break,
                }
            } else {
                self.rx.try_recv().ok()
            };

            let Some(cmd) = command else {
                break;
            };
            self.ingest_command(
                cmd,
                &mut immediate,
                &mut flush_chunks,
                &mut flush_acks,
                &mut wal_acks,
            );
        }

        let chunks_to_write = std::mem::take(&mut self.chunk_batch);
        let result = self.flush_in_blocking(chunks_to_write, immediate).await;
        match result {
            Ok(processed) => {
                for ack in flush_acks.into_iter().chain(wal_acks) {
                    let _ = ack.send(Ok(()));
                }
                Ok(processed)
            }
            Err(err) => {
                let msg = err.to_string();
                for ack in flush_acks.into_iter().chain(wal_acks) {
                    let _ = ack.send(Err(msg.clone()));
                }
                Err(err)
            }
        }
    }

    fn ingest_command(
        &mut self,
        cmd: StorageCommand,
        immediate: &mut ImmediateWriteBatch,
        flush_chunks: &mut bool,
        flush_acks: &mut Vec<oneshot::Sender<Result<(), String>>>,
        wal_acks: &mut Vec<oneshot::Sender<Result<(), String>>>,
    ) {
        match cmd {
            StorageCommand::WriteChunk(chunk) => {
                self.chunk_batch.push(chunk);
            }
            StorageCommand::WriteEvent(event) => {
                immediate.events.push(event);
            }
            StorageCommand::WriteEvents(mut events) => {
                immediate.events.append(&mut events);
            }
            StorageCommand::PersistenceBatch(mut batch) => {
                immediate.events.append(&mut batch.events);
                if batch.is_checkpoint {
                    let mut all_chunks = std::mem::take(&mut self.chunk_batch);
                    all_chunks.append(&mut batch.dirty_chunks);
                    immediate.checkpoints.push((batch.world_tick, all_chunks));
                } else {
                    self.chunk_batch.append(&mut batch.dirty_chunks);
                }
            }
            StorageCommand::CommitCheckpoint {
                world_tick,
                mut chunks,
            } => {
                let mut all_chunks = std::mem::take(&mut self.chunk_batch);
                all_chunks.append(&mut chunks);
                immediate.checkpoints.push((world_tick, all_chunks));
            }
            StorageCommand::WriteScript { key, record } => {
                immediate.scripts.push((key, record));
            }
            StorageCommand::WritePlayer { pubkey, record } => {
                immediate.players.push((pubkey, record));
            }
            StorageCommand::AppendChat(record) => {
                immediate.chats.push(record);
            }
            StorageCommand::Flush(ack) => {
                *flush_chunks = true;
                flush_acks.push(ack);
            }
            StorageCommand::FlushWal(ack) => {
                wal_acks.push(ack);
            }
        }
    }

    async fn flush_in_blocking(
        &self,
        chunks: Vec<DirtyChunk>,
        immediate: ImmediateWriteBatch,
    ) -> Result<usize, StorageError> {
        if chunks.is_empty() && immediate.is_empty() {
            return Ok(0);
        }
        let db = self.db.clone();
        tokio::task::spawn_blocking(move || execute_blocking_flush(&db, &chunks, &immediate))
            .await
            .map_err(|err| StorageError::Io(format!("spawn_blocking join error: {err}")))?
    }
}
