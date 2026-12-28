use bitcode::{Decode, Encode};
use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::item::Inventory;
use cosmos_core::voxel::MaterialId;
use cosmos_voxel::ChunkData;
use redb::{
    Database, ReadableDatabase, ReadableTable, TableDefinition, TableError, WriteTransaction,
};

use crate::codec::encode_chunk_bundle;
use crate::error::{SchemaError, StorageError};
use crate::record::{
    CHUNK_KEY_LEN, ChatRecord, PLAYER_PUBKEY_LEN, PlayerAchievementRecord, PlayerBodyPartRecord,
    PlayerBodyRecord, PlayerEquipmentRecord, PlayerPubkey, PlayerRecord, PlayerStatsRecord,
    WORLD_POS_KEY_LEN, chunk_coord_key, world_pos_key,
};

/// Current `world.redb` schema version written into `META_TABLE["schema_version"]`.
pub const CURRENT_SCHEMA_VERSION: u32 = 4;

/// Highest id assigned to a moving terrain fragment, including settled fragments.
pub const META_LAST_FALLING_ID: &str = "last_falling_id";
/// Complete airborne shapes and their fixed-step SI transforms keyed by body id.
pub const FALLING_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("falling");

/// `META_TABLE` key for the `u32` schema version (stored as 8-byte LE `u64`).
pub const META_SCHEMA_VERSION: &str = "schema_version";
/// `META_TABLE` key for the authoritative `world_tick` (`u64` LE).
pub const META_WORLD_TICK: &str = "world_tick";
/// `META_TABLE` key for the monotonic `CHAT_TABLE` sequence counter (`u64` LE).
pub const META_NEXT_CHAT_SEQ: &str = "next_chat_seq";
/// `META_TABLE` key for the monotonic `EVENT_TABLE` sequence counter (`u64` LE).
pub const META_NEXT_EVENT_SEQ: &str = "next_event_seq";
/// `META_TABLE` key for the WAL event sequence already captured by the latest chunk checkpoint.
pub const META_CHECKPOINT_EVENT_SEQ: &str = "checkpoint_event_seq";

/// Metadata table storing `schema_version` and monotonic global counters.
pub const META_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("meta");
/// Compressed chunk persistence table keyed by `[u8; 12]` (`ChunkCoord`: `3 × i32 LE`).
pub const CHUNK_TABLE: TableDefinition<[u8; CHUNK_KEY_LEN], &[u8]> = TableDefinition::new("chunk");
/// Programmable processor table keyed by `[u8; 24]` (`WorldPos`: `3 × i64 LE`).
pub const SCRIPT_TABLE: TableDefinition<[u8; WORLD_POS_KEY_LEN], &[u8]> =
    TableDefinition::new("script");
/// Industrial machine table keyed by `[u8; 24]` (`WorldPos`: `3 × i64 LE`).
pub const MACHINE_TABLE: TableDefinition<[u8; WORLD_POS_KEY_LEN], &[u8]> =
    TableDefinition::new("machine");
/// Player-placed voxel tracking table keyed by `[u8; 24]` (`WorldPos`: `3 × i64 LE`).
pub const PLACED_VOXEL_TABLE: TableDefinition<[u8; WORLD_POS_KEY_LEN], &[u8]> =
    TableDefinition::new("placed_voxel");
/// Chat history table keyed by monotonic `u64` sequence ID (`next_chat_seq`).
pub const CHAT_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("chat");
/// Persisted multi-voxel creatures table keyed by `u64` `creature_id`.
pub const CREATURE_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("creature");
/// Persisted player records keyed by full 32-byte Ed25519 public key.
pub const PLAYER_TABLE: TableDefinition<[u8; PLAYER_PUBKEY_LEN], &[u8]> =
    TableDefinition::new("player");
/// Write-ahead world event log keyed by monotonic `u64` sequence ID (`next_event_seq`).
pub const EVENT_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("event");

const LEGACY_WORLD_POS_KEY_LEN: usize = 15;
const LEGACY_PLAYER_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("player");
const LEGACY_SCRIPT_TABLE: TableDefinition<[u8; LEGACY_WORLD_POS_KEY_LEN], &[u8]> =
    TableDefinition::new("script");
const LEGACY_MACHINE_TABLE: TableDefinition<[u8; LEGACY_WORLD_POS_KEY_LEN], &[u8]> =
    TableDefinition::new("machine");
const LEGACY_PLACED_VOXEL_TABLE: TableDefinition<[u8; LEGACY_WORLD_POS_KEY_LEN], &[u8]> =
    TableDefinition::new("placed_voxel");

/// Legacy v1 chat record keyed by millisecond timestamp.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct LegacyV1ChatRecord {
    /// Millisecond timestamp used as the old key.
    pub timestamp_millis: u64,
    /// Sender display string.
    pub sender: String,
    /// Message text.
    pub content: String,
}

/// Legacy v1 player stats using integer counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub struct LegacyV1PlayerStats {
    /// Health integer.
    pub health: u16,
    /// Hunger integer.
    pub hunger: u16,
    /// Oxygen integer.
    pub oxygen: u16,
    /// Unscaled temperature integer.
    pub body_temperature: u16,
    /// Unscaled radiation integer.
    pub radiation: u16,
}

/// Legacy v1 body part using integer health.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub struct LegacyV1BodyPart {
    /// Part health integer.
    pub health: u16,
    /// Part material ID.
    pub material: MaterialId,
}

/// Legacy v1 6-part body record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub struct LegacyV1BodyRecord {
    /// Head.
    pub head: LegacyV1BodyPart,
    /// Torso.
    pub torso: LegacyV1BodyPart,
    /// Left arm.
    pub left_arm: LegacyV1BodyPart,
    /// Right arm.
    pub right_arm: LegacyV1BodyPart,
    /// Left leg.
    pub left_leg: LegacyV1BodyPart,
    /// Right leg.
    pub right_leg: LegacyV1BodyPart,
}

/// Legacy v1 player record keyed by ephemeral `u64` session ID.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct LegacyV1PlayerRecord {
    /// World voxel position.
    pub position: WorldPos,
    /// Inventory.
    pub inventory: Inventory,
    /// Selected slot.
    pub selected_slot: usize,
    /// Integer survival stats.
    pub stats: LegacyV1PlayerStats,
    /// Integer body part health.
    pub body: LegacyV1BodyRecord,
    /// Achievements.
    pub achievements: PlayerAchievementRecord,
}

/// Legacy v1/v2 chunk payload storing raw un-RLE material arrays.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct LegacyRawChunkRecord {
    /// Chunk coordinate.
    pub coord: ChunkCoord,
    /// Raw chunk materials (`CHUNK_VOLUME` entries).
    pub materials: Vec<MaterialId>,
}

/// Derives the deterministic 32-byte placeholder public key used when migrating v1 `u64` player IDs.
#[must_use]
pub fn legacy_player_pubkey(legacy_id: u64) -> PlayerPubkey {
    let mut key = [0u8; PLAYER_PUBKEY_LEN];
    key[0..8].copy_from_slice(&legacy_id.to_le_bytes());
    key[8..16].copy_from_slice(b"LEGACYV1");
    key
}

/// Encodes a legacy 15-byte `(ChunkCoord BE, LocalPos)` key for v1 migration tests.
#[must_use]
pub fn legacy_world_pos_key_v1(pos: WorldPos) -> [u8; LEGACY_WORLD_POS_KEY_LEN] {
    let (chunk, local) = pos.to_chunk_and_local();
    let mut key = [0u8; LEGACY_WORLD_POS_KEY_LEN];
    key[0..4].copy_from_slice(&chunk.x.to_be_bytes());
    key[4..8].copy_from_slice(&chunk.y.to_be_bytes());
    key[8..12].copy_from_slice(&chunk.z.to_be_bytes());
    key[12] = local.x;
    key[13] = local.y;
    key[14] = local.z;
    key
}

fn decode_legacy_world_pos_v1(
    key: [u8; LEGACY_WORLD_POS_KEY_LEN],
) -> Result<WorldPos, SchemaError> {
    let chunk = ChunkCoord {
        x: i32::from_be_bytes([key[0], key[1], key[2], key[3]]),
        y: i32::from_be_bytes([key[4], key[5], key[6], key[7]]),
        z: i32::from_be_bytes([key[8], key[9], key[10], key[11]]),
    };
    if usize::from(key[12]) >= cosmos_core::coord::CHUNK_SIZE
        || usize::from(key[13]) >= cosmos_core::coord::CHUNK_SIZE
        || usize::from(key[14]) >= cosmos_core::coord::CHUNK_SIZE
    {
        return Err(SchemaError::MigrationFailed {
            from: 1,
            to: 2,
            reason: format!("invalid local pos bytes {:?} in legacy key", &key[12..15]),
        });
    }
    let local = LocalPos::new(key[12], key[13], key[14]);
    Ok(chunk.to_world_pos(local))
}

/// Reads `"schema_version"` from `META_TABLE`, returning `Ok(None)` if absent.
///
/// # Errors
/// Returns [`StorageError`] if `META_TABLE` cannot be read or `"schema_version"` is corrupt.
pub fn read_schema_version(db: &Database) -> Result<Option<u32>, StorageError> {
    let read = db.begin_read()?;
    let table = match read.open_table(META_TABLE) {
        Ok(table) => table,
        Err(TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    let Some(value) = table.get(META_SCHEMA_VERSION)? else {
        return Ok(None);
    };
    let bytes = value.value();
    let version = match bytes.len() {
        8 => {
            let raw =
                u64::from_le_bytes(bytes.try_into().map_err(|_| SchemaError::CorruptMeta {
                    key: META_SCHEMA_VERSION.to_owned(),
                    reason: "expected 8 bytes".to_owned(),
                })?);
            u32::try_from(raw).map_err(|_| SchemaError::CorruptMeta {
                key: META_SCHEMA_VERSION.to_owned(),
                reason: format!("schema_version {raw} exceeds u32::MAX"),
            })?
        }
        4 => u32::from_le_bytes(bytes.try_into().map_err(|_| SchemaError::CorruptMeta {
            key: META_SCHEMA_VERSION.to_owned(),
            reason: "expected 4 bytes".to_owned(),
        })?),
        other => {
            return Err(SchemaError::CorruptMeta {
                key: META_SCHEMA_VERSION.to_owned(),
                reason: format!("unexpected byte length {other}"),
            }
            .into());
        }
    };
    Ok(Some(version))
}

/// Initializes a brand-new database with all current tables and `META_TABLE` defaults.
///
/// # Errors
/// Returns [`StorageError`] if the `redb` write transaction fails.
pub fn initialize_fresh_schema(db: &Database) -> Result<(), StorageError> {
    let write = db.begin_write()?;
    {
        let mut meta = write.open_table(META_TABLE)?;
        meta.insert(
            META_SCHEMA_VERSION,
            u64::from(CURRENT_SCHEMA_VERSION).to_le_bytes().as_slice(),
        )?;
        meta.insert(META_WORLD_TICK, 0u64.to_le_bytes().as_slice())?;
        meta.insert(META_LAST_FALLING_ID, 0u64.to_le_bytes().as_slice())?;
        meta.insert(META_NEXT_CHAT_SEQ, 0u64.to_le_bytes().as_slice())?;
        meta.insert(META_NEXT_EVENT_SEQ, 0u64.to_le_bytes().as_slice())?;
        meta.insert(META_CHECKPOINT_EVENT_SEQ, 0u64.to_le_bytes().as_slice())?;
    }
    ensure_all_tables(&write)?;
    write.commit()?;
    Ok(())
}

/// Opens all current tables inside an active write transaction so subsequent reads always succeed.
pub(crate) fn ensure_all_tables(write: &WriteTransaction) -> Result<(), StorageError> {
    let _ = write.open_table(META_TABLE)?;
    let _ = write.open_table(CHUNK_TABLE)?;
    let _ = write.open_table(FALLING_TABLE)?;
    let _ = write.open_table(SCRIPT_TABLE)?;
    let _ = write.open_table(MACHINE_TABLE)?;
    let _ = write.open_table(PLACED_VOXEL_TABLE)?;
    let _ = write.open_table(CHAT_TABLE)?;
    let _ = write.open_table(CREATURE_TABLE)?;
    let _ = write.open_table(PLAYER_TABLE)?;
    let _ = write.open_table(EVENT_TABLE)?;
    Ok(())
}

/// Validates the database schema version on open, migrating older schemas sequentially in place.
///
/// # Errors
/// Returns [`SchemaError::SchemaMissing`], [`SchemaError::SchemaTooNew`], or a migration error.
pub fn validate_or_migrate(db: &Database) -> Result<(), StorageError> {
    match read_schema_version(db)? {
        Some(v) if v == CURRENT_SCHEMA_VERSION => {
            let write = db.begin_write()?;
            ensure_all_tables(&write)?;
            ensure_meta_defaults(&write)?;
            write.commit()?;
            Ok(())
        }
        Some(v) if v < CURRENT_SCHEMA_VERSION => migrate_in_place(db, v, CURRENT_SCHEMA_VERSION),
        Some(v) => Err(SchemaError::SchemaTooNew {
            found: v,
            supported: CURRENT_SCHEMA_VERSION,
        }
        .into()),
        None => Err(SchemaError::SchemaMissing.into()),
    }
}

/// Runs sequential `migrate_v{N}_to_v{N+1}` steps from `from_version` up to `target_version`.
///
/// # Errors
/// Returns [`SchemaError::UnsupportedVersion`] or any step migration error.
pub fn migrate_in_place(
    db: &Database,
    from_version: u32,
    target_version: u32,
) -> Result<(), StorageError> {
    if from_version == 0 || from_version > target_version {
        return Err(SchemaError::UnsupportedVersion {
            found: from_version,
            supported: target_version,
        }
        .into());
    }
    let mut current = from_version;
    while current < target_version {
        match current {
            1 => migrate_v1_to_v2(db)?,
            2 => migrate_v2_to_v3(db)?,
            3 => migrate_v3_to_v4(db)?,
            other => {
                return Err(SchemaError::UnsupportedVersion {
                    found: other,
                    supported: target_version,
                }
                .into());
            }
        }
        current += 1;
    }
    Ok(())
}

/// Migrates a v1 database into v2 inside a single `redb` write transaction:
/// - `PLAYER_TABLE`: `u64` keys -> `[u8; 32]` pubkey keys + SI `f32` stats
/// - `CHAT_TABLE`: timestamp keys -> monotonic `u64` sequence IDs + `next_chat_seq`
/// - `SCRIPT_TABLE` / `MACHINE_TABLE` / `PLACED_VOXEL_TABLE`: 15-byte keys -> 24-byte `WorldPos` LE keys
/// - `CHUNK_TABLE`: 12-byte BE `ChunkCoord` keys -> 12-byte LE `ChunkCoord` keys
///
/// # Errors
/// Returns [`StorageError`] if reading, transforming, or committing any v1 table fails.
pub fn migrate_v1_to_v2(db: &Database) -> Result<(), StorageError> {
    let write = db.begin_write()?;

    migrate_v1_players(&write)?;
    migrate_legacy_pos_table(&write, LEGACY_SCRIPT_TABLE, SCRIPT_TABLE)?;
    migrate_legacy_pos_table(&write, LEGACY_MACHINE_TABLE, MACHINE_TABLE)?;
    migrate_legacy_pos_table(&write, LEGACY_PLACED_VOXEL_TABLE, PLACED_VOXEL_TABLE)?;
    let chat_count = migrate_v1_chat(&write)?;
    migrate_v1_chunks(&write)?;

    ensure_all_tables(&write)?;
    {
        let mut meta = write.open_table(META_TABLE)?;
        meta.insert(META_SCHEMA_VERSION, 2u64.to_le_bytes().as_slice())?;
        meta.insert(META_NEXT_CHAT_SEQ, chat_count.to_le_bytes().as_slice())?;
    }
    ensure_meta_defaults(&write)?;
    write.commit()?;
    Ok(())
}

fn upgrade_v1_player_bytes(raw: &[u8]) -> Vec<u8> {
    let Ok(legacy) = bitcode::decode::<LegacyV1PlayerRecord>(raw) else {
        return raw.to_vec();
    };
    let upgraded = PlayerRecord {
        position: legacy.position,
        rotation: [0.0, 0.0, 0.0, 1.0],
        inventory: legacy.inventory,
        selected_slot: legacy.selected_slot,
        equipment: PlayerEquipmentRecord::default(),
        stats: PlayerStatsRecord {
            health: f32::from(legacy.stats.health),
            hunger: f32::from(legacy.stats.hunger),
            oxygen: f32::from(legacy.stats.oxygen),
            body_temperature_k: f32::from(legacy.stats.body_temperature),
            radiation_sv: f32::from(legacy.stats.radiation),
        },
        body: PlayerBodyRecord {
            head: PlayerBodyPartRecord::new(
                f32::from(legacy.body.head.health),
                legacy.body.head.material,
            ),
            torso: PlayerBodyPartRecord::new(
                f32::from(legacy.body.torso.health),
                legacy.body.torso.material,
            ),
            left_arm: PlayerBodyPartRecord::new(
                f32::from(legacy.body.left_arm.health),
                legacy.body.left_arm.material,
            ),
            right_arm: PlayerBodyPartRecord::new(
                f32::from(legacy.body.right_arm.health),
                legacy.body.right_arm.material,
            ),
            left_leg: PlayerBodyPartRecord::new(
                f32::from(legacy.body.left_leg.health),
                legacy.body.left_leg.material,
            ),
            right_leg: PlayerBodyPartRecord::new(
                f32::from(legacy.body.right_leg.health),
                legacy.body.right_leg.material,
            ),
        },
        blueprints: Vec::new(),
        tech_unlocked: Vec::new(),
        achievements: legacy.achievements,
    };
    bitcode::encode(&upgraded)
}

fn migrate_v1_players(write: &WriteTransaction) -> Result<(), StorageError> {
    let mut migrated_players: Vec<(PlayerPubkey, Vec<u8>)> = Vec::new();
    let has_legacy_player = match write.open_table(LEGACY_PLAYER_TABLE) {
        Ok(table) => {
            for entry in table.iter()? {
                let (key, value) = entry?;
                let pubkey = legacy_player_pubkey(key.value());
                migrated_players.push((pubkey, upgrade_v1_player_bytes(value.value())));
            }
            true
        }
        Err(TableError::TableDoesNotExist(_)) => false,
        Err(err) => return Err(err.into()),
    };
    if has_legacy_player {
        let _ = write.delete_table(LEGACY_PLAYER_TABLE)?;
    }
    let mut table = write.open_table(PLAYER_TABLE)?;
    for (pubkey, bytes) in migrated_players {
        table.insert(pubkey, bytes.as_slice())?;
    }
    Ok(())
}

fn migrate_v1_chat(write: &WriteTransaction) -> Result<u64, StorageError> {
    let mut migrated_chat: Vec<Vec<u8>> = Vec::new();
    let mut existing_chat_keys: Vec<u64> = Vec::new();
    let mut chat = write.open_table(CHAT_TABLE)?;
    for entry in chat.iter()? {
        let (key, value) = entry?;
        existing_chat_keys.push(key.value());
        let raw = value.value();
        if let Ok(legacy) = bitcode::decode::<LegacyV1ChatRecord>(raw) {
            let upgraded = ChatRecord {
                unix_ms: legacy.timestamp_millis,
                sender_pubkey: [0u8; PLAYER_PUBKEY_LEN],
                sender_name: legacy.sender,
                content: legacy.content,
            };
            migrated_chat.push(bitcode::encode(&upgraded));
        } else {
            migrated_chat.push(raw.to_vec());
        }
    }
    for key in existing_chat_keys {
        chat.remove(key)?;
    }
    for (seq, bytes) in migrated_chat.iter().enumerate() {
        let seq_u64 = u64::try_from(seq).map_err(|_| SchemaError::MigrationFailed {
            from: 1,
            to: 2,
            reason: "chat count overflowed u64".to_owned(),
        })?;
        chat.insert(seq_u64, bytes.as_slice())?;
    }
    u64::try_from(migrated_chat.len()).map_err(|_| {
        SchemaError::MigrationFailed {
            from: 1,
            to: 2,
            reason: "chat sequence overflowed u64".to_owned(),
        }
        .into()
    })
}

fn migrate_v1_chunks(write: &WriteTransaction) -> Result<(), StorageError> {
    let mut chunk_table = write.open_table(CHUNK_TABLE)?;
    let mut rekeyed: Vec<([u8; CHUNK_KEY_LEN], [u8; CHUNK_KEY_LEN], Vec<u8>)> = Vec::new();
    for entry in chunk_table.iter()? {
        let (key, value) = entry?;
        let old_key = key.value();
        let coord = ChunkCoord {
            x: i32::from_be_bytes([old_key[0], old_key[1], old_key[2], old_key[3]]),
            y: i32::from_be_bytes([old_key[4], old_key[5], old_key[6], old_key[7]]),
            z: i32::from_be_bytes([old_key[8], old_key[9], old_key[10], old_key[11]]),
        };
        let new_key = chunk_coord_key(coord);
        rekeyed.push((old_key, new_key, value.value().to_vec()));
    }
    for (old_key, _, _) in &rekeyed {
        chunk_table.remove(*old_key)?;
    }
    for (_, new_key, bytes) in rekeyed {
        chunk_table.insert(new_key, bytes.as_slice())?;
    }
    Ok(())
}

/// Migrates a v2 database into v3 inside a single `redb` write transaction:
/// upgrades any legacy raw `CHUNK_TABLE` entries into RLE + `zstd` compressed chunk bundles
/// and bumps `META_TABLE["schema_version"]` to `3`.
///
/// # Errors
/// Returns [`StorageError`] if any chunk payload is invalid or committing fails.
pub fn migrate_v2_to_v3(db: &Database) -> Result<(), StorageError> {
    let write = db.begin_write()?;
    ensure_all_tables(&write)?;
    ensure_meta_defaults(&write)?;

    {
        let mut chunk_table = write.open_table(CHUNK_TABLE)?;
        let mut upgrades: Vec<([u8; CHUNK_KEY_LEN], Vec<u8>)> = Vec::new();
        for entry in chunk_table.iter()? {
            let (key, value) = entry?;
            let raw = value.value();
            if let Ok(legacy) = bitcode::decode::<LegacyRawChunkRecord>(raw) {
                if legacy.materials.len() != CHUNK_VOLUME {
                    return Err(SchemaError::MigrationFailed {
                        from: 2,
                        to: 3,
                        reason: format!(
                            "legacy chunk {:?} material len {} != {CHUNK_VOLUME}",
                            legacy.coord,
                            legacy.materials.len()
                        ),
                    }
                    .into());
                }
                let material: Box<[MaterialId; CHUNK_VOLUME]> = legacy
                    .materials
                    .into_boxed_slice()
                    .try_into()
                    .map_err(|_| SchemaError::MigrationFailed {
                        from: 2,
                        to: 3,
                        reason: "failed to convert legacy chunk material box".to_owned(),
                    })?;
                let chunk = ChunkData::from_parts(legacy.coord, material, None);
                let bundle = encode_chunk_bundle(&chunk, None)?;
                upgrades.push((key.value(), bundle.compressed_chunk));
            }
        }
        for (key, compressed) in upgrades {
            chunk_table.insert(key, compressed.as_slice())?;
        }
    }

    {
        let mut meta = write.open_table(META_TABLE)?;
        meta.insert(META_SCHEMA_VERSION, 3u64.to_le_bytes().as_slice())?;
    }
    write.commit()?;
    Ok(())
}

/// Add motion to the existing checkpoint without rewriting any chunks.
/// V3 worlds have no airborne shapes.
///
/// # Errors
/// Returns an error if the schema transaction fails.
pub fn migrate_v3_to_v4(db: &Database) -> Result<(), StorageError> {
    let write = db.begin_write()?;
    ensure_all_tables(&write)?;
    ensure_meta_defaults(&write)?;
    write
        .open_table(META_TABLE)?
        .insert(META_SCHEMA_VERSION, 4u64.to_le_bytes().as_slice())?;
    write.commit()?;
    Ok(())
}

fn migrate_legacy_pos_table(
    write: &WriteTransaction,
    legacy_def: TableDefinition<'_, [u8; LEGACY_WORLD_POS_KEY_LEN], &[u8]>,
    new_def: TableDefinition<'_, [u8; WORLD_POS_KEY_LEN], &[u8]>,
) -> Result<(), StorageError> {
    let mut entries: Vec<([u8; WORLD_POS_KEY_LEN], Vec<u8>)> = Vec::new();
    let existed = match write.open_table(legacy_def) {
        Ok(table) => {
            for entry in table.iter()? {
                let (key, value) = entry?;
                let pos = decode_legacy_world_pos_v1(key.value())?;
                entries.push((world_pos_key(pos), value.value().to_vec()));
            }
            true
        }
        Err(TableError::TableDoesNotExist(_)) => false,
        Err(err) => return Err(err.into()),
    };
    if existed {
        let _ = write.delete_table(legacy_def)?;
    }
    let mut table = write.open_table(new_def)?;
    for (key, value) in entries {
        table.insert(key, value.as_slice())?;
    }
    Ok(())
}

fn ensure_meta_defaults(write: &WriteTransaction) -> Result<(), StorageError> {
    let mut meta = write.open_table(META_TABLE)?;
    for key in [
        META_WORLD_TICK,
        META_LAST_FALLING_ID,
        META_NEXT_CHAT_SEQ,
        META_NEXT_EVENT_SEQ,
        META_CHECKPOINT_EVENT_SEQ,
    ] {
        if meta.get(key)?.is_none() {
            meta.insert(key, 0u64.to_le_bytes().as_slice())?;
        }
    }
    Ok(())
}

/// Reads a `u64` counter from `META_TABLE`, returning `0` if not present.
pub(crate) fn read_meta_u64(
    table: &impl ReadableTable<&'static str, &'static [u8]>,
    key: &'static str,
) -> Result<u64, StorageError> {
    let Some(value) = table.get(key)? else {
        return Ok(0);
    };
    let bytes = value.value();
    let arr: [u8; 8] = bytes.try_into().map_err(|_| SchemaError::CorruptMeta {
        key: key.to_owned(),
        reason: format!("expected 8 bytes, got {}", bytes.len()),
    })?;
    Ok(u64::from_le_bytes(arr))
}
