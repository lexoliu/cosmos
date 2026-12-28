//! `redb`-backed persistence, schema migrations, RLE+`zstd` chunk compression, and WAL crash recovery.

/// Bounded RLE + `zstd` chunk bundle encoder and decoder.
pub mod codec;
/// Typed storage, schema, and codec error types.
pub mod error;
/// Async bounded-channel command facade for [`StorageWorker`].
pub mod facade;
/// `META_TABLE` schema validation and sequential versioned migrations.
pub mod migrations;
/// Bitcode-serializable storage records, coordinate keys, and `WorldEvent` WAL types.
pub mod record;
/// `spawn_blocking` storage worker actor, database handle, and crash recovery replay.
pub mod worker;

pub use codec::{
    DecodedChunkBundle, MAX_DECOMPRESSED_CHUNK_BYTES, ZSTD_COMPRESSION_LEVEL, decode_chunk_bundle,
    encode_chunk_bundle, encode_packed_chunk, rle_decode_u8, rle_decode_u16, rle_encode_u8,
    rle_encode_u16,
};
pub use cosmos_voxel::block_entity::{
    BlockEntity, ChunkBlockEntities, ChunkBlockEntitiesRecord, CompositeBlockEntity,
    MachineState as BlockEntityMachineState, MarketOrder, MarketOrderKind, MarketTerminalState,
    MechanicalKind as BlockEntityMechanicalKind, MechanicalState as BlockEntityMechanicalState,
    ScriptDiskPage, ScriptState,
};
pub use error::{CodecError, SchemaError, StorageError};
pub use facade::{DirtyChunk, PersistenceBatch, StorageCommand, StorageFacade, StorageQueueClosed};
pub use migrations::{
    CURRENT_SCHEMA_VERSION, legacy_player_pubkey, migrate_in_place, migrate_v1_to_v2,
    migrate_v2_to_v3, migrate_v3_to_v4,
};
pub use record::{
    CHUNK_KEY_LEN, ChatRecord, ChunkAgriRecord, ChunkRecord, CreatureNeedsRecord, CreatureRecord,
    CropStateRecord, MachineRecord, PLAYER_PUBKEY_LEN, PlayerAchievementRecord,
    PlayerBodyPartRecord, PlayerBodyRecord, PlayerEquipmentRecord, PlayerPubkey, PlayerRecord,
    PlayerStatsRecord, ScriptDiskPageRecord, ScriptKey, ScriptRecord, SoilStateRecord,
    WORLD_POS_KEY_LEN, WorldEvent, WorldEventKind, chunk_coord_from_key, chunk_coord_key,
    voxel_from_si, world_blake3_hash, world_pos_from_key, world_pos_key,
};
pub use worker::{
    DEFAULT_CHAT_HISTORY_LIMIT, RecoveredWorld, StorageBatchPolicy, StorageDatabase, StorageWorker,
};
