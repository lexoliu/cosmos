//! Chunk storage, recycling memory pool, sparse block entities, 512-bit L1
//! dirty masks, and authoritative [`VoxelWorld`] indexing.

pub mod block_entity;
pub mod chunk;
pub mod dirty;
pub mod pool;
pub mod world;

pub use block_entity::{
    BlockEntity, BlockEntityCodecError, ChunkBlockEntities, ChunkBlockEntitiesRecord,
    CompositeBlockEntity, MachineState, MarketOrder, MarketOrderKind, MarketTerminalState,
    MechanicalKind, MechanicalState, ScriptDiskPage, ScriptState, decode_block_entities,
    encode_block_entities,
};
pub use chunk::{
    ChunkData, ChunkExtData, DEFAULT_PRESSURE_PASCAL, DEFAULT_PRESSURE_RAW,
    DEFAULT_TEMPERATURE_KELVIN, DEFAULT_TEMPERATURE_RAW,
};
pub use dirty::{
    L1_DIRTY_ALL, L1_DIRTY_EMPTY, L1_LEAVES_PER_ROOT, L1_ROOT_CHILDREN, L1_TOTAL_SUBBLOCKS,
    L1DirtyMask, l1_clear_dirty, l1_count_dirty, l1_is_dirty, l1_is_empty, l1_iter_dirty_indices,
    l1_leaf_index, l1_merge, l1_root_index, l1_set_dirty,
};
pub use pool::{
    ChunkPool, ChunkPoolStats, DEFAULT_CHUNK_POOL_CAPACITY, DEFAULT_SHRINK_DELAY_SAMPLES,
    DEFAULT_VIEW_RADIUS_CHUNKS, alloc_zeroed_material_buffer, sphere_chunk_capacity,
};
pub use world::{ChunkPersistenceSink, EvictOutcome, EvictionReport, VoxelWorld};
