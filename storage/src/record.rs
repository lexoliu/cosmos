use bitcode::{Decode, Encode};
use cosmos_core::coord::{ChunkCoord, WorldPos};

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ChunkRecord {
    pub coord: ChunkCoord,
    pub compressed_chunk: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ScriptRecord {
    pub source_code: Vec<u8>,
    pub wasm_bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ChatRecord {
    pub timestamp_millis: u64,
    pub sender: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ScriptKey {
    pub pos: WorldPos,
}
