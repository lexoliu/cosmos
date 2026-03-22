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

#[cfg(test)]
mod tests {
    use cosmos_core::coord::ChunkCoord;

    use super::{ChatRecord, ChunkRecord, ScriptKey, ScriptRecord};

    #[test]
    fn records_round_trip_with_bitcode() {
        let chunk = ChunkRecord {
            coord: ChunkCoord { x: 1, y: 2, z: 3 },
            compressed_chunk: vec![1, 2, 3],
        };
        let script = ScriptRecord {
            source_code: b"print('hi')".to_vec(),
            wasm_bytes: vec![0, 97, 115, 109],
        };
        let chat = ChatRecord {
            timestamp_millis: 42,
            sender: "lexoliu".to_owned(),
            content: "hello".to_owned(),
        };
        let key = ScriptKey {
            pos: cosmos_core::coord::WorldPos { x: 4, y: 5, z: 6 },
        };

        let chunk_bytes = bitcode::encode(&chunk);
        let script_bytes = bitcode::encode(&script);
        let chat_bytes = bitcode::encode(&chat);
        let key_bytes = bitcode::encode(&key);

        assert_eq!(bitcode::decode::<ChunkRecord>(&chunk_bytes).expect("decode chunk"), chunk);
        assert_eq!(bitcode::decode::<ScriptRecord>(&script_bytes).expect("decode script"), script);
        assert_eq!(bitcode::decode::<ChatRecord>(&chat_bytes).expect("decode chat"), chat);
        assert_eq!(bitcode::decode::<ScriptKey>(&key_bytes).expect("decode key"), key);
    }
}
