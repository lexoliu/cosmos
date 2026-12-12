pub mod frame;
pub mod packet;
pub mod types;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PacketKind {
    Client,
    Server,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChunkSnapshotField {
    Material,
    FluidType,
    FluidLevel,
    Temperature,
    Pressure,
}

#[derive(Debug, thiserror::Error)]
pub enum ProtocolError {
    #[error("decompress chunk packet: {0}")]
    ChunkDecompress(#[from] lz4_flex::block::DecompressError),
    #[error("decode {kind:?} packet: {message}")]
    PacketDecode { kind: PacketKind, message: String },
    #[error("decode chunk snapshot: {0}")]
    ChunkSnapshotDecode(String),
    #[error("chunk snapshot field {field:?} length mismatch: expected {expected}, got {actual}")]
    ChunkSnapshotLenMismatch {
        field: ChunkSnapshotField,
        expected: usize,
        actual: usize,
    },
}

impl ProtocolError {
    #[must_use]
    pub fn packet_decode(kind: PacketKind, message: impl ToString) -> Self {
        Self::PacketDecode {
            kind,
            message: message.to_string(),
        }
    }

    #[must_use]
    pub const fn chunk_snapshot_len(
        field: ChunkSnapshotField,
        expected: usize,
        actual: usize,
    ) -> Self {
        Self::ChunkSnapshotLenMismatch {
            field,
            expected,
            actual,
        }
    }
}

pub use frame::ServerFrame;
pub use packet::{ClientPacket, RoutedPacket, ServerPacket};
pub use types::{
    AUTH_CHALLENGE_BYTES, AuthIdentity, AuthRequest, ChunkDataPacket, CreatureDeath, CreatureSpawn,
    CreatureUpdate, PlayerId, PlayerPresence, ScriptData, ScriptId, SessionId, SubscribeRegion,
    Tick, Vec3Wire, VoxelChange,
};
