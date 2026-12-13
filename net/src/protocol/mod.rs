//! Wire protocol definitions, RLE+LZ4 chunk encoding, bounded framing, and packet routing.

pub mod frame;
pub mod framing;
pub mod packet;
pub mod rle;
pub mod types;

use crate::transport::StreamChannel;

/// Direction of a decoded protocol packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PacketKind {
    /// Client-to-server control or action packet.
    Client,
    /// Server-to-client control or state packet.
    Server,
    /// Unreliable RFC 9221 QUIC Datagram packet.
    Datagram,
    /// Dedicated unidirectional chunk stream payload.
    Chunk,
}

/// Voxel array field within a serialized chunk snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChunkSnapshotField {
    /// Primary voxel material IDs.
    Material,
    /// Per-voxel fluid material IDs.
    FluidType,
    /// Per-voxel fluid fill levels (`0..=255`).
    FluidLevel,
    /// Fixed-point voxel temperatures.
    Temperature,
    /// Fixed-point voxel pressures.
    Pressure,
}

/// Errors encountered while encoding, decoding, or validating wire protocol messages.
#[derive(Debug, thiserror::Error)]
pub enum ProtocolError {
    /// `lz4_flex` decompression failed.
    #[error("decompress chunk packet: {0}")]
    ChunkDecompress(#[from] lz4_flex::block::DecompressError),
    /// Declared uncompressed size in a chunk LZ4 header exceeds the safety cap.
    #[error("chunk uncompressed size {declared} bytes exceeds limit {max} bytes")]
    DecompressedSizeExceeded {
        /// Untrusted uncompressed size declared by the LZ4 prefix.
        declared: usize,
        /// Configured maximum uncompressed size.
        max: usize,
    },
    /// Run-length encoded voxel array was malformed or overflowed expected length.
    #[error("decode RLE chunk field: {0}")]
    InvalidRleStream(String),
    /// `bitcode` packet decoding failed.
    #[error("decode {kind:?} packet: {message}")]
    PacketDecode {
        /// Which packet family failed decoding.
        kind: PacketKind,
        /// Underlying decoder diagnostic.
        message: String,
    },
    /// Chunk snapshot payload failed `bitcode` decoding.
    #[error("decode chunk snapshot: {0}")]
    ChunkSnapshotDecode(String),
    /// A decoded chunk array had the wrong voxel count.
    #[error("chunk snapshot field {field:?} length mismatch: expected {expected}, got {actual}")]
    ChunkSnapshotLenMismatch {
        /// Which voxel array had an unexpected length.
        field: ChunkSnapshotField,
        /// Expected number of voxels (`CHUNK_VOLUME`).
        expected: usize,
        /// Actual decoded element count.
        actual: usize,
    },
    /// An Opus voice frame exceeded the maximum datagram voice payload bound.
    #[error("voice frame length {len} bytes exceeds maximum {max} bytes")]
    VoiceFrameTooLarge {
        /// Actual Opus payload length.
        len: usize,
        /// Maximum allowed Opus payload length.
        max: usize,
    },
    /// A floating-point wire field contained `NaN` or infinity.
    #[error("wire field '{field}' must be finite")]
    NonFiniteFloat {
        /// Name of the invalid floating-point field.
        field: &'static str,
    },
    /// Attempted to coalesce a chunk or unreliable packet onto Stream 0 `ControlFrame`.
    #[error("channel {channel:?} cannot be sent on reliable ordered ControlFrame")]
    InvalidChannelForControlFrame {
        /// Disallowed channel.
        channel: StreamChannel,
    },
}

impl ProtocolError {
    /// Constructs a [`ProtocolError::PacketDecode`] error.
    #[must_use]
    pub fn packet_decode(kind: PacketKind, message: impl std::fmt::Display) -> Self {
        Self::PacketDecode {
            kind,
            message: message.to_string(),
        }
    }

    /// Constructs a [`ProtocolError::ChunkSnapshotLenMismatch`] error.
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

pub use frame::{ControlFrame, ServerFrame};
pub use framing::{
    FramingError, MAX_CHUNK_UNCOMPRESSED_BYTES, MAX_DATAGRAM_BYTES, MAX_PREAUTH_FRAME_BYTES,
    MAX_STREAM_FRAME_BYTES, MAX_VOICE_FRAME_BYTES, read_bounded_frame, read_control_frame,
    read_postauth_client_packet, read_preauth_client_packet, read_quic_frame, read_server_frame,
    recv_chunk_uni_stream, recv_datagram, send_chunk_uni_stream, send_datagram,
    validate_frame_header, write_bounded_frame, write_client_packet, write_control_frame,
    write_quic_frame, write_server_frame,
};
pub use packet::{ClientPacket, DatagramPacket, RoutedPacket, ServerPacket};
pub use rle::{rle_decode_u8, rle_decode_u16, rle_encode_u8, rle_encode_u16};
pub use types::{
    AUTH_CHALLENGE_BYTES, AuthError, AuthIdentity, AuthRequest, AuthTimestampPolicy,
    ChunkDataPacket, CreatureDeath, CreatureSpawn, CreatureUpdate, DEFAULT_AUTH_TIMESTAMP_SKEW_MS,
    PlayerId, PlayerPresence, PlayerPublicKey, PublicKeyParseError, ScriptData, ScriptId,
    SessionId, SignatureBytes, SubscribeRegion, Tick, TimeSync, Vec3Wire, VoxelChange,
};
