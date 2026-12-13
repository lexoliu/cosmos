//! Logical QUIC stream classes, channels, and stream routing metadata.

use bitcode::{Decode, Encode};

/// Delivery guarantee class mapped onto native Quinn QUIC primitives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Encode, Decode)]
pub enum StreamClass {
    /// Reliable ordered Stream 0 bidirectional control/events stream.
    ReliableOrdered,
    /// Reliable per-chunk unidirectional QUIC streams (unordered across chunks).
    ReliableUnordered,
    /// Unreliable RFC 9221 QUIC Datagrams (zero head-of-line blocking).
    Unreliable,
}

/// Logical application channel mapped to a [`StreamClass`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Encode, Decode)]
pub enum StreamChannel {
    /// Handshake, chat, roster, errors, and 1 Hz `TimeSync` (Stream 0).
    Chat,
    /// Authoritative voxel mutations and creature spawn/death events (Stream 0).
    VoxelOps,
    /// Processor script commands and output (Stream 0).
    Scripts,
    /// Achievement unlock notifications (Stream 0).
    Achievements,
    /// Distance-prioritized RLE+LZ4 chunk snapshots (per-chunk unidirectional QUIC streams).
    ChunkData,
    /// High-rate player/creature motion updates (RFC 9221 QUIC Datagrams).
    EntityState,
    /// 20 ms Opus proximity voice packets (RFC 9221 QUIC Datagrams).
    Voice,
}

impl StreamChannel {
    /// Returns the native QUIC delivery class for this channel.
    #[must_use]
    pub const fn class(self) -> StreamClass {
        match self {
            Self::Chat | Self::VoxelOps | Self::Scripts | Self::Achievements => {
                StreamClass::ReliableOrdered
            }
            Self::ChunkData => StreamClass::ReliableUnordered,
            Self::EntityState | Self::Voice => StreamClass::Unreliable,
        }
    }

    /// Returns the numeric transport class index (`0` = Stream 0, `1` = chunk uni-stream, `2` = RFC 9221 Datagram).
    #[must_use]
    pub const fn stream_index(self) -> u8 {
        match self.class() {
            StreamClass::ReliableOrdered => 0,
            StreamClass::ReliableUnordered => 1,
            StreamClass::Unreliable => 2,
        }
    }
}

/// Pairing of a logical [`StreamChannel`] with its numeric transport class index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Encode, Decode)]
pub struct StreamRoute {
    /// Logical channel.
    pub channel: StreamChannel,
    /// Transport class index (`0`, `1`, or `2`).
    pub stream_index: u8,
}

impl StreamRoute {
    /// Builds a [`StreamRoute`] for `channel`.
    #[must_use]
    pub const fn for_channel(channel: StreamChannel) -> Self {
        Self {
            channel,
            stream_index: channel.stream_index(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{StreamChannel, StreamClass, StreamRoute};

    #[test]
    fn stream_classes_match_expected_channels() {
        assert_eq!(StreamChannel::Chat.class(), StreamClass::ReliableOrdered);
        assert_eq!(
            StreamChannel::ChunkData.class(),
            StreamClass::ReliableUnordered
        );
        assert_eq!(StreamChannel::Voice.class(), StreamClass::Unreliable);
    }

    #[test]
    fn route_uses_channel_stream_index() {
        let route = StreamRoute::for_channel(StreamChannel::Scripts);
        assert_eq!(route.stream_index, 0);
        assert_eq!(route.channel, StreamChannel::Scripts);
    }
}
