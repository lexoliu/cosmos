use bitcode::{Decode, Encode};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Encode, Decode)]
pub enum StreamClass {
    ReliableOrdered,
    ReliableUnordered,
    Unreliable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Encode, Decode)]
pub enum StreamChannel {
    Chat,
    VoxelOps,
    Scripts,
    Achievements,
    ChunkData,
    EntityState,
    Voice,
}

impl StreamChannel {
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

    #[must_use]
    pub const fn stream_index(self) -> u8 {
        match self.class() {
            StreamClass::ReliableOrdered => 0,
            StreamClass::ReliableUnordered => 1,
            StreamClass::Unreliable => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Encode, Decode)]
pub struct StreamRoute {
    pub channel: StreamChannel,
    pub stream_index: u8,
}

impl StreamRoute {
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
