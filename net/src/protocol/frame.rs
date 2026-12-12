use bitcode::{Decode, Encode};
use serde::{Deserialize, Serialize};

use crate::protocol::{ProtocolError, RoutedPacket, ServerPacket, Tick};
use crate::transport::StreamChannel;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct ServerFrame {
    pub tick: Tick,
    pub chat: Vec<ServerPacket>,
    pub voxel_ops: Vec<ServerPacket>,
    pub scripts: Vec<ServerPacket>,
    pub achievements: Vec<ServerPacket>,
    pub chunk_data: Vec<ServerPacket>,
    pub entity_state: Vec<ServerPacket>,
    pub voice: Vec<ServerPacket>,
}

impl ServerFrame {
    #[must_use]
    pub fn from_routed_packets(
        tick: Tick,
        packets: impl IntoIterator<Item = RoutedPacket<ServerPacket>>,
    ) -> Self {
        let mut frame = Self {
            tick,
            ..Self::default()
        };
        for routed in packets {
            match routed.route.channel {
                StreamChannel::Chat => frame.chat.push(routed.packet),
                StreamChannel::VoxelOps => frame.voxel_ops.push(routed.packet),
                StreamChannel::Scripts => frame.scripts.push(routed.packet),
                StreamChannel::Achievements => frame.achievements.push(routed.packet),
                StreamChannel::ChunkData => frame.chunk_data.push(routed.packet),
                StreamChannel::EntityState => frame.entity_state.push(routed.packet),
                StreamChannel::Voice => frame.voice.push(routed.packet),
            }
        }
        frame
    }

    #[must_use]
    pub fn into_routed_packets(self) -> Vec<RoutedPacket<ServerPacket>> {
        let mut packets = Vec::new();
        packets.extend(self.chat.into_iter().map(ServerPacket::into_routed));
        packets.extend(self.voxel_ops.into_iter().map(ServerPacket::into_routed));
        packets.extend(self.scripts.into_iter().map(ServerPacket::into_routed));
        packets.extend(self.achievements.into_iter().map(ServerPacket::into_routed));
        packets.extend(self.chunk_data.into_iter().map(ServerPacket::into_routed));
        packets.extend(self.entity_state.into_iter().map(ServerPacket::into_routed));
        packets.extend(self.voice.into_iter().map(ServerPacket::into_routed));
        packets
    }

    #[must_use]
    pub fn packet_count(&self) -> usize {
        self.chat.len()
            + self.voxel_ops.len()
            + self.scripts.len()
            + self.achievements.len()
            + self.chunk_data.len()
            + self.entity_state.len()
            + self.voice.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.packet_count() == 0
    }

    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        bitcode::encode(self)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        bitcode::decode(bytes).map_err(|error| {
            ProtocolError::packet_decode(crate::protocol::PacketKind::Server, error)
        })
    }
}

impl Default for ServerFrame {
    fn default() -> Self {
        Self {
            tick: Tick(0),
            chat: Vec::new(),
            voxel_ops: Vec::new(),
            scripts: Vec::new(),
            achievements: Vec::new(),
            chunk_data: Vec::new(),
            entity_state: Vec::new(),
            voice: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        PlayerId, RoutedPacket, ServerFrame, ServerPacket, StreamChannel, Tick, Vec3Wire,
        VoxelChange,
    };
    use cosmos_core::coord::WorldPos;

    #[test]
    fn server_frame_groups_packets_by_stream_channel() {
        let frame = ServerFrame::from_routed_packets(
            Tick(7),
            [
                ServerPacket::welcome(1).into_routed(),
                ServerPacket::VoxelChange(VoxelChange {
                    pos: WorldPos { x: 1, y: 2, z: 3 },
                    material: 9,
                })
                .into_routed(),
                ServerPacket::EntityUpdate {
                    player: PlayerId(4),
                    position: Vec3Wire::new(1.0, 2.0, 3.0),
                }
                .into_routed(),
            ],
        );

        assert_eq!(frame.tick, Tick(7));
        assert_eq!(frame.chat.len(), 1);
        assert_eq!(frame.voxel_ops.len(), 1);
        assert_eq!(frame.entity_state.len(), 1);
        assert_eq!(frame.packet_count(), 3);
        let routed = frame.into_routed_packets();
        assert_eq!(routed.len(), 3);
        assert_eq!(routed[0].route.channel, StreamChannel::Chat);
        assert_eq!(routed[1].route.channel, StreamChannel::VoxelOps);
        assert_eq!(routed[2].route.channel, StreamChannel::EntityState);
    }

    #[test]
    fn server_frame_round_trips_through_bitcode() {
        let frame = ServerFrame::from_routed_packets(
            Tick(11),
            [RoutedPacket {
                route: crate::transport::StreamRoute::for_channel(StreamChannel::Chat),
                packet: ServerPacket::welcome(5),
            }],
        );

        let encoded = frame.encode();
        let decoded = ServerFrame::decode(&encoded).expect("decode server frame");

        assert_eq!(decoded, frame);
    }
}
