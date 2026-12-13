//! Tick frame coalescing for Stream 0 (`ControlFrame`) and legacy `ServerFrame` compatibility.

use bitcode::{Decode, Encode};
use serde::{Deserialize, Serialize};

use crate::protocol::{PacketKind, ProtocolError, RoutedPacket, ServerPacket, Tick, TimeSync};
use crate::transport::{StreamChannel, StreamClass};

/// Reliable ordered Stream 0 frame coalescing all control and event packets for one server tick.
///
/// Chunk payloads and unreliable real-time datagrams (entity updates, voice) are strictly excluded
/// so large chunk transfers or packet bursts never head-of-line block Stream 0 or voice/motion.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, Encode, Decode)]
pub struct ControlFrame {
    /// Authoritative server tick.
    pub tick: Tick,
    /// Optional 1 Hz clock synchronization timestamp included on this tick.
    pub time_sync: Option<TimeSync>,
    /// Reliable ordered control/event packets coalesced for this tick.
    pub packets: Vec<ServerPacket>,
}

impl ControlFrame {
    /// Creates an empty [`ControlFrame`] for `tick`.
    #[must_use]
    pub const fn new(tick: Tick) -> Self {
        Self {
            tick,
            time_sync: None,
            packets: Vec::new(),
        }
    }

    /// Attaches a 1 Hz [`TimeSync`] payload to this control frame.
    pub const fn set_time_sync(&mut self, sync: TimeSync) {
        self.time_sync = Some(sync);
    }

    /// Pushes a reliable ordered packet onto Stream 0, rejecting chunk and unreliable channels.
    ///
    /// # Errors
    /// Returns [`ProtocolError::InvalidChannelForControlFrame`] for non-reliable-ordered packets.
    pub fn push_reliable(&mut self, packet: ServerPacket) -> Result<(), ProtocolError> {
        let channel = packet.route().channel;
        if channel.class() != StreamClass::ReliableOrdered {
            return Err(ProtocolError::InvalidChannelForControlFrame { channel });
        }
        if let ServerPacket::TimeSync {
            server_tick,
            server_unix_ms,
        } = packet
        {
            self.time_sync = Some(TimeSync {
                server_tick,
                server_unix_ms,
            });
            return Ok(());
        }
        self.packets.push(packet);
        Ok(())
    }

    /// Coalesces only reliable ordered packets from an iterator, failing if any non-reliable
    /// packet is supplied.
    ///
    /// # Errors
    /// Returns [`ProtocolError::InvalidChannelForControlFrame`] for non-reliable-ordered packets.
    pub fn try_from_reliable(
        tick: Tick,
        packets: impl IntoIterator<Item = ServerPacket>,
    ) -> Result<Self, ProtocolError> {
        let mut frame = Self::new(tick);
        for packet in packets {
            frame.push_reliable(packet)?;
        }
        Ok(frame)
    }

    /// Returns `true` when the control frame carries neither `time_sync` nor reliable packets.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.time_sync.is_none() && self.packets.is_empty()
    }

    /// Returns the total number of logical messages in this control frame.
    #[must_use]
    pub fn packet_count(&self) -> usize {
        self.packets.len() + usize::from(self.time_sync.is_some())
    }

    /// Encodes this [`ControlFrame`] with `bitcode`.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        bitcode::encode(self)
    }

    /// Decodes a [`ControlFrame`] from `bitcode` bytes and verifies channel purity.
    ///
    /// # Errors
    /// Returns [`ProtocolError`] if `bitcode` decoding fails or a disallowed channel is present.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let frame: Self = bitcode::decode(bytes)
            .map_err(|error| ProtocolError::packet_decode(PacketKind::Server, error))?;
        for packet in &frame.packets {
            let channel = packet.route().channel;
            if channel.class() != StreamClass::ReliableOrdered {
                return Err(ProtocolError::InvalidChannelForControlFrame { channel });
            }
        }
        Ok(frame)
    }
}

/// Multi-bucket server frame grouping packets by [`StreamChannel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct ServerFrame {
    /// Authoritative server tick.
    pub tick: Tick,
    /// Chat, auth, handshake, and time-sync packets.
    pub chat: Vec<ServerPacket>,
    /// Authoritative voxel and creature lifecycle events.
    pub voxel_ops: Vec<ServerPacket>,
    /// Processor script responses and output.
    pub scripts: Vec<ServerPacket>,
    /// Achievement unlock notifications.
    pub achievements: Vec<ServerPacket>,
    /// Compressed chunk payloads.
    pub chunk_data: Vec<ServerPacket>,
    /// High-rate entity and creature motion updates.
    pub entity_state: Vec<ServerPacket>,
    /// Spatial Opus voice frames.
    pub voice: Vec<ServerPacket>,
}

impl ServerFrame {
    /// Groups routed packets into channel buckets for `tick`.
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

    /// Flattens channel buckets back into routed packets.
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

    /// Extracts only the reliable ordered Stream 0 packets into a coalesced [`ControlFrame`].
    #[must_use]
    pub fn to_control_frame(&self) -> ControlFrame {
        let mut control = ControlFrame::new(self.tick);
        for packet in self
            .chat
            .iter()
            .chain(&self.voxel_ops)
            .chain(&self.scripts)
            .chain(&self.achievements)
        {
            let _ = control.push_reliable(packet.clone());
        }
        control
    }

    /// Returns total packet count across all channel buckets.
    #[must_use]
    pub const fn packet_count(&self) -> usize {
        self.chat.len()
            + self.voxel_ops.len()
            + self.scripts.len()
            + self.achievements.len()
            + self.chunk_data.len()
            + self.entity_state.len()
            + self.voice.len()
    }

    /// Returns `true` when all channel buckets are empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.packet_count() == 0
    }

    /// Encodes this [`ServerFrame`] with `bitcode`.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        bitcode::encode(self)
    }

    /// Decodes a [`ServerFrame`] from `bitcode` bytes.
    ///
    /// # Errors
    /// Returns [`ProtocolError::PacketDecode`] if `bitcode` decoding fails.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        bitcode::decode(bytes)
            .map_err(|error| ProtocolError::packet_decode(PacketKind::Server, error))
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
    use cosmos_core::coord::{ChunkCoord, WorldPos};

    use crate::protocol::{ChunkDataPacket, ControlFrame, ProtocolError, TimeSync};
    use crate::{
        PlayerId, RoutedPacket, ServerFrame, ServerPacket, StreamChannel, Tick, Vec3Wire,
        VoxelChange,
    };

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
    fn control_frame_coalesces_reliable_events_and_rejects_chunks_and_datagrams() {
        let mut control = ControlFrame::new(Tick(20));
        control
            .push_reliable(ServerPacket::VoxelChange(VoxelChange {
                pos: WorldPos { x: 0, y: 1, z: 2 },
                material: 4,
            }))
            .expect("reliable voxel op allowed");
        control
            .push_reliable(ServerPacket::time_sync(TimeSync {
                server_tick: 20,
                server_unix_ms: 1_700_000_000_000,
            }))
            .expect("time sync allowed");

        let chunk_err = control
            .push_reliable(ServerPacket::ChunkData(ChunkDataPacket::from_uncompressed(
                ChunkCoord { x: 0, y: 0, z: 0 },
                b"chunk",
            )))
            .expect_err("chunk data must not enter Stream 0 ControlFrame");
        assert!(matches!(
            chunk_err,
            ProtocolError::InvalidChannelForControlFrame {
                channel: StreamChannel::ChunkData
            }
        ));

        let voice_err = control
            .push_reliable(ServerPacket::VoiceFrame {
                sender: PlayerId(1),
                opus_data: vec![1, 2, 3],
                position: Vec3Wire::ZERO,
            })
            .expect_err("voice must not enter Stream 0 ControlFrame");
        assert!(matches!(
            voice_err,
            ProtocolError::InvalidChannelForControlFrame {
                channel: StreamChannel::Voice
            }
        ));

        let encoded = control.encode();
        let decoded = ControlFrame::decode(&encoded).expect("decode control frame");
        assert_eq!(decoded, control);
        assert_eq!(decoded.packet_count(), 2);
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
