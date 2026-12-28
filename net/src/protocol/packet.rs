//! Client, server, and RFC 9221 datagram packet definitions and stream routing.

use bitcode::{Decode, Encode};
use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::script::ScriptProgram;
use serde::{Deserialize, Serialize};

use crate::protocol::framing::MAX_VOICE_FRAME_BYTES;
use crate::protocol::types::{
    AUTH_CHALLENGE_BYTES, AuthRequest, ChunkDataPacket, CreatureDeath, CreatureSpawn,
    CreatureUpdate, PlayerId, PlayerPresence, ScriptData, ScriptId, SessionId, SubscribeRegion,
    Tick, TimeSync, Vec3Wire, VoxelChange,
};
use crate::protocol::{PacketKind, ProtocolError};
use crate::transport::{StreamChannel, StreamRoute};

/// Packets sent from a remote client to the authoritative server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub enum ClientPacket {
    /// Initial Ed25519 challenge-response handshake packet (pre-auth only).
    Hello {
        /// Client-proposed session identifier.
        session: SessionId,
        /// Protocol version number.
        protocol: u32,
        /// Signed Ed25519 identity and challenge response.
        auth: AuthRequest,
    },
    /// Latency measurement probe.
    Ping {
        /// Client tick when the ping was emitted.
        at: Tick,
    },
    /// Spatial chunk view subscription update.
    Subscribe {
        /// Desired chunk center and radius.
        region: SubscribeRegion,
    },
    /// Discrete directional movement input.
    Input {
        /// Client input tick.
        tick: Tick,
        /// Requested movement direction.
        direction: Direction,
    },
    /// Request to place a voxel at `pos` using `material` from player inventory.
    PlaceVoxel {
        /// Target world voxel coordinate.
        pos: WorldPos,
        /// Material ID to place.
        material: u16,
    },
    /// Request to remove (mine) the voxel at `pos`.
    RemoveVoxel {
        /// Target world voxel coordinate.
        pos: WorldPos,
    },
    /// Chat message or `/` admin command.
    ChatSend {
        /// UTF-8 message content.
        content: String,
    },
    /// Upload script editor text and executable payload to a processor block.
    ScriptSave {
        /// Target script identifier.
        id: ScriptId,
        /// World coordinates of the processor block.
        pos: WorldPos,
        /// Editable UTF-8 source buffer.
        editor_buffer: String,
        /// Executable program payload (Python or Wasm component).
        program: ScriptProgram,
    },
    /// Start execution on a processor block.
    ScriptRun {
        /// World coordinates of the processor block.
        pos: WorldPos,
    },
    /// Stop execution on a processor block.
    ScriptStop {
        /// World coordinates of the processor block.
        pos: WorldPos,
    },
    /// Opus 20 ms voice frame (preferred over RFC 9221 Datagrams).
    VoiceFrame {
        /// Encoded Opus packet bytes.
        opus_data: Vec<u8>,
    },
}

impl ClientPacket {
    /// Constructs a [`ClientPacket::Hello`].
    #[must_use]
    pub const fn hello(session: SessionId, protocol: u32, auth: AuthRequest) -> Self {
        Self::Hello {
            session,
            protocol,
            auth,
        }
    }

    /// Constructs a [`ClientPacket::Ping`].
    #[must_use]
    pub const fn ping(at: Tick) -> Self {
        Self::Ping { at }
    }

    /// Constructs a [`ClientPacket::ChatSend`].
    #[must_use]
    pub fn chat(content: impl Into<String>) -> Self {
        Self::ChatSend {
            content: content.into(),
        }
    }

    /// Returns a static diagnostic name for this variant (for typed errors without logging secrets).
    #[must_use]
    pub const fn variant_name(&self) -> &'static str {
        match self {
            Self::Hello { .. } => "Hello",
            Self::Ping { .. } => "Ping",
            Self::Subscribe { .. } => "Subscribe",
            Self::Input { .. } => "Input",
            Self::PlaceVoxel { .. } => "PlaceVoxel",
            Self::RemoveVoxel { .. } => "RemoveVoxel",
            Self::ChatSend { .. } => "ChatSend",
            Self::ScriptSave { .. } => "ScriptSave",
            Self::ScriptRun { .. } => "ScriptRun",
            Self::ScriptStop { .. } => "ScriptStop",
            Self::VoiceFrame { .. } => "VoiceFrame",
        }
    }
}

/// Packets sent from the authoritative server to a connected client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub enum ServerPacket {
    /// Handshake accepted.
    Welcome {
        /// Negotiated protocol version.
        protocol: u32,
    },
    /// Pre-authentication Ed25519 challenge nonce.
    AuthChallenge {
        /// 32-byte random server nonce.
        nonce: [u8; AUTH_CHALLENGE_BYTES],
    },
    /// Reply to [`ClientPacket::Ping`].
    Pong {
        /// Echoed client tick.
        at: Tick,
    },
    /// Server acknowledgement of processed client input tick.
    Ack {
        /// Confirmed tick.
        tick: Tick,
    },
    /// Compressed chunk payload (sent over per-chunk unidirectional QUIC streams).
    ChunkData(ChunkDataPacket),
    /// Player position snapshot (high-rate updates use RFC 9221 Datagrams).
    EntityUpdate {
        /// Player whose pose updated.
        player: PlayerId,
        /// World position in SI metres.
        position: Vec3Wire,
    },
    /// Reliable creature spawn notification.
    CreatureSpawn(CreatureSpawn),
    /// High-rate creature state snapshot.
    CreatureUpdate(CreatureUpdate),
    /// Reliable creature death notification.
    CreatureDeath(CreatureDeath),
    /// Reliable voxel mutation event.
    VoxelChange(VoxelChange),
    /// Reliable player join notification.
    PlayerJoined {
        /// Joined player presence metadata.
        player: PlayerPresence,
    },
    /// Reliable player leave notification.
    PlayerLeft {
        /// Departed player presence metadata.
        player: PlayerPresence,
    },
    /// Initial snapshot of currently connected players.
    PlayerRoster {
        /// Connected players list.
        players: Vec<PlayerPresence>,
    },
    /// Relayed chat message.
    ChatBroadcast {
        /// Sender display name.
        sender_name: String,
        /// UTF-8 message body.
        content: String,
    },
    /// Confirmation that a processor script was saved.
    ScriptSaved {
        /// Script identifier.
        id: ScriptId,
        /// Authoritative tick when saved.
        tick: Tick,
    },
    /// Script standard output line.
    ScriptOutput {
        /// Processor block world coordinate.
        pos: WorldPos,
        /// Output text.
        text: String,
    },
    /// Script compile, validation, or runtime error.
    ScriptError {
        /// Processor block world coordinate.
        pos: WorldPos,
        /// Error description.
        error: String,
    },
    /// Spatial Opus voice frame from another player.
    VoiceFrame {
        /// Speaking player ID.
        sender: PlayerId,
        /// Opus 20 ms encoded bytes.
        opus_data: Vec<u8>,
        /// World position of the speaker in SI metres.
        position: Vec3Wire,
    },
    /// Achievement unlock notification.
    AchievementUnlock {
        /// Achievement registry key.
        achievement_id: String,
    },
    /// Synchronized processor script contents and installed chip metadata.
    ScriptData {
        /// Script state payload.
        script: ScriptData,
    },
    /// 1 Hz authoritative clock synchronization packet on Stream 0.
    TimeSync {
        /// Current authoritative server world tick (20 Hz).
        server_tick: u64,
        /// Server wall-clock timestamp in Unix milliseconds.
        server_unix_ms: u64,
    },
    /// Protocol or gameplay rejection message.
    Error {
        /// Error message or localization key.
        message: String,
    },
    /// Ordered transfer between static terrain and moving voxel fragments.
    Terrain(cosmos_core::terrain::TerrainUpdate),
}

impl ServerPacket {
    /// Constructs a [`ServerPacket::Welcome`].
    #[must_use]
    pub const fn welcome(protocol: u32) -> Self {
        Self::Welcome { protocol }
    }

    /// Constructs a [`ServerPacket::AuthChallenge`].
    #[must_use]
    pub const fn auth_challenge(nonce: [u8; AUTH_CHALLENGE_BYTES]) -> Self {
        Self::AuthChallenge { nonce }
    }

    /// Constructs a [`ServerPacket::Pong`].
    #[must_use]
    pub const fn pong(at: Tick) -> Self {
        Self::Pong { at }
    }

    /// Constructs a [`ServerPacket::TimeSync`] from a [`TimeSync`] struct.
    #[must_use]
    pub const fn time_sync(sync: TimeSync) -> Self {
        Self::TimeSync {
            server_tick: sync.server_tick,
            server_unix_ms: sync.server_unix_ms,
        }
    }

    /// Constructs a [`ServerPacket::ChatBroadcast`].
    #[must_use]
    pub fn chat_broadcast(sender_name: impl Into<String>, content: impl Into<String>) -> Self {
        Self::ChatBroadcast {
            sender_name: sender_name.into(),
            content: content.into(),
        }
    }

    /// Constructs a [`ServerPacket::Error`].
    #[must_use]
    pub fn error(message: impl Into<String>) -> Self {
        Self::Error {
            message: message.into(),
        }
    }
}

/// Real-time MTU-sized payloads transmitted over **RFC 9221 QUIC Unreliable Datagrams**.
///
/// Datagrams bypass Stream 0 and per-chunk unidirectional streams so large chunk bursts
/// never head-of-line block player motion updates or 20 ms Opus voice frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub enum DatagramPacket {
    /// High-rate continuous player state snapshot (server -> client).
    EntityState {
        /// Monotonic per-sender datagram sequence for dropping out-of-order stale frames.
        seq: u32,
        /// Authoritative tick corresponding to this state.
        tick: Tick,
        /// Player identifier.
        player: PlayerId,
        /// Continuous position in SI metres.
        position: Vec3Wire,
        /// Continuous velocity in SI m/s.
        velocity: Vec3Wire,
        /// Horizontal facing angle in radians.
        yaw: f32,
        /// Vertical look angle in radians.
        pitch: f32,
        /// Whether the player body is currently grounded.
        grounded: bool,
    },
    /// High-rate creature pose snapshot (server -> client).
    CreatureState {
        /// Monotonic per-sender datagram sequence.
        seq: u32,
        /// Authoritative tick corresponding to this state.
        tick: Tick,
        /// Creature pose and need state.
        update: CreatureUpdate,
    },
    /// Client-originated 20 ms Opus voice packet (client -> server).
    ClientVoice {
        /// Monotonic voice sequence number.
        seq: u32,
        /// Opus 20 ms encoded bytes (bounded by `MAX_VOICE_FRAME_BYTES`).
        opus_data: Vec<u8>,
    },
    /// Server-relayed spatial 20 ms Opus voice packet (server -> client).
    ServerVoice {
        /// Monotonic voice sequence number.
        seq: u32,
        /// Speaking player identifier.
        sender: PlayerId,
        /// Speaker world position in SI metres for 3D acoustic attenuation.
        position: Vec3Wire,
        /// Opus 20 ms encoded bytes (bounded by `MAX_VOICE_FRAME_BYTES`).
        opus_data: Vec<u8>,
    },
}

impl DatagramPacket {
    /// Encodes the datagram with `bitcode`.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        bitcode::encode(self)
    }

    /// Decodes a datagram payload with `bitcode`.
    ///
    /// # Errors
    /// Returns [`ProtocolError::PacketDecode`] if `bitcode` decoding fails.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        bitcode::decode(bytes)
            .map_err(|error| ProtocolError::packet_decode(PacketKind::Datagram, error))
    }

    /// Validates floating-point finiteness and voice frame byte limits.
    ///
    /// # Errors
    /// Returns [`ProtocolError::NonFiniteFloat`] or [`ProtocolError::VoiceFrameTooLarge`].
    pub const fn validate_bounds(&self) -> Result<(), ProtocolError> {
        match self {
            Self::EntityState {
                position,
                velocity,
                yaw,
                pitch,
                ..
            } => {
                if !position.is_finite() {
                    return Err(ProtocolError::NonFiniteFloat {
                        field: "entity_state.position",
                    });
                }
                if !velocity.is_finite() {
                    return Err(ProtocolError::NonFiniteFloat {
                        field: "entity_state.velocity",
                    });
                }
                if !yaw.is_finite() || !pitch.is_finite() {
                    return Err(ProtocolError::NonFiniteFloat {
                        field: "entity_state.orientation",
                    });
                }
                Ok(())
            }
            Self::CreatureState { update, .. } => update.validate_finite(),
            Self::ClientVoice { opus_data, .. } => {
                if opus_data.len() > MAX_VOICE_FRAME_BYTES {
                    return Err(ProtocolError::VoiceFrameTooLarge {
                        len: opus_data.len(),
                        max: MAX_VOICE_FRAME_BYTES,
                    });
                }
                Ok(())
            }
            Self::ServerVoice {
                position,
                opus_data,
                ..
            } => {
                if !position.is_finite() {
                    return Err(ProtocolError::NonFiniteFloat {
                        field: "server_voice.position",
                    });
                }
                if opus_data.len() > MAX_VOICE_FRAME_BYTES {
                    return Err(ProtocolError::VoiceFrameTooLarge {
                        len: opus_data.len(),
                        max: MAX_VOICE_FRAME_BYTES,
                    });
                }
                Ok(())
            }
        }
    }

    /// Returns the world position associated with this datagram for spatial interest filtering,
    /// if the packet carries a world position.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub const fn spatial_position(&self) -> Option<Vec3Wire> {
        match self {
            Self::EntityState { position, .. } | Self::ServerVoice { position, .. } => {
                Some(*position)
            }
            Self::CreatureState { update, .. } => Some(Vec3Wire::new(
                update.pose.position.x as f32,
                update.pose.position.y as f32,
                update.pose.position.z as f32,
            )),
            Self::ClientVoice { .. } => None,
        }
    }
}

/// A packet paired with its logical [`StreamRoute`].
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct RoutedPacket<T> {
    /// Target transport route.
    pub route: StreamRoute,
    /// Wrapped protocol packet.
    pub packet: T,
}

impl ClientPacket {
    /// Returns the logical QUIC transport route for this client packet.
    #[must_use]
    pub const fn route(&self) -> StreamRoute {
        match self {
            Self::Hello { .. }
            | Self::Ping { .. }
            | Self::Subscribe { .. }
            | Self::ChatSend { .. } => StreamRoute::for_channel(StreamChannel::Chat),
            Self::Input { .. } | Self::PlaceVoxel { .. } | Self::RemoveVoxel { .. } => {
                StreamRoute::for_channel(StreamChannel::VoxelOps)
            }
            Self::ScriptSave { .. } | Self::ScriptRun { .. } | Self::ScriptStop { .. } => {
                StreamRoute::for_channel(StreamChannel::Scripts)
            }
            Self::VoiceFrame { .. } => StreamRoute::for_channel(StreamChannel::Voice),
        }
    }

    /// Serializes this client packet with `bitcode`.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        bitcode::encode(self)
    }

    /// Deserializes a client packet from `bitcode` bytes.
    ///
    /// # Errors
    /// Returns [`ProtocolError::PacketDecode`] if `bitcode` decoding fails.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        bitcode::decode(bytes)
            .map_err(|error| ProtocolError::packet_decode(PacketKind::Client, error))
    }

    /// Attaches this packet's [`StreamRoute`].
    #[must_use]
    pub const fn into_routed(self) -> RoutedPacket<Self> {
        RoutedPacket {
            route: self.route(),
            packet: self,
        }
    }
}

impl ServerPacket {
    /// Returns the logical QUIC transport route for this server packet.
    ///
    /// Note that `CreatureSpawn` and `CreatureDeath` are reliable lifecycle events on Stream 0,
    /// while high-rate `EntityUpdate`, `CreatureUpdate`, and `VoiceFrame` route to unreliable
    /// RFC 9221 Datagrams and `ChunkData` routes to per-chunk unidirectional streams.
    #[must_use]
    pub const fn route(&self) -> StreamRoute {
        match self {
            Self::Welcome { .. }
            | Self::AuthChallenge { .. }
            | Self::Pong { .. }
            | Self::Ack { .. }
            | Self::PlayerRoster { .. }
            | Self::PlayerJoined { .. }
            | Self::PlayerLeft { .. }
            | Self::ChatBroadcast { .. }
            | Self::TimeSync { .. }
            | Self::Error { .. } => StreamRoute::for_channel(StreamChannel::Chat),
            Self::ScriptSaved { .. }
            | Self::ScriptOutput { .. }
            | Self::ScriptError { .. }
            | Self::ScriptData { .. } => StreamRoute::for_channel(StreamChannel::Scripts),
            Self::AchievementUnlock { .. } => StreamRoute::for_channel(StreamChannel::Achievements),
            Self::ChunkData(_) => StreamRoute::for_channel(StreamChannel::ChunkData),
            Self::VoxelChange(_)
            | Self::Terrain(_)
            | Self::CreatureSpawn(_)
            | Self::CreatureDeath(_) => StreamRoute::for_channel(StreamChannel::VoxelOps),
            Self::EntityUpdate { .. } | Self::CreatureUpdate(_) => {
                StreamRoute::for_channel(StreamChannel::EntityState)
            }
            Self::VoiceFrame { .. } => StreamRoute::for_channel(StreamChannel::Voice),
        }
    }

    /// Serializes this server packet with `bitcode`.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        bitcode::encode(self)
    }

    /// Deserializes a server packet from `bitcode` bytes.
    ///
    /// # Errors
    /// Returns [`ProtocolError::PacketDecode`] if `bitcode` decoding fails.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        bitcode::decode(bytes)
            .map_err(|error| ProtocolError::packet_decode(PacketKind::Server, error))
    }

    /// Attaches this packet's [`StreamRoute`].
    #[must_use]
    pub const fn into_routed(self) -> RoutedPacket<Self> {
        RoutedPacket {
            route: self.route(),
            packet: self,
        }
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::identity::DisplayName;
    use ed25519_dalek::SigningKey;
    use proptest::prelude::*;

    use crate::protocol::framing::MAX_VOICE_FRAME_BYTES;
    use crate::{
        AUTH_CHALLENGE_BYTES, AuthRequest, ClientPacket, DatagramPacket, PlayerId, ServerPacket,
        SessionId, StreamClass, Tick, TimeSync, Vec3Wire,
    };

    #[test]
    fn packet_constructors_and_routes_match_spec() {
        let auth = AuthRequest::signed(
            &SigningKey::from_bytes(&[1; 32]),
            DisplayName::new("player-1").expect("display name"),
            [0; AUTH_CHALLENGE_BYTES],
            7,
            None,
        );
        assert!(matches!(
            ClientPacket::hello(SessionId(1), 2, auth),
            ClientPacket::Hello { .. }
        ));
        assert!(matches!(
            ClientPacket::ping(Tick(5)),
            ClientPacket::Ping { .. }
        ));
        assert!(matches!(
            ServerPacket::welcome(7),
            ServerPacket::Welcome { .. }
        ));
        assert!(matches!(
            ServerPacket::auth_challenge([0; AUTH_CHALLENGE_BYTES]),
            ServerPacket::AuthChallenge { .. }
        ));
        assert!(matches!(
            ServerPacket::pong(Tick(8)),
            ServerPacket::Pong { .. }
        ));
        let sync = ServerPacket::time_sync(TimeSync {
            server_tick: 20,
            server_unix_ms: 1_700_000_000_000,
        });
        assert_eq!(sync.route().channel.class(), StreamClass::ReliableOrdered);
    }

    #[test]
    fn datagram_validation_rejects_nan_and_oversized_voice() {
        let bad_entity = DatagramPacket::EntityState {
            seq: 1,
            tick: Tick(1),
            player: PlayerId(1),
            position: Vec3Wire::new(f32::NAN, 0.0, 0.0),
            velocity: Vec3Wire::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            grounded: true,
        };
        assert!(bad_entity.validate_bounds().is_err());

        let bad_voice = DatagramPacket::ClientVoice {
            seq: 2,
            opus_data: vec![0_u8; MAX_VOICE_FRAME_BYTES + 1],
        };
        assert!(bad_voice.validate_bounds().is_err());
    }

    fn text_strategy() -> impl Strategy<Value = String> {
        proptest::string::string_regex("[ -~]{0,32}").expect("packet text regex must compile")
    }

    proptest! {
        #[test]
        fn client_chat_packet_round_trips(content in text_strategy()) {
            let packet = ClientPacket::chat(content);
            let encoded = packet.encode();
            let decoded = ClientPacket::decode(&encoded).expect("decode client packet");
            prop_assert_eq!(decoded, packet);
        }

        #[test]
        fn server_chat_packet_round_trips(
            sender_name in text_strategy(),
            content in text_strategy(),
        ) {
            let packet = ServerPacket::chat_broadcast(sender_name, content);
            let encoded = packet.encode();
            let decoded = ServerPacket::decode(&encoded).expect("decode server packet");
            prop_assert_eq!(decoded, packet);
        }

        #[test]
        fn arbitrary_bytes_never_panic_packet_decoders(
            bytes in proptest::collection::vec(any::<u8>(), 0..512),
        ) {
            let _ = ClientPacket::decode(&bytes);
            let _ = ServerPacket::decode(&bytes);
            let _ = DatagramPacket::decode(&bytes);
        }
    }
}
