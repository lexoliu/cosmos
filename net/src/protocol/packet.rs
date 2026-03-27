use crate::protocol::{
    PacketKind, ProtocolError,
    types::{
        AUTH_CHALLENGE_BYTES, AuthRequest, ChunkDataPacket, CreatureDeath, CreatureSpawn,
        CreatureUpdate, PlayerId, PlayerPresence, ScriptData, ScriptId, SessionId, SubscribeRegion,
        Tick, Vec3Wire, VoxelChange,
    },
};
use crate::transport::{StreamChannel, StreamRoute};
use bitcode::{Decode, Encode};
use cosmos_core::direction::Direction;
use cosmos_core::coord::WorldPos;
use cosmos_core::script::ScriptProgram;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub enum ClientPacket {
    Hello {
        session: SessionId,
        protocol: u32,
        auth: AuthRequest,
    },
    Ping {
        at: Tick,
    },
    Subscribe {
        region: SubscribeRegion,
    },
    Input {
        tick: Tick,
        direction: Direction,
    },
    PlaceVoxel {
        pos: WorldPos,
        material: u16,
    },
    RemoveVoxel {
        pos: WorldPos,
    },
    ChatSend {
        content: String,
    },
    ScriptSave {
        id: ScriptId,
        pos: WorldPos,
        editor_buffer: String,
        program: ScriptProgram,
    },
    ScriptRun {
        pos: WorldPos,
    },
    ScriptStop {
        pos: WorldPos,
    },
    VoiceFrame {
        opus_data: Vec<u8>,
    },
}

impl ClientPacket {
    #[must_use]
    pub fn hello(session: SessionId, protocol: u32, auth: AuthRequest) -> Self {
        Self::Hello {
            session,
            protocol,
            auth,
        }
    }

    #[must_use]
    pub const fn ping(at: Tick) -> Self {
        Self::Ping { at }
    }

    #[must_use]
    pub fn chat(content: impl Into<String>) -> Self {
        Self::ChatSend {
            content: content.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub enum ServerPacket {
    Welcome {
        protocol: u32,
    },
    AuthChallenge {
        nonce: [u8; AUTH_CHALLENGE_BYTES],
    },
    Pong {
        at: Tick,
    },
    Ack {
        tick: Tick,
    },
    ChunkData(ChunkDataPacket),
    EntityUpdate {
        player: PlayerId,
        position: Vec3Wire,
    },
    CreatureSpawn(CreatureSpawn),
    CreatureUpdate(CreatureUpdate),
    CreatureDeath(CreatureDeath),
    VoxelChange(VoxelChange),
    PlayerJoined {
        player: PlayerPresence,
    },
    PlayerLeft {
        player: PlayerPresence,
    },
    PlayerRoster {
        players: Vec<PlayerPresence>,
    },
    ChatBroadcast {
        sender_name: String,
        content: String,
    },
    ScriptSaved {
        id: ScriptId,
        tick: Tick,
    },
    ScriptOutput {
        pos: WorldPos,
        text: String,
    },
    ScriptError {
        pos: WorldPos,
        error: String,
    },
    VoiceFrame {
        sender: PlayerId,
        opus_data: Vec<u8>,
        position: Vec3Wire,
    },
    AchievementUnlock {
        achievement_id: String,
    },
    ScriptData {
        script: ScriptData,
    },
    Error {
        message: String,
    },
}

impl ServerPacket {
    #[must_use]
    pub const fn welcome(protocol: u32) -> Self {
        Self::Welcome { protocol }
    }

    #[must_use]
    pub const fn auth_challenge(nonce: [u8; AUTH_CHALLENGE_BYTES]) -> Self {
        Self::AuthChallenge { nonce }
    }

    #[must_use]
    pub const fn pong(at: Tick) -> Self {
        Self::Pong { at }
    }

    #[must_use]
    pub fn chat_broadcast(sender_name: impl Into<String>, content: impl Into<String>) -> Self {
        Self::ChatBroadcast {
            sender_name: sender_name.into(),
            content: content.into(),
        }
    }

    #[must_use]
    pub fn error(message: impl Into<String>) -> Self {
        Self::Error {
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct RoutedPacket<T> {
    pub route: StreamRoute,
    pub packet: T,
}

impl ClientPacket {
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

    pub fn encode(&self) -> Vec<u8> {
        bitcode::encode(self)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        bitcode::decode(bytes)
            .map_err(|error| ProtocolError::packet_decode(PacketKind::Client, error))
    }

    #[must_use]
    pub fn into_routed(self) -> RoutedPacket<Self> {
        RoutedPacket {
            route: self.route(),
            packet: self,
        }
    }
}

impl ServerPacket {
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
            | Self::Error { .. } => StreamRoute::for_channel(StreamChannel::Chat),
            Self::ScriptSaved { .. }
            | Self::ScriptOutput { .. }
            | Self::ScriptError { .. }
            | Self::ScriptData { .. } => StreamRoute::for_channel(StreamChannel::Scripts),
            Self::AchievementUnlock { .. } => StreamRoute::for_channel(StreamChannel::Achievements),
            Self::ChunkData(_) => StreamRoute::for_channel(StreamChannel::ChunkData),
            Self::EntityUpdate { .. }
            | Self::CreatureSpawn(_)
            | Self::CreatureUpdate(_)
            | Self::CreatureDeath(_) => StreamRoute::for_channel(StreamChannel::EntityState),
            Self::VoxelChange(_) => StreamRoute::for_channel(StreamChannel::VoxelOps),
            Self::VoiceFrame { .. } => StreamRoute::for_channel(StreamChannel::Voice),
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        bitcode::encode(self)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        bitcode::decode(bytes)
            .map_err(|error| ProtocolError::packet_decode(PacketKind::Server, error))
    }

    #[must_use]
    pub fn into_routed(self) -> RoutedPacket<Self> {
        RoutedPacket {
            route: self.route(),
            packet: self,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{AUTH_CHALLENGE_BYTES, AuthRequest, ClientPacket, ServerPacket, SessionId, Tick};
    use cosmos_core::identity::DisplayName;
    use ed25519_dalek::SigningKey;
    use proptest::prelude::*;

    #[test]
    fn packet_constructors_build_expected_variants() {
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
    }
}
