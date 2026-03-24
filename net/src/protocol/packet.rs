use crate::protocol::{
    PacketKind, ProtocolError,
    types::{
        ChunkDataPacket, CreatureDeath, CreatureSpawn, CreatureUpdate, PlayerId, ScriptData,
        ScriptId, SessionId, SubscribeRegion, Tick, Vec3Wire, VoxelChange,
    },
};
use crate::transport::{StreamChannel, StreamRoute};
use bitcode::{Decode, Encode};
use cosmos_core::coord::WorldPos;
use cosmos_core::script::ScriptLanguage;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub enum ClientPacket {
    Hello {
        session: SessionId,
        protocol: u32,
    },
    Ping {
        at: Tick,
    },
    Subscribe {
        region: SubscribeRegion,
    },
    Input {
        tick: Tick,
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
        language: ScriptLanguage,
        source_code: String,
        wasm_bytes: Option<Vec<u8>>,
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
    pub const fn hello(session: SessionId, protocol: u32) -> Self {
        Self::Hello { session, protocol }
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
        player: PlayerId,
    },
    PlayerLeft {
        player: PlayerId,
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
            | Self::Pong { .. }
            | Self::Ack { .. }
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
    use crate::{ClientPacket, ServerPacket, SessionId, Tick};

    #[test]
    fn packet_constructors_build_expected_variants() {
        assert!(matches!(
            ClientPacket::hello(SessionId(1), 2),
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
            ServerPacket::pong(Tick(8)),
            ServerPacket::Pong { .. }
        ));
    }
}
