use crate::protocol::types::{
    ChunkDataPacket, PlayerId, ScriptData, ScriptId, SessionId, SubscribeRegion, Tick, Vec3Wire,
    VoxelChange,
};
use cosmos_core::coord::WorldPos;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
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
        source_code: String,
        wasm_bytes: Vec<u8>,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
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

#[cfg(test)]
mod tests {
    use crate::{ClientPacket, ServerPacket, SessionId, Tick};

    #[test]
    fn packet_constructors_build_expected_variants() {
        assert!(matches!(ClientPacket::hello(SessionId(1), 2), ClientPacket::Hello { .. }));
        assert!(matches!(ClientPacket::ping(Tick(5)), ClientPacket::Ping { .. }));
        assert!(matches!(ServerPacket::welcome(7), ServerPacket::Welcome { .. }));
        assert!(matches!(ServerPacket::pong(Tick(8)), ServerPacket::Pong { .. }));
    }
}
