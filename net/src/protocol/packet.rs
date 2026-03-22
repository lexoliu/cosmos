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
