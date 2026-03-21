use crate::protocol::types::{ScriptData, ScriptId, SessionId, SubscribeRegion, Tick};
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
    ScriptSave {
        id: ScriptId,
        pos: cosmos_core::coord::WorldPos,
        source_code: String,
        wasm_bytes: Vec<u8>,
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
    ScriptSaved {
        id: ScriptId,
        tick: Tick,
    },
    Error {
        message: String,
    },
    ScriptData {
        script: ScriptData,
    },
}
