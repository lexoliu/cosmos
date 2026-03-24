#[path = "main.rs"]
mod server_main;

pub use server_main::{
    CREATURE_RESPAWN_INTERVAL_TICKS, DIRTY_FLUSH_INTERVAL_TICKS, SERVER_TICK_MILLIS, Server,
    ServerConfig, ServerRuntimeError,
};
