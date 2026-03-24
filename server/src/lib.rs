#[path = "main.rs"]
mod server_main;

pub use server_main::{
    Server, ServerConfig, ServerRuntimeError, CREATURE_RESPAWN_INTERVAL_TICKS,
    DIRTY_FLUSH_INTERVAL_TICKS, SERVER_TICK_MILLIS,
};
