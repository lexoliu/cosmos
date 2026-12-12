//! Headless Cosmos server.

pub mod server;

pub use server::{
    CREATURE_RESPAWN_INTERVAL_TICKS, DIRTY_FLUSH_INTERVAL_TICKS, SERVER_TICK_MILLIS, Server,
    ServerConfig, ServerRuntimeError,
};
