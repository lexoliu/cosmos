//! Headless Cosmos server.

/// Authoritative multiplayer server implementation and runtime.
pub mod server;

pub use server::{
    CREATURE_RESPAWN_INTERVAL_TICKS, DIRTY_FLUSH_INTERVAL_TICKS, SERVER_TICK_MILLIS, Server,
    ServerConfig, ServerRuntimeError,
};
