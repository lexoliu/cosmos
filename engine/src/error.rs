//! Typed errors returned by `cosmos-engine`.

use std::net::SocketAddr;

use cosmos_net::EndpointError;

/// Errors surfaced by `cosmos-engine` configuration, lifecycle, channel, and mode transitions.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    /// Engine configuration failed validation.
    #[error("invalid engine configuration: {0}")]
    InvalidConfig(String),
    /// Required planet definition was not found in the planet registry.
    #[error("unknown planet definition: {0}")]
    UnknownPlanet(String),
    /// Failed to spawn the dedicated authoritative game thread.
    #[error("failed to spawn engine game thread: {0}")]
    ThreadSpawn(#[from] std::io::Error),
    /// Authoritative game thread stopped accepting commands.
    #[error("engine command channel closed")]
    ChannelClosed,
    /// Bounded command channel is currently full (non-blocking submission backpressure).
    #[error("engine command queue is full")]
    CommandQueueFull,
    /// Query reply channel closed before the game thread responded.
    #[error("engine query cancelled before reply")]
    QueryCancelled,
    /// Failed to initialize or run the scripting engine.
    #[error("script subsystem error: {0}")]
    Script(String),
    /// Failed to initialize, encode, or flush world persistence.
    #[error("storage subsystem error: {0}")]
    Storage(String),
    /// Network endpoint error while binding or closing a `Host` / `Client` socket.
    #[error("network endpoint error: {0}")]
    Network(#[from] EndpointError),
    /// Requested runtime mode transition is not valid from the current `ServerMode`.
    #[error("invalid server mode transition from {from} to {to}")]
    InvalidModeTransition {
        /// Current runtime mode name.
        from: &'static str,
        /// Requested runtime mode name.
        to: &'static str,
    },
    /// Rejected a host bind address that violates policy or failed to bind.
    #[error("invalid host bind address {addr}: {reason}")]
    InvalidBindAddress {
        /// Attempted bind socket address.
        addr: SocketAddr,
        /// Human-readable reason for rejection.
        reason: String,
    },
    /// Authoritative game thread panicked or failed to join cleanly during shutdown.
    #[error("authoritative game thread terminated abnormally during shutdown")]
    ShutdownFailed,
}
