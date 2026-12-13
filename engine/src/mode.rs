//! Live [`ServerMode`] runtime state machine supporting in-place `Singleplayer -> Host -> Singleplayer`
//! transitions without disk reload, world reset, or loopback restriction (`specs/07`).

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use cosmos_core::coord::ChunkCoord;
use cosmos_net::{ClientEndpoint, PlayerId, ServerEndpoint, SubscribeRegion};
use tokio::runtime::Handle as TokioHandle;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tracing::{debug, info};

use crate::error::EngineError;
use crate::protocol::{EngineCommand, EngineEvent};
use crate::runtime::EngineHandle;

/// Coarse discriminant for the active [`ServerMode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ServerModeKind {
    /// Local authoritative `cosmos-engine` without a network listener.
    Singleplayer,
    /// Local authoritative `cosmos-engine` with an attached QUIC listener (`0.0.0.0` / `[::]`).
    Host,
    /// Pure remote client connected to a remote `Host` or dedicated `cosmos-server`.
    Client,
}

/// Active QUIC host listener bridge attached directly to a live [`EngineHandle`].
///
/// Accepts incoming QUIC peers on `0.0.0.0` / `[::]` (or any requested non-restricted interface)
/// and forwards peer session registration into the running `cosmos-engine` game thread without
/// restarting or reloading `VoxelWorld`.
#[derive(Debug)]
pub struct HostListener {
    bind_addr: SocketAddr,
    endpoint: quinn::Endpoint,
    connected_peers: Arc<AtomicUsize>,
    next_client_id: Arc<AtomicU64>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    accept_task: Option<JoinHandle<()>>,
}

/// Error returned by in-place [`ServerMode`] transitions, preserving the caller's live
/// [`ServerMode`] (and its [`EngineHandle`]) without dropping or resetting the world.
#[derive(Debug)]
pub struct ModeTransitionError {
    /// Preserved live runtime mode.
    pub mode: Box<ServerMode>,
    /// Underlying transition error.
    pub error: EngineError,
}

impl ModeTransitionError {
    /// Consumes the transition error, returning the preserved [`ServerMode`] and [`EngineError`].
    #[must_use]
    pub fn into_parts(self) -> (ServerMode, EngineError) {
        (*self.mode, self.error)
    }
}

impl HostListener {
    /// Binds a `quinn::Endpoint` on `bind_addr` and attaches an async accept bridge to `engine`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Network`] if certificate generation or UDP socket binding fails.
    pub fn bind_and_attach(
        bind_addr: SocketAddr,
        engine: &EngineHandle,
        tokio_handle: &TokioHandle,
    ) -> Result<Self, EngineError> {
        // `ServerEndpoint::bind` uses tokio's reactor internally, so enter the runtime context.
        let _guard = tokio_handle.enter();
        let server_endpoint = ServerEndpoint::bind(bind_addr)?;
        let actual_addr = server_endpoint.bind_addr;
        let endpoint = server_endpoint.endpoint;

        let connected_peers = Arc::new(AtomicUsize::new(0));
        let next_client_id = Arc::new(AtomicU64::new(1));
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

        let task_endpoint = endpoint.clone();
        let task_peers = Arc::clone(&connected_peers);
        let task_next_id = Arc::clone(&next_client_id);
        let task_engine = engine.clone();

        let accept_task = tokio_handle.spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => {
                        debug!("host listener accept loop received shutdown signal");
                        break;
                    }
                    incoming = task_endpoint.accept() => {
                        let Some(incoming) = incoming else {
                            break;
                        };
                        let peer_engine = task_engine.clone();
                        let peer_counter = Arc::clone(&task_peers);
                        let client_id = task_next_id.fetch_add(1, Ordering::Relaxed);
                        tokio::spawn(async move {
                            match incoming.await {
                                Ok(connection) => {
                                    peer_counter.fetch_add(1, Ordering::AcqRel);
                                    let player_id = PlayerId(10_000 + client_id);
                                    let _ = peer_engine.try_send(EngineCommand::SubscribeClient {
                                        client_id,
                                        player_id,
                                        region: SubscribeRegion {
                                            center: ChunkCoord { x: 0, y: 0, z: 0 },
                                            radius: 4,
                                        },
                                    });
                                    connection.closed().await;
                                    let _ = peer_engine.try_send(EngineCommand::UnsubscribeClient {
                                        client_id,
                                    });
                                    peer_counter.fetch_sub(1, Ordering::AcqRel);
                                }
                                Err(err) => {
                                    debug!(error = %err, "remote QUIC handshake failed");
                                }
                            }
                        });
                    }
                }
            }
        });

        engine.emit_lifecycle_event(EngineEvent::HostAttached {
            bind_addr: actual_addr,
        });
        info!(bind_addr = %actual_addr, "attached live Host QUIC listener to cosmos-engine");

        Ok(Self {
            bind_addr: actual_addr,
            endpoint,
            connected_peers,
            next_client_id,
            shutdown_tx: Some(shutdown_tx),
            accept_task: Some(accept_task),
        })
    }

    /// Returns the actual bound socket address (with resolved ephemeral port if `:0` was used).
    #[must_use]
    pub const fn bind_addr(&self) -> SocketAddr {
        self.bind_addr
    }

    /// Returns a reference to the underlying `quinn::Endpoint`.
    #[must_use]
    pub const fn endpoint(&self) -> &quinn::Endpoint {
        &self.endpoint
    }

    /// Returns the number of currently connected remote QUIC peers.
    #[must_use]
    pub fn connected_peers(&self) -> usize {
        self.connected_peers.load(Ordering::Acquire)
    }

    /// Returns the next client id that will be assigned to an incoming peer.
    #[must_use]
    pub fn next_client_id(&self) -> u64 {
        self.next_client_id.load(Ordering::Relaxed)
    }

    /// Closes the QUIC listener and terminates its background accept task without stopping the
    /// authoritative [`EngineHandle`].
    pub fn close(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        self.endpoint.close(0_u32.into(), b"host_closed");
        if let Some(task) = self.accept_task.take() {
            task.abort();
        }
    }
}

impl Drop for HostListener {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        self.endpoint.close(0_u32.into(), b"host_dropped");
        if let Some(task) = self.accept_task.take() {
            task.abort();
        }
    }
}

/// Active runtime mode powering singleplayer, in-place hosted multiplayer, and remote clients.
///
/// Mirrors `specs/07-networking-storage-and-runtime.md`:
/// - [`ServerMode::Singleplayer`]: local `cosmos-engine` game thread owns `VoxelWorld`.
/// - [`ServerMode::Host`]: exact same live [`EngineHandle`] plus a `quinn::Endpoint` bound to
///   `0.0.0.0` / `[::]` accepting remote peers with zero disk reload or memory wipe.
/// - [`ServerMode::Client`]: pure remote client connected over QUIC to a `Host` or `cosmos-server`.
#[derive(Debug)]
pub enum ServerMode {
    /// Local singleplayer runtime consuming in-process `flume` snapshots directly.
    Singleplayer {
        /// Handle to the local authoritative game thread.
        engine: EngineHandle,
    },
    /// Hosted multiplayer runtime preserving the exact same live [`EngineHandle`] in place.
    Host {
        /// Handle to the live authoritative game thread.
        engine: EngineHandle,
        /// Active QUIC listener accepting remote peers.
        listener: HostListener,
    },
    /// Pure remote client connected to an external `Host` or dedicated server.
    Client {
        /// Bound QUIC client endpoint.
        endpoint: ClientEndpoint,
        /// Remote authoritative server address.
        remote_addr: SocketAddr,
    },
}

impl ServerMode {
    /// Constructs a [`ServerMode::Singleplayer`] wrapping a live [`EngineHandle`].
    #[must_use]
    pub const fn singleplayer(engine: EngineHandle) -> Self {
        Self::Singleplayer { engine }
    }

    /// Constructs a [`ServerMode::Client`] wrapping a remote QUIC [`ClientEndpoint`].
    #[must_use]
    pub const fn client(endpoint: ClientEndpoint, remote_addr: SocketAddr) -> Self {
        Self::Client {
            endpoint,
            remote_addr,
        }
    }

    /// Returns the coarse [`ServerModeKind`] of this runtime mode.
    #[must_use]
    pub const fn kind(&self) -> ServerModeKind {
        match self {
            Self::Singleplayer { .. } => ServerModeKind::Singleplayer,
            Self::Host { .. } => ServerModeKind::Host,
            Self::Client { .. } => ServerModeKind::Client,
        }
    }

    /// Returns `true` when this node owns the authoritative [`EngineHandle`] (`Singleplayer` or `Host`).
    #[must_use]
    pub const fn is_authoritative(&self) -> bool {
        matches!(self, Self::Singleplayer { .. } | Self::Host { .. })
    }

    /// Returns a reference to the live [`EngineHandle`] if this node is authoritative.
    #[must_use]
    pub const fn engine(&self) -> Option<&EngineHandle> {
        match self {
            Self::Singleplayer { engine } | Self::Host { engine, .. } => Some(engine),
            Self::Client { .. } => None,
        }
    }

    /// Returns the bound host listener address when in [`ServerMode::Host`].
    #[must_use]
    pub const fn host_bind_addr(&self) -> Option<SocketAddr> {
        match self {
            Self::Host { listener, .. } => Some(listener.bind_addr()),
            Self::Singleplayer { .. } | Self::Client { .. } => None,
        }
    }

    /// Returns a reference to the active [`HostListener`] when in [`ServerMode::Host`].
    #[must_use]
    pub const fn host_listener(&self) -> Option<&HostListener> {
        match self {
            Self::Host { listener, .. } => Some(listener),
            Self::Singleplayer { .. } | Self::Client { .. } => None,
        }
    }

    /// Upgrades [`ServerMode::Singleplayer`] into [`ServerMode::Host`] **in place**, attaching a
    /// `quinn::Endpoint` bound to `bind_addr` (e.g., `0.0.0.0:25565` or `[::]:25565`) directly onto
    /// the running [`EngineHandle`].
    ///
    /// Preserves live `VoxelWorld`, dynamic bodies, players, scripts, and monotonic tick counter
    /// with zero disk reload, zero memory wipe, and zero loopback restriction.
    ///
    /// On failure, returns `Err(Box<ModeTransitionError>)` so the caller never loses their live
    /// runtime.
    ///
    /// # Errors
    ///
    /// Returns [`ModeTransitionError`] wrapping [`EngineError::InvalidModeTransition`] if not
    /// currently in `Singleplayer`, or [`EngineError::Network`] if the QUIC socket fails to bind.
    pub fn open_to_network(
        self,
        bind_addr: SocketAddr,
        tokio_handle: &TokioHandle,
    ) -> Result<Self, Box<ModeTransitionError>> {
        match self {
            Self::Singleplayer { engine } => {
                match HostListener::bind_and_attach(bind_addr, &engine, tokio_handle) {
                    Ok(listener) => Ok(Self::Host { engine, listener }),
                    Err(error) => Err(Box::new(ModeTransitionError {
                        mode: Box::new(Self::Singleplayer { engine }),
                        error,
                    })),
                }
            }
            other @ Self::Host { .. } => Err(Box::new(ModeTransitionError {
                mode: Box::new(other),
                error: EngineError::InvalidModeTransition {
                    from: "Host",
                    to: "Host",
                },
            })),
            other @ Self::Client { .. } => Err(Box::new(ModeTransitionError {
                mode: Box::new(other),
                error: EngineError::InvalidModeTransition {
                    from: "Client",
                    to: "Host",
                },
            })),
        }
    }

    /// Detaches the QUIC network listener from [`ServerMode::Host`] and returns to
    /// [`ServerMode::Singleplayer`] **in place**, keeping the exact live [`EngineHandle`],
    /// `VoxelWorld`, entities, and tick counter running uninterrupted.
    ///
    /// # Errors
    ///
    /// Returns [`ModeTransitionError`] wrapping [`EngineError::InvalidModeTransition`] if not
    /// currently in `Host` mode.
    pub fn close_network(self) -> Result<Self, Box<ModeTransitionError>> {
        match self {
            Self::Host { engine, listener } => {
                listener.close();
                engine.emit_lifecycle_event(EngineEvent::HostDetached);
                info!("detached Host QUIC listener; continuing live cosmos-engine in Singleplayer");
                Ok(Self::Singleplayer { engine })
            }
            other @ Self::Singleplayer { .. } => Err(Box::new(ModeTransitionError {
                mode: Box::new(other),
                error: EngineError::InvalidModeTransition {
                    from: "Singleplayer",
                    to: "Singleplayer",
                },
            })),
            other @ Self::Client { .. } => Err(Box::new(ModeTransitionError {
                mode: Box::new(other),
                error: EngineError::InvalidModeTransition {
                    from: "Client",
                    to: "Singleplayer",
                },
            })),
        }
    }

    /// Gracefully shuts down the underlying authoritative [`EngineHandle`] (if present) and
    /// closes any active QUIC endpoint.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ShutdownFailed`] if the game thread panicked during shutdown.
    pub fn shutdown(self) -> Result<(), EngineError> {
        match self {
            Self::Singleplayer { engine } => engine.shutdown(),
            Self::Host { engine, listener } => {
                listener.close();
                engine.shutdown()
            }
            Self::Client { endpoint, .. } => {
                endpoint.endpoint.close(0_u32.into(), b"client_shutdown");
                Ok(())
            }
        }
    }
}
