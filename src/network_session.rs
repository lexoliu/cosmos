use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread::JoinHandle;
use std::time::Duration;

use cosmos_core::coord::ChunkCoord;
use cosmos_core::identity::DisplayName;
use cosmos_net::{ClientPacket, ServerFrame, SessionId, SubscribeRegion};
use cosmos_server::{Server, ServerConfig};
use tokio::sync::oneshot;

use crate::identity::LocalIdentity;
use crate::network_client::{RemoteClient, RemoteClientConfig};

/// Configuration for launching and connecting to a locally hosted server session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostSessionLaunch {
    /// Socket address the hosted server binds to.
    pub bind_addr: SocketAddr,
    /// Directory where the hosted server persists world storage.
    pub storage_path: PathBuf,
    /// Display name of the local host player.
    pub player_name: DisplayName,
    /// Session identifier assigned to the host connection.
    pub session: SessionId,
    /// Network protocol version expected by the session.
    pub protocol: u32,
    /// Initial chunk subscription region centered on the player.
    pub region: SubscribeRegion,
}

/// Configuration for joining an existing remote server session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinSessionLaunch {
    /// Socket address of the remote server to connect to.
    pub server_addr: SocketAddr,
    /// Display name of the joining player.
    pub player_name: DisplayName,
    /// Optional server invitation code required to join.
    pub invitation_code: Option<String>,
    /// Session identifier assigned to the client connection.
    pub session: SessionId,
    /// Network protocol version expected by the session.
    pub protocol: u32,
    /// Initial chunk subscription region centered on the player.
    pub region: SubscribeRegion,
}

/// Parameters describing how to start a remote multiplayer session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteSessionLaunch {
    /// Spawn a local server in-process and connect to it.
    Host(HostSessionLaunch),
    /// Connect directly to an already-running remote server.
    Join(JoinSessionLaunch),
}

impl RemoteSessionLaunch {
    /// Returns the initial chunk subscription region for this launch configuration.
    #[must_use]
    pub fn region(&self) -> SubscribeRegion {
        match self {
            Self::Host(config) => config.region.clone(),
            Self::Join(config) => config.region.clone(),
        }
    }
}

/// Asynchronous event emitted by a running [`RemoteSessionController`].
#[derive(Debug)]
pub enum RemoteEvent {
    /// Connection and initial region subscription succeeded.
    Connected,
    /// Server frame received from the remote session.
    Frame(ServerFrame),
    /// Session failed with a human-readable error message.
    Failed(String),
    /// Session closed cleanly.
    Closed,
}

#[derive(Debug)]
enum RemoteControl {
    Send(Box<ClientPacket>),
    Close,
}

#[derive(Debug)]
struct HostedServer {
    addr: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl HostedServer {
    fn close(mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            shutdown.send(()).expect("signal hosted server shutdown");
        }
        if let Some(thread) = self.thread.take() {
            thread.join().expect("hosted server thread joined");
        }
    }
}

/// Background controller managing a remote client session and optional hosted server.
#[derive(Debug)]
pub struct RemoteSessionController {
    commands: Sender<RemoteControl>,
    events: Receiver<RemoteEvent>,
    worker: Option<JoinHandle<()>>,
    hosted_server: Option<HostedServer>,
}

impl RemoteSessionController {
    /// Spawns the remote session worker thread (and local server when hosting).
    ///
    /// # Errors
    ///
    /// Returns an error string if binding the hosted server endpoint fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal worker runtime fails to initialize or if the event channel closes
    /// unexpectedly before reporting connection state.
    pub fn spawn(identity_secret: [u8; 32], launch: RemoteSessionLaunch) -> Result<Self, String> {
        let hosted_server = match &launch {
            RemoteSessionLaunch::Host(config) => Some(start_host_server(
                config.storage_path.clone(),
                config.bind_addr,
            )?),
            RemoteSessionLaunch::Join(_) => None,
        };
        let server_addr = resolve_server_addr(&launch, hosted_server.as_ref());
        let (remote_config, region) = into_remote_config_and_region(launch, server_addr);
        let (commands_tx, commands_rx) = mpsc::channel();
        let (events_tx, events_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build remote session runtime");
            runtime.block_on(async move {
                run_remote_worker(
                    identity_secret,
                    remote_config,
                    region,
                    events_tx,
                    commands_rx,
                )
                .await;
            });
        });
        Ok(Self {
            commands: commands_tx,
            events: events_rx,
            worker: Some(worker),
            hosted_server,
        })
    }

    /// Polls for the next pending [`RemoteEvent`] without blocking.
    #[must_use]
    pub fn try_recv(&self) -> Option<RemoteEvent> {
        match self.events.try_recv() {
            Ok(event) => Some(event),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(RemoteEvent::Closed),
        }
    }

    /// Queues a client packet to be sent to the remote server.
    ///
    /// # Panics
    ///
    /// Panics if the worker command channel has already closed.
    pub fn send(&self, packet: ClientPacket) {
        self.commands
            .send(RemoteControl::Send(Box::new(packet)))
            .expect("send remote control packet");
    }

    /// Signals the worker to close the session and joins all owned background threads.
    ///
    /// # Panics
    ///
    /// Panics if the worker thread or hosted server thread panicked.
    pub fn close(mut self) {
        let _ = self.commands.send(RemoteControl::Close);
        if let Some(worker) = self.worker.take() {
            worker.join().expect("remote session worker thread joined");
        }
        if let Some(hosted_server) = self.hosted_server.take() {
            hosted_server.close();
        }
    }
}

fn resolve_server_addr(
    launch: &RemoteSessionLaunch,
    hosted_server: Option<&HostedServer>,
) -> SocketAddr {
    match (launch, hosted_server) {
        (RemoteSessionLaunch::Host(_), Some(server)) => {
            if server.addr.ip().is_unspecified() {
                SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), server.addr.port())
            } else {
                server.addr
            }
        }
        (RemoteSessionLaunch::Host(_), None) => panic!("host launch requires hosted server"),
        (RemoteSessionLaunch::Join(config), None) => config.server_addr,
        (RemoteSessionLaunch::Join(_), Some(_)) => {
            panic!("join launch must not create hosted server")
        }
    }
}

fn into_remote_config_and_region(
    launch: RemoteSessionLaunch,
    server_addr: SocketAddr,
) -> (RemoteClientConfig, SubscribeRegion) {
    match launch {
        RemoteSessionLaunch::Host(config) => (
            RemoteClientConfig::insecure_localhost(
                server_addr,
                config.session,
                config.protocol,
                config.player_name,
            ),
            config.region,
        ),
        RemoteSessionLaunch::Join(config) => {
            let mut client_cfg = RemoteClientConfig::insecure(
                server_addr,
                server_addr.ip().to_string(),
                config.session,
                config.protocol,
                config.player_name,
            );
            client_cfg.invitation_code = config.invitation_code;
            (client_cfg, config.region)
        }
    }
}

async fn run_remote_worker(
    identity_secret: [u8; 32],
    remote_config: RemoteClientConfig,
    region: SubscribeRegion,
    events_tx: Sender<RemoteEvent>,
    commands_rx: Receiver<RemoteControl>,
) {
    let identity = LocalIdentity::from_secret_bytes(identity_secret);
    let mut client = match RemoteClient::connect_insecure(&identity, remote_config).await {
        Ok(client) => client,
        Err(error) => {
            events_tx
                .send(RemoteEvent::Failed(error.to_string()))
                .expect("send remote connect failure");
            return;
        }
    };
    if let Err(error) = client.subscribe_region(region).await {
        events_tx
            .send(RemoteEvent::Failed(error.to_string()))
            .expect("send remote subscribe failure");
        return;
    }
    events_tx
        .send(RemoteEvent::Connected)
        .expect("send remote connected event");
    loop {
        let (packets, close_reason) = poll_remote_controls(&commands_rx);
        for packet in packets {
            if let Err(error) = client.send_packet(&packet).await {
                events_tx
                    .send(RemoteEvent::Failed(error.to_string()))
                    .expect("send remote send failure");
                return;
            }
        }
        if let Some(reason) = close_reason {
            client.close(reason);
            break;
        }
        match tokio::time::timeout(Duration::from_millis(16), client.recv_frame()).await {
            Ok(Ok(Some(frame))) => {
                events_tx
                    .send(RemoteEvent::Frame(frame))
                    .expect("send remote frame");
            }
            Ok(Ok(None)) => break,
            Ok(Err(error)) => {
                events_tx
                    .send(RemoteEvent::Failed(error.to_string()))
                    .expect("send remote recv failure");
                return;
            }
            Err(_) => {}
        }
    }
    events_tx
        .send(RemoteEvent::Closed)
        .expect("send remote closed event");
}

fn poll_remote_controls(
    commands_rx: &Receiver<RemoteControl>,
) -> (Vec<ClientPacket>, Option<&'static [u8]>) {
    let mut packets = Vec::new();
    loop {
        match commands_rx.try_recv() {
            Ok(RemoteControl::Send(packet)) => packets.push(*packet),
            Ok(RemoteControl::Close) => return (packets, Some(b"remote session closed")),
            Err(TryRecvError::Empty) => return (packets, None),
            Err(TryRecvError::Disconnected) => {
                return (packets, Some(b"remote control channel closed"));
            }
        }
    }
}

fn start_host_server(storage_path: PathBuf, bind_addr: SocketAddr) -> Result<HostedServer, String> {
    let endpoint = Server::bind_endpoint(bind_addr).map_err(|error| error.to_string())?;
    let server_addr = endpoint.bind_addr;
    let (ready_tx, ready_rx) = oneshot::channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let thread = std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build hosted server runtime")
            .block_on(async move {
                let mut server = Server::with_config(storage_path, ServerConfig::new(1));
                ready_tx
                    .send(server_addr)
                    .expect("signal hosted server ready");
                server
                    .run_with_endpoint(endpoint, None, Some(shutdown_rx))
                    .await
                    .expect("run hosted server");
            });
    });
    let addr = ready_rx
        .blocking_recv()
        .expect("receive hosted server ready address");
    Ok(HostedServer {
        addr,
        shutdown: Some(shutdown_tx),
        thread: Some(thread),
    })
}

/// Builds a [`SubscribeRegion`] centered at `center` with the given chunk `radius`.
#[must_use]
pub const fn subscribe_region_from_center(center: ChunkCoord, radius: u32) -> SubscribeRegion {
    SubscribeRegion { center, radius }
}
