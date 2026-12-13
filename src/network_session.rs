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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostSessionLaunch {
    pub bind_addr: SocketAddr,
    pub storage_path: PathBuf,
    pub player_name: DisplayName,
    pub session: SessionId,
    pub protocol: u32,
    pub region: SubscribeRegion,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinSessionLaunch {
    pub server_addr: SocketAddr,
    pub player_name: DisplayName,
    pub invitation_code: Option<String>,
    pub session: SessionId,
    pub protocol: u32,
    pub region: SubscribeRegion,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteSessionLaunch {
    Host(HostSessionLaunch),
    Join(JoinSessionLaunch),
}

impl RemoteSessionLaunch {
    #[must_use]
    pub fn region(&self) -> SubscribeRegion {
        match self {
            Self::Host(config) => config.region.clone(),
            Self::Join(config) => config.region.clone(),
        }
    }
}

#[derive(Debug)]
pub enum RemoteEvent {
    Connected,
    Frame(ServerFrame),
    Failed(String),
    Closed,
}

#[derive(Debug)]
enum RemoteControl {
    Send(ClientPacket),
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

#[derive(Debug)]
pub struct RemoteSessionController {
    commands: Sender<RemoteControl>,
    events: Receiver<RemoteEvent>,
    worker: Option<JoinHandle<()>>,
    hosted_server: Option<HostedServer>,
}

impl RemoteSessionController {
    pub fn spawn(identity_secret: [u8; 32], launch: RemoteSessionLaunch) -> Result<Self, String> {
        let hosted_server = match &launch {
            RemoteSessionLaunch::Host(config) => Some(start_host_server(
                config.storage_path.clone(),
                config.bind_addr,
            )?),
            RemoteSessionLaunch::Join(_) => None,
        };
        let server_addr = match (&launch, &hosted_server) {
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
        };
        let remote_config = match &launch {
            RemoteSessionLaunch::Host(config) => RemoteClientConfig::insecure_localhost(
                server_addr,
                config.session,
                config.protocol,
                config.player_name.clone(),
            ),
            RemoteSessionLaunch::Join(config) => {
                let mut client_cfg = RemoteClientConfig::insecure(
                    server_addr,
                    server_addr.ip().to_string(),
                    config.session,
                    config.protocol,
                    config.player_name.clone(),
                );
                client_cfg.invitation_code = config.invitation_code.clone();
                client_cfg
            }
        };
        let region = launch.region();
        let (commands_tx, commands_rx) = mpsc::channel();
        let (events_tx, events_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build remote session runtime");
            runtime.block_on(async move {
                let identity = LocalIdentity::from_secret_bytes(identity_secret);
                let mut client =
                    match RemoteClient::connect_insecure(&identity, remote_config).await {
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
                    if !drain_remote_controls(&events_tx, &commands_rx, &mut client).await {
                        break;
                    }
                    match tokio::time::timeout(Duration::from_millis(16), client.recv_frame()).await
                    {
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
            });
        });
        Ok(Self {
            commands: commands_tx,
            events: events_rx,
            worker: Some(worker),
            hosted_server,
        })
    }

    pub fn try_recv(&self) -> Option<RemoteEvent> {
        match self.events.try_recv() {
            Ok(event) => Some(event),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(RemoteEvent::Closed),
        }
    }

    pub fn send(&self, packet: ClientPacket) {
        self.commands
            .send(RemoteControl::Send(packet))
            .expect("send remote control packet");
    }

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

async fn drain_remote_controls(
    events_tx: &Sender<RemoteEvent>,
    commands_rx: &Receiver<RemoteControl>,
    client: &mut RemoteClient,
) -> bool {
    loop {
        match commands_rx.try_recv() {
            Ok(RemoteControl::Send(packet)) => {
                if let Err(error) = client.send_packet(&packet).await {
                    events_tx
                        .send(RemoteEvent::Failed(error.to_string()))
                        .expect("send remote send failure");
                    return false;
                }
            }
            Ok(RemoteControl::Close) => {
                client.close(b"remote session closed");
                return false;
            }
            Err(TryRecvError::Empty) => return true,
            Err(TryRecvError::Disconnected) => {
                client.close(b"remote control channel closed");
                return false;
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

#[must_use]
pub fn subscribe_region_from_center(center: ChunkCoord, radius: u32) -> SubscribeRegion {
    SubscribeRegion { center, radius }
}
