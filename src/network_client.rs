use std::net::SocketAddr;
use std::time::{SystemTime, UNIX_EPOCH};

use cosmos_core::identity::DisplayName;
use cosmos_net::{
    AUTH_CHALLENGE_BYTES, ClientEndpoint, ClientPacket, EndpointError, ProtocolError, ServerFrame,
    ServerPacket, SessionId, SubscribeRegion,
};
use quinn::{ConnectError, ConnectionError, ReadExactError, RecvStream, SendStream, WriteError};

use crate::identity::LocalIdentity;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteClientConfig {
    pub local_addr: SocketAddr,
    pub server_addr: SocketAddr,
    pub server_name: String,
    pub session: SessionId,
    pub protocol: u32,
    pub display_name: DisplayName,
    pub invitation_code: Option<String>,
}

impl RemoteClientConfig {
    #[must_use]
    pub fn insecure(
        server_addr: SocketAddr,
        server_name: impl Into<String>,
        session: SessionId,
        protocol: u32,
        display_name: DisplayName,
    ) -> Self {
        Self {
            local_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            server_addr,
            server_name: server_name.into(),
            session,
            protocol,
            display_name,
            invitation_code: None,
        }
    }

    #[must_use]
    pub fn insecure_localhost(
        server_addr: SocketAddr,
        session: SessionId,
        protocol: u32,
        display_name: DisplayName,
    ) -> Self {
        Self::insecure(server_addr, "localhost", session, protocol, display_name)
    }
}

#[derive(Debug)]
pub struct RemoteClient {
    endpoint: ClientEndpoint,
    connection: quinn::Connection,
    outbound: SendStream,
    inbound: RecvStream,
    session: SessionId,
}

impl RemoteClient {
    pub async fn connect_insecure(
        identity: &LocalIdentity,
        config: RemoteClientConfig,
    ) -> Result<Self, RemoteClientError> {
        let endpoint = ClientEndpoint::bind_insecure(config.local_addr)?;
        let connection = endpoint
            .endpoint
            .connect(config.server_addr, &config.server_name)?
            .await?;
        let (mut outbound, mut inbound) = connection.accept_bi().await?;
        let challenge = read_frame(&mut inbound).await?.ok_or(
            RemoteClientError::ConnectionClosedDuringHandshake,
        )?;
        let nonce = auth_challenge_nonce(&challenge)?;
        let timestamp_millis = current_unix_millis()?;
        let auth = identity.sign_auth_request(
            config.display_name,
            nonce,
            timestamp_millis,
            config.invitation_code,
        );
        write_packet(
            &mut outbound,
            &ClientPacket::hello(config.session, config.protocol, auth),
        )
        .await?;
        Ok(Self {
            endpoint,
            connection,
            outbound,
            inbound,
            session: config.session,
        })
    }

    #[must_use]
    pub fn session(&self) -> SessionId {
        self.session
    }

    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.endpoint.local_addr
    }

    #[must_use]
    pub fn remote_addr(&self) -> SocketAddr {
        self.connection.remote_address()
    }

    pub async fn send_packet(&mut self, packet: &ClientPacket) -> Result<(), RemoteClientError> {
        write_packet(&mut self.outbound, packet).await
    }

    pub async fn subscribe_region(
        &mut self,
        region: SubscribeRegion,
    ) -> Result<(), RemoteClientError> {
        self.send_packet(&ClientPacket::Subscribe { region }).await
    }

    pub async fn recv_frame(&mut self) -> Result<Option<ServerFrame>, RemoteClientError> {
        read_frame(&mut self.inbound).await
    }

    pub fn close(&self, reason: &[u8]) {
        self.connection.close(0u32.into(), reason);
    }
}

#[derive(Debug, thiserror::Error)]
pub enum RemoteClientError {
    #[error("bind client endpoint: {0}")]
    Endpoint(#[from] EndpointError),
    #[error("start QUIC connect: {0}")]
    Connect(#[from] ConnectError),
    #[error("QUIC connection failed: {0}")]
    Connection(#[from] ConnectionError),
    #[error("failed to read exact bytes: {0}")]
    ReadExact(#[from] ReadExactError),
    #[error("failed to write frame bytes: {0}")]
    Write(#[from] WriteError),
    #[error("decode protocol frame: {0}")]
    Protocol(#[from] ProtocolError),
    #[error("system clock is before unix epoch: {0}")]
    Clock(#[from] std::time::SystemTimeError),
    #[error("server closed connection during handshake")]
    ConnectionClosedDuringHandshake,
    #[error("handshake frame did not contain auth challenge")]
    MissingAuthChallenge,
}

fn auth_challenge_nonce(
    frame: &ServerFrame,
) -> Result<[u8; AUTH_CHALLENGE_BYTES], RemoteClientError> {
    frame
        .chat
        .iter()
        .find_map(|packet| match packet {
            ServerPacket::AuthChallenge { nonce } => Some(*nonce),
            _ => None,
        })
        .ok_or(RemoteClientError::MissingAuthChallenge)
}

async fn read_frame(recv: &mut RecvStream) -> Result<Option<ServerFrame>, RemoteClientError> {
    let Some(bytes) = read_message_bytes(recv).await? else {
        return Ok(None);
    };
    Ok(Some(ServerFrame::decode(&bytes)?))
}

async fn write_packet(
    send: &mut SendStream,
    packet: &ClientPacket,
) -> Result<(), RemoteClientError> {
    write_message_bytes(send, &packet.encode()).await
}

async fn read_message_bytes(recv: &mut RecvStream) -> Result<Option<Vec<u8>>, RemoteClientError> {
    let mut header = [0_u8; 4];
    match recv.read_exact(&mut header).await {
        Ok(()) => {}
        Err(ReadExactError::FinishedEarly(0)) => return Ok(None),
        Err(error) => return Err(RemoteClientError::ReadExact(error)),
    }
    let len = usize::try_from(u32::from_le_bytes(header)).expect("frame length overflowed usize");
    let mut bytes = vec![0_u8; len];
    recv.read_exact(&mut bytes).await?;
    Ok(Some(bytes))
}

async fn write_message_bytes(
    send: &mut SendStream,
    bytes: &[u8],
) -> Result<(), RemoteClientError> {
    let len = u32::try_from(bytes.len()).expect("network frame exceeded u32::MAX");
    send.write_all(&len.to_le_bytes()).await?;
    send.write_all(bytes).await?;
    Ok(())
}

fn current_unix_millis() -> Result<u64, RemoteClientError> {
    let millis = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    Ok(u64::try_from(millis).expect("unix time milliseconds overflowed u64"))
}
