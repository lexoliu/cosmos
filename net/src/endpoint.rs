//! Quinn QUIC server/client endpoints with RFC 9221 Datagrams and multi-stream transport helpers.
//!
//! Transport channel mapping:
//! - **Stream 0 (bidirectional)**: reliable ordered control/events (`ControlFrame`, `ClientPacket`, `TimeSync`).
//! - **Per-chunk unidirectional streams**: reliable unordered distance-prioritized `ChunkDataPacket`s.
//! - **RFC 9221 Unreliable Datagrams**: zero head-of-line blocking entity states and 20 ms Opus voice.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use cosmos_core::coord::ChunkCoord;
use quinn::crypto::rustls::QuicClientConfig;
use quinn::rustls::pki_types::{CertificateDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rcgen::generate_simple_self_signed;
use rustc_hash::FxHashSet;

use crate::protocol::{
    ChunkDataPacket, ClientPacket, ControlFrame, DatagramPacket, FramingError,
    MAX_PREAUTH_FRAME_BYTES, MAX_STREAM_FRAME_BYTES, read_control_frame,
    read_postauth_client_packet, read_preauth_client_packet, recv_chunk_uni_stream, recv_datagram,
    send_chunk_uni_stream, send_datagram, write_client_packet, write_control_frame,
};
use crate::session::DisconnectCode;
use crate::transport::{StreamChannel, StreamRoute};

/// Default RFC 9221 QUIC datagram receive buffer capacity in bytes.
pub const DEFAULT_DATAGRAM_RECV_BUFFER_BYTES: usize = 64 * 1024;

/// Default RFC 9221 QUIC datagram send buffer capacity in bytes.
pub const DEFAULT_DATAGRAM_SEND_BUFFER_BYTES: usize = 64 * 1024;

/// Default maximum concurrent per-chunk unidirectional streams permitted on a connection.
pub const DEFAULT_MAX_CONCURRENT_UNI_STREAMS: u32 = 256;

/// Default maximum concurrent bidirectional control streams permitted on a connection.
pub const DEFAULT_MAX_CONCURRENT_BIDI_STREAMS: u32 = 4;

/// Errors returned while constructing or binding Quinn QUIC endpoints.
#[derive(Debug, thiserror::Error)]
pub enum EndpointError {
    /// Failed to generate runtime self-signed TLS 1.3 certificate via `rcgen`.
    #[error("generate self-signed certificate: {0}")]
    Certificate(#[from] rcgen::Error),
    /// Failed to build Quinn TLS server configuration.
    #[error("build quinn server config: {0}")]
    ServerConfig(#[from] quinn::rustls::Error),
    /// Failed to build Quinn TLS client configuration.
    #[error("build quinn client config: {0}")]
    ClientConfig(#[from] quinn::crypto::rustls::NoInitialCipherSuite),
    /// Failed to bind underlying UDP socket.
    #[error("bind endpoint socket: {0}")]
    Io(#[from] std::io::Error),
}

/// Builds the shared Quinn [`quinn::TransportConfig`] enabling RFC 9221 Datagrams,
/// high-concurrency per-chunk unidirectional streams, and bounded bidirectional streams.
#[must_use]
pub fn cosmos_transport_config() -> Arc<quinn::TransportConfig> {
    let mut transport = quinn::TransportConfig::default();
    transport.datagram_receive_buffer_size(Some(DEFAULT_DATAGRAM_RECV_BUFFER_BYTES));
    transport.datagram_send_buffer_size(DEFAULT_DATAGRAM_SEND_BUFFER_BYTES);
    transport
        .max_concurrent_uni_streams(quinn::VarInt::from_u32(DEFAULT_MAX_CONCURRENT_UNI_STREAMS));
    transport
        .max_concurrent_bidi_streams(quinn::VarInt::from_u32(DEFAULT_MAX_CONCURRENT_BIDI_STREAMS));
    transport.keep_alive_interval(Some(Duration::from_secs(5)));
    if let Ok(idle) = quinn::IdleTimeout::try_from(Duration::from_secs(30)) {
        transport.max_idle_timeout(Some(idle));
    }
    Arc::new(transport)
}

/// Listening QUIC server endpoint bound to a UDP socket.
#[derive(Debug)]
pub struct ServerEndpoint {
    /// Effective local bind address.
    pub bind_addr: SocketAddr,
    /// Underlying Quinn endpoint.
    pub endpoint: quinn::Endpoint,
}

/// Outbound QUIC client endpoint bound to a local UDP socket.
#[derive(Debug)]
pub struct ClientEndpoint {
    /// Effective local socket address.
    pub local_addr: SocketAddr,
    /// Underlying Quinn endpoint.
    pub endpoint: quinn::Endpoint,
}

impl ServerEndpoint {
    /// Binds a QUIC server endpoint with a runtime self-signed TLS 1.3 certificate and
    /// RFC 9221 Datagram + multi-stream transport configuration.
    ///
    /// # Errors
    /// Returns [`EndpointError`] if certificate generation, TLS config, or UDP binding fails.
    pub fn bind(bind_addr: SocketAddr) -> Result<Self, EndpointError> {
        let certified = generate_simple_self_signed(vec!["localhost".to_owned()])?;
        let cert_chain = vec![certified.cert.der().clone()];
        let key = PrivatePkcs8KeyDer::from(certified.signing_key.serialize_der());
        let mut server_config = quinn::ServerConfig::with_single_cert(cert_chain, key.into())?;
        server_config.transport_config(cosmos_transport_config());
        let endpoint = quinn::Endpoint::server(server_config, bind_addr)?;
        let bind_addr = endpoint.local_addr()?;
        Ok(Self {
            bind_addr,
            endpoint,
        })
    }

    /// Returns `route` unchanged (passthrough helper).
    #[must_use]
    pub const fn route_for(&self, route: StreamRoute) -> StreamRoute {
        route
    }

    /// Returns the canonical [`StreamRoute`] for `channel`.
    #[must_use]
    pub const fn route_for_channel(&self, channel: StreamChannel) -> StreamRoute {
        StreamRoute::for_channel(channel)
    }
}

impl ClientEndpoint {
    /// Binds a bare QUIC client endpoint on `local_addr`.
    ///
    /// # Errors
    /// Returns [`EndpointError::Io`] if binding the UDP socket fails.
    pub fn bind(local_addr: SocketAddr) -> Result<Self, EndpointError> {
        let endpoint = quinn::Endpoint::client(local_addr)?;
        let local_addr = endpoint.local_addr()?;
        Ok(Self {
            local_addr,
            endpoint,
        })
    }

    /// Binds a QUIC client endpoint configured for self-signed peer servers (identity is
    /// authenticated inside the encrypted tunnel via Ed25519 challenge-response) with
    /// RFC 9221 Datagrams enabled.
    ///
    /// # Errors
    /// Returns [`EndpointError`] if UDP binding or TLS client configuration fails.
    pub fn bind_insecure(local_addr: SocketAddr) -> Result<Self, EndpointError> {
        let mut client = Self::bind(local_addr)?;
        let mut config = quinn::ClientConfig::new(Arc::new(QuicClientConfig::try_from(
            quinn::rustls::ClientConfig::builder()
                .dangerous()
                .with_custom_certificate_verifier(SkipServerVerification::new())
                .with_no_client_auth(),
        )?));
        config.transport_config(cosmos_transport_config());
        client.endpoint.set_default_client_config(config);
        Ok(client)
    }

    /// Returns `route` unchanged (passthrough helper).
    #[must_use]
    pub const fn route_for(&self, route: StreamRoute) -> StreamRoute {
        route
    }

    /// Returns the canonical [`StreamRoute`] for `channel`.
    #[must_use]
    pub const fn route_for_channel(&self, channel: StreamChannel) -> StreamRoute {
        StreamRoute::for_channel(channel)
    }
}

/// Active multiplexed QUIC peer transport over Stream 0, per-chunk unidirectional streams,
/// and RFC 9221 Unreliable Datagrams.
#[derive(Debug)]
pub struct QuicPeerTransport {
    connection: quinn::Connection,
    control_send: quinn::SendStream,
    control_recv: quinn::RecvStream,
}

impl QuicPeerTransport {
    /// Wraps an established QUIC connection and its Stream 0 bidirectional control streams.
    #[must_use]
    pub const fn new(
        connection: quinn::Connection,
        control_send: quinn::SendStream,
        control_recv: quinn::RecvStream,
    ) -> Self {
        Self {
            connection,
            control_send,
            control_recv,
        }
    }

    /// Opens Stream 0 on the server side (`connection.open_bi()`).
    ///
    /// # Errors
    /// Returns [`FramingError::Connection`] if opening the bidirectional stream fails.
    pub async fn open_server_side(connection: quinn::Connection) -> Result<Self, FramingError> {
        let (control_send, control_recv) = connection.open_bi().await?;
        Ok(Self::new(connection, control_send, control_recv))
    }

    /// Accepts Stream 0 on the client side (`connection.accept_bi()`).
    ///
    /// # Errors
    /// Returns [`FramingError::Connection`] if accepting the bidirectional stream fails.
    pub async fn accept_client_side(connection: quinn::Connection) -> Result<Self, FramingError> {
        let (control_send, control_recv) = connection.accept_bi().await?;
        Ok(Self::new(connection, control_send, control_recv))
    }

    /// Returns a reference to the underlying `quinn::Connection`.
    #[must_use]
    pub const fn connection(&self) -> &quinn::Connection {
        &self.connection
    }

    /// Returns the negotiated RFC 9221 maximum datagram payload size, if supported.
    #[must_use]
    pub fn max_datagram_size(&self) -> Option<usize> {
        self.connection.max_datagram_size()
    }

    /// Reads a pre-auth [`ClientPacket`] bounded by [`MAX_PREAUTH_FRAME_BYTES`].
    ///
    /// # Errors
    /// Returns [`FramingError`] if the frame is oversized, truncated, unreadable, or invalid.
    pub async fn recv_preauth_client_packet(
        &mut self,
    ) -> Result<Option<ClientPacket>, FramingError> {
        read_preauth_client_packet(&mut self.control_recv).await
    }

    /// Reads a post-auth [`ClientPacket`] bounded by [`MAX_STREAM_FRAME_BYTES`].
    ///
    /// # Errors
    /// Returns [`FramingError`] if the frame is oversized, truncated, unreadable, or invalid.
    pub async fn recv_postauth_client_packet(
        &mut self,
    ) -> Result<Option<ClientPacket>, FramingError> {
        read_postauth_client_packet(&mut self.control_recv).await
    }

    /// Sends a [`ClientPacket`] on Stream 0.
    ///
    /// # Errors
    /// Returns [`FramingError`] if the packet exceeds `max_bytes` or writing fails.
    pub async fn send_client_packet(
        &mut self,
        packet: &ClientPacket,
        max_bytes: usize,
    ) -> Result<(), FramingError> {
        write_client_packet(&mut self.control_send, packet, max_bytes).await
    }

    /// Sends a coalesced reliable [`ControlFrame`] on Stream 0.
    ///
    /// # Errors
    /// Returns [`FramingError`] if the frame exceeds [`MAX_STREAM_FRAME_BYTES`] or writing fails.
    pub async fn send_control_frame(&mut self, frame: &ControlFrame) -> Result<(), FramingError> {
        write_control_frame(&mut self.control_send, frame, MAX_STREAM_FRAME_BYTES).await
    }

    /// Receives a coalesced reliable [`ControlFrame`] on Stream 0.
    ///
    /// # Errors
    /// Returns [`FramingError`] if reading or decoding fails.
    pub async fn recv_control_frame(&mut self) -> Result<Option<ControlFrame>, FramingError> {
        read_control_frame(&mut self.control_recv, MAX_STREAM_FRAME_BYTES).await
    }

    /// Sends a pre-authentication [`ControlFrame`] (bounded by [`MAX_PREAUTH_FRAME_BYTES`]).
    ///
    /// # Errors
    /// Returns [`FramingError`] if the frame exceeds [`MAX_PREAUTH_FRAME_BYTES`] or writing fails.
    pub async fn send_preauth_control_frame(
        &mut self,
        frame: &ControlFrame,
    ) -> Result<(), FramingError> {
        write_control_frame(&mut self.control_send, frame, MAX_PREAUTH_FRAME_BYTES).await
    }

    /// Receives a pre-authentication [`ControlFrame`] (bounded by [`MAX_PREAUTH_FRAME_BYTES`]).
    ///
    /// # Errors
    /// Returns [`FramingError`] if reading, bounds validation, or decoding fails.
    pub async fn recv_preauth_control_frame(
        &mut self,
    ) -> Result<Option<ControlFrame>, FramingError> {
        read_control_frame(&mut self.control_recv, MAX_PREAUTH_FRAME_BYTES).await
    }

    /// Streams a single compressed chunk on a dedicated server->client unidirectional QUIC stream.
    ///
    /// # Errors
    /// Returns [`FramingError`] if opening or writing the unidirectional stream fails.
    pub async fn send_chunk(&self, chunk: &ChunkDataPacket) -> Result<(), FramingError> {
        send_chunk_uni_stream(&self.connection, chunk).await
    }

    /// Accepts the next incoming per-chunk unidirectional QUIC stream and decodes its chunk packet.
    ///
    /// # Errors
    /// Returns [`FramingError`] if accepting, reading, or decoding the chunk stream fails.
    pub async fn accept_chunk(&self) -> Result<ChunkDataPacket, FramingError> {
        let mut recv = self.connection.accept_uni().await?;
        recv_chunk_uni_stream(&mut recv).await
    }

    /// Sends an unreliable entity state or Opus voice frame via an RFC 9221 QUIC Datagram.
    ///
    /// # Errors
    /// Returns [`FramingError`] if datagrams are unsupported, bounds fail, or queuing fails.
    pub fn send_datagram(&self, packet: &DatagramPacket) -> Result<(), FramingError> {
        send_datagram(&self.connection, packet)
    }

    /// Receives an unreliable RFC 9221 QUIC Datagram.
    ///
    /// # Errors
    /// Returns [`FramingError`] if receiving, bounds validation, or decoding fails.
    pub async fn recv_datagram(&self) -> Result<DatagramPacket, FramingError> {
        recv_datagram(&self.connection).await
    }

    /// Closes the QUIC connection cleanly with a typed [`DisconnectCode`].
    pub fn close(&self, code: DisconnectCode, reason: &[u8]) {
        self.connection.close(code.as_varint(), reason);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrioritizedChunk {
    distance_sq: u64,
    coord: ChunkCoord,
}

impl Ord for PrioritizedChunk {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order so `BinaryHeap` pops the smallest distance first, with deterministic
        // coordinate tie-breaking.
        other
            .distance_sq
            .cmp(&self.distance_sq)
            .then_with(|| other.coord.x.cmp(&self.coord.x))
            .then_with(|| other.coord.y.cmp(&self.coord.y))
            .then_with(|| other.coord.z.cmp(&self.coord.z))
    }
}

impl PartialOrd for PrioritizedChunk {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Distance-prioritized per-client chunk transmission queue for unidirectional QUIC streams.
///
/// Closer chunks are popped first, duplicate coordinates are suppressed, and chunks that fall
/// outside the client's view sphere when the player moves are dropped before transmission.
#[derive(Debug)]
pub struct ChunkStreamQueue {
    center: ChunkCoord,
    radius: u32,
    queued: FxHashSet<ChunkCoord>,
    heap: BinaryHeap<PrioritizedChunk>,
}

impl ChunkStreamQueue {
    /// Creates an empty queue centered at `center` with spherical chunk `radius`.
    #[must_use]
    pub fn new(center: ChunkCoord, radius: u32) -> Self {
        Self {
            center,
            radius,
            queued: FxHashSet::default(),
            heap: BinaryHeap::new(),
        }
    }

    /// Updates the player's chunk center and radius, re-prioritizing queued chunks and pruning
    /// any chunk that moved outside the view sphere.
    pub fn update_region(&mut self, center: ChunkCoord, radius: u32) {
        self.center = center;
        self.radius = radius;
        let radius_sq = u64::from(radius).saturating_mul(u64::from(radius));
        let mut rebuilt = BinaryHeap::with_capacity(self.queued.len());
        self.queued.retain(|&coord| {
            let dist_sq = chunk_distance_sq(center, coord);
            if dist_sq <= radius_sq {
                rebuilt.push(PrioritizedChunk {
                    distance_sq: dist_sq,
                    coord,
                });
                true
            } else {
                false
            }
        });
        self.heap = rebuilt;
    }

    /// Enqueues a chunk coordinate if it lies within the current view sphere and is not already queued.
    pub fn enqueue(&mut self, coord: ChunkCoord) -> bool {
        let radius_sq = u64::from(self.radius).saturating_mul(u64::from(self.radius));
        let dist_sq = chunk_distance_sq(self.center, coord);
        if dist_sq > radius_sq || !self.queued.insert(coord) {
            return false;
        }
        self.heap.push(PrioritizedChunk {
            distance_sq: dist_sq,
            coord,
        });
        true
    }

    /// Pops the closest pending chunk coordinate.
    pub fn pop_nearest(&mut self) -> Option<ChunkCoord> {
        while let Some(entry) = self.heap.pop() {
            if self.queued.remove(&entry.coord) {
                return Some(entry.coord);
            }
        }
        None
    }

    /// Returns the number of chunks currently waiting in the queue.
    #[must_use]
    pub fn len(&self) -> usize {
        self.queued.len()
    }

    /// Returns `true` when no chunks are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queued.is_empty()
    }
}

/// Computes squared Euclidean distance between two chunk coordinates without signed overflow.
#[must_use]
pub fn chunk_distance_sq(a: ChunkCoord, b: ChunkCoord) -> u64 {
    let dx = i64::from(a.x) - i64::from(b.x);
    let dy = i64::from(a.y) - i64::from(b.y);
    let dz = i64::from(a.z) - i64::from(b.z);
    dx.unsigned_abs()
        .saturating_mul(dx.unsigned_abs())
        .saturating_add(dy.unsigned_abs().saturating_mul(dy.unsigned_abs()))
        .saturating_add(dz.unsigned_abs().saturating_mul(dz.unsigned_abs()))
}

#[derive(Debug)]
struct SkipServerVerification(Arc<quinn::rustls::crypto::CryptoProvider>);

impl SkipServerVerification {
    fn new() -> Arc<Self> {
        Arc::new(Self(Arc::new(
            quinn::rustls::crypto::ring::default_provider(),
        )))
    }
}

impl quinn::rustls::client::danger::ServerCertVerifier for SkipServerVerification {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp: &[u8],
        _now: UnixTime,
    ) -> Result<quinn::rustls::client::danger::ServerCertVerified, quinn::rustls::Error> {
        Ok(quinn::rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &quinn::rustls::DigitallySignedStruct,
    ) -> Result<quinn::rustls::client::danger::HandshakeSignatureValid, quinn::rustls::Error> {
        quinn::rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &quinn::rustls::DigitallySignedStruct,
    ) -> Result<quinn::rustls::client::danger::HandshakeSignatureValid, quinn::rustls::Error> {
        quinn::rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<quinn::rustls::SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::ChunkCoord;

    use super::ChunkStreamQueue;
    use crate::{StreamChannel, StreamRoute};

    #[test]
    fn route_passthrough_is_stable() {
        let route = StreamRoute::for_channel(StreamChannel::ChunkData);
        assert_eq!(route.stream_index, 1);
        assert_eq!(route.channel, StreamChannel::ChunkData);
    }

    #[test]
    fn route_helper_matches_channel_mapping() {
        let route = StreamRoute::for_channel(StreamChannel::Voice);
        assert_eq!(route.stream_index, 2);
        assert_eq!(route.channel, StreamChannel::Voice);
    }

    #[test]
    fn chunk_stream_queue_pops_nearest_first_and_prunes_on_move() {
        let origin = ChunkCoord { x: 0, y: 0, z: 0 };
        let mut queue = ChunkStreamQueue::new(origin, 4);
        assert!(queue.enqueue(ChunkCoord { x: 3, y: 0, z: 0 }));
        assert!(queue.enqueue(ChunkCoord { x: 1, y: 0, z: 0 }));
        assert!(queue.enqueue(ChunkCoord { x: 0, y: 0, z: 0 }));
        assert!(!queue.enqueue(ChunkCoord { x: 10, y: 0, z: 0 })); // out of sphere

        assert_eq!(queue.pop_nearest(), Some(ChunkCoord { x: 0, y: 0, z: 0 }));
        assert_eq!(queue.pop_nearest(), Some(ChunkCoord { x: 1, y: 0, z: 0 }));

        // Move center far away so (3,0,0) is pruned.
        queue.update_region(ChunkCoord { x: 20, y: 0, z: 0 }, 4);
        assert!(queue.is_empty());
        assert_eq!(queue.pop_nearest(), None);
    }
}
