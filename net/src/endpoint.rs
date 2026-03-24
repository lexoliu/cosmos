use std::net::SocketAddr;
use std::sync::Arc;

use quinn::crypto::rustls::QuicClientConfig;
use quinn::rustls::pki_types::{
    CertificateDer, PrivatePkcs8KeyDer, ServerName, UnixTime,
};
use rcgen::generate_simple_self_signed;

use crate::transport::{StreamChannel, StreamRoute};

#[derive(Debug, thiserror::Error)]
pub enum EndpointError {
    #[error("generate self-signed certificate: {0}")]
    Certificate(#[from] rcgen::Error),
    #[error("build quinn server config: {0}")]
    ServerConfig(#[from] quinn::rustls::Error),
    #[error("build quinn client config: {0}")]
    ClientConfig(#[from] quinn::crypto::rustls::NoInitialCipherSuite),
    #[error("bind endpoint socket: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug)]
pub struct ServerEndpoint {
    pub bind_addr: SocketAddr,
    pub endpoint: quinn::Endpoint,
}

#[derive(Debug)]
pub struct ClientEndpoint {
    pub local_addr: SocketAddr,
    pub endpoint: quinn::Endpoint,
}

impl ServerEndpoint {
    pub fn bind(bind_addr: SocketAddr) -> Result<Self, EndpointError> {
        let certified = generate_simple_self_signed(vec!["localhost".to_owned()])?;
        let cert_chain = vec![CertificateDer::from(certified.cert.der().clone())];
        let key = PrivatePkcs8KeyDer::from(certified.signing_key.serialize_der());
        let server_config = quinn::ServerConfig::with_single_cert(cert_chain, key.into())?;
        let endpoint = quinn::Endpoint::server(server_config, bind_addr)?;
        let bind_addr = endpoint.local_addr()?;
        Ok(Self {
            bind_addr,
            endpoint,
        })
    }

    #[must_use]
    pub fn route_for(&self, route: StreamRoute) -> StreamRoute {
        route
    }

    #[must_use]
    pub fn route_for_channel(&self, channel: StreamChannel) -> StreamRoute {
        StreamRoute::for_channel(channel)
    }
}

impl ClientEndpoint {
    pub fn bind(local_addr: SocketAddr) -> Result<Self, EndpointError> {
        let endpoint = quinn::Endpoint::client(local_addr)?;
        let local_addr = endpoint.local_addr()?;
        Ok(Self {
            local_addr,
            endpoint,
        })
    }

    pub fn bind_insecure(local_addr: SocketAddr) -> Result<Self, EndpointError> {
        let mut client = Self::bind(local_addr)?;
        let config = quinn::ClientConfig::new(Arc::new(QuicClientConfig::try_from(
            quinn::rustls::ClientConfig::builder()
                .dangerous()
                .with_custom_certificate_verifier(SkipServerVerification::new())
                .with_no_client_auth(),
        )?));
        client.endpoint.set_default_client_config(config);
        Ok(client)
    }

    #[must_use]
    pub fn route_for(&self, route: StreamRoute) -> StreamRoute {
        route
    }

    #[must_use]
    pub fn route_for_channel(&self, channel: StreamChannel) -> StreamRoute {
        StreamRoute::for_channel(channel)
    }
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
}
