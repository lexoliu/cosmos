use std::net::SocketAddr;

use anyhow::Context;
use rcgen::generate_simple_self_signed;

use crate::transport::{StreamChannel, StreamRoute};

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
    pub fn bind(bind_addr: SocketAddr) -> anyhow::Result<Self> {
        let certified = generate_simple_self_signed(vec!["localhost".to_owned()])
            .context("generate self-signed cert")?;
        let server_config = quinn::ServerConfig::with_single_cert(
            vec![certified.cert.der().clone()],
            certified.signing_key.into(),
        )
        .context("build quinn server config")?;
        let endpoint = quinn::Endpoint::server(server_config, bind_addr)?;
        Ok(Self { bind_addr, endpoint })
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
    pub fn bind(local_addr: SocketAddr) -> anyhow::Result<Self> {
        let endpoint = quinn::Endpoint::client(local_addr)?;
        Ok(Self { local_addr, endpoint })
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
