//! Zero-panic bounded stream and datagram framing for QUIC connections.
//!
//! Enforces strict pre-authentication (`MAX_PREAUTH_FRAME_BYTES`) and
//! post-authentication (`MAX_STREAM_FRAME_BYTES`) payload limits **before**
//! allocating receive buffers so untrusted length headers can never OOM or panic
//! the server or client.

use std::future::poll_fn;
use std::pin::Pin;

use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

use crate::protocol::{
    ChunkDataPacket, ClientPacket, ControlFrame, DatagramPacket, ProtocolError, ServerFrame,
};

/// Maximum frame payload size allowed prior to Ed25519 authentication (4 KiB).
pub const MAX_PREAUTH_FRAME_BYTES: usize = 4 * 1024;

/// Maximum stream frame payload size allowed after authentication (4 MiB).
pub const MAX_STREAM_FRAME_BYTES: usize = 4 * 1024 * 1024;

/// Maximum uncompressed chunk snapshot size allowed during LZ4 decode (2 MiB).
pub const MAX_CHUNK_UNCOMPRESSED_BYTES: usize = 2 * 1024 * 1024;

/// Safe MTU-aligned maximum QUIC unreliable datagram payload size (bytes).
pub const MAX_DATAGRAM_BYTES: usize = 1_200;

/// Maximum Opus 20 ms voice frame payload size (bytes).
pub const MAX_VOICE_FRAME_BYTES: usize = 1_024;

/// Typed errors raised while reading or writing bounded network frames and datagrams.
#[derive(Debug, thiserror::Error)]
pub enum FramingError {
    /// Declared frame length exceeds the active security bound before allocation.
    #[error("frame length {len} bytes exceeds maximum allowed {max} bytes")]
    FrameTooLarge {
        /// Untrusted or outbound byte count.
        len: usize,
        /// Active maximum byte limit.
        max: usize,
    },
    /// Frame header declared zero payload bytes.
    #[error("frame length header must be non-zero")]
    EmptyFrame,
    /// Stream ended mid-header or mid-payload.
    #[error("unexpected EOF while reading frame")]
    UnexpectedEof,
    /// QUIC stream read failed.
    #[error("read from QUIC stream: {0}")]
    QuicRead(#[from] quinn::ReadExactError),
    /// QUIC stream write failed.
    #[error("write to QUIC stream: {0}")]
    QuicWrite(#[from] quinn::WriteError),
    /// QUIC connection failed.
    #[error("QUIC connection error: {0}")]
    Connection(#[from] quinn::ConnectionError),
    /// RFC 9221 QUIC Datagrams were not negotiated by the peer.
    #[error("peer does not support RFC 9221 QUIC Datagrams")]
    DatagramsUnsupported,
    /// Outbound datagram exceeds the connection's negotiated MTU limit.
    #[error("datagram length {len} bytes exceeds maximum {max} bytes")]
    DatagramTooLarge {
        /// Encoded datagram payload length.
        len: usize,
        /// Effective maximum datagram length.
        max: usize,
    },
    /// Failed to queue an RFC 9221 QUIC Datagram for transmission.
    #[error("send QUIC datagram: {0}")]
    DatagramSend(#[from] quinn::SendDatagramError),
    /// Generic async I/O failure.
    #[error("stream I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Decoded payload violated the wire protocol.
    #[error("protocol error: {0}")]
    Protocol(#[from] ProtocolError),
}

/// Validates a 4-byte little-endian length prefix against `max_bytes` prior to allocation.
///
/// # Errors
/// Returns [`FramingError::EmptyFrame`] for zero length or [`FramingError::FrameTooLarge`]
/// when the declared byte count exceeds `max_bytes`.
pub fn validate_frame_header(header: [u8; 4], max_bytes: usize) -> Result<usize, FramingError> {
    let raw_len = u32::from_le_bytes(header);
    if raw_len == 0 {
        return Err(FramingError::EmptyFrame);
    }
    let len = usize::try_from(raw_len).map_err(|_| FramingError::FrameTooLarge {
        len: usize::MAX,
        max: max_bytes,
    })?;
    if len > max_bytes {
        return Err(FramingError::FrameTooLarge {
            len,
            max: max_bytes,
        });
    }
    Ok(len)
}

/// Reads a single length-prefixed frame from a QUIC receive stream, enforcing `max_bytes`
/// before allocating any buffer.
///
/// Returns `Ok(None)` when the peer cleanly closed the stream at a frame boundary.
///
/// # Errors
/// Returns [`FramingError`] on oversized/empty header, unexpected EOF, or QUIC stream read failure.
pub async fn read_quic_frame(
    recv: &mut quinn::RecvStream,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, FramingError> {
    let mut header = [0_u8; 4];
    match recv.read_exact(&mut header).await {
        Ok(()) => {}
        Err(quinn::ReadExactError::FinishedEarly(0)) => return Ok(None),
        Err(quinn::ReadExactError::FinishedEarly(_)) => return Err(FramingError::UnexpectedEof),
        Err(error) => return Err(FramingError::QuicRead(error)),
    }
    let len = validate_frame_header(header, max_bytes)?;
    let mut payload = vec![0_u8; len];
    match recv.read_exact(&mut payload).await {
        Ok(()) => Ok(Some(payload)),
        Err(quinn::ReadExactError::FinishedEarly(_)) => Err(FramingError::UnexpectedEof),
        Err(error) => Err(FramingError::QuicRead(error)),
    }
}

/// Writes a single length-prefixed frame to a QUIC send stream, enforcing `max_bytes`.
///
/// # Errors
/// Returns [`FramingError`] on empty/oversized payload or QUIC stream write failure.
pub async fn write_quic_frame(
    send: &mut quinn::SendStream,
    bytes: &[u8],
    max_bytes: usize,
) -> Result<(), FramingError> {
    if bytes.is_empty() {
        return Err(FramingError::EmptyFrame);
    }
    if bytes.len() > max_bytes {
        return Err(FramingError::FrameTooLarge {
            len: bytes.len(),
            max: max_bytes,
        });
    }
    let len = u32::try_from(bytes.len()).map_err(|_| FramingError::FrameTooLarge {
        len: bytes.len(),
        max: max_bytes,
    })?;
    send.write_all(&len.to_le_bytes()).await?;
    send.write_all(bytes).await?;
    Ok(())
}

async fn poll_read_exact<R: AsyncRead + Unpin>(
    reader: &mut R,
    buf: &mut [u8],
) -> Result<usize, std::io::Error> {
    let mut filled = 0;
    while filled < buf.len() {
        let mut read_buf = ReadBuf::new(&mut buf[filled..]);
        let res = poll_fn(|cx| Pin::new(&mut *reader).poll_read(cx, &mut read_buf)).await;
        res?;
        let n = read_buf.filled().len();
        if n == 0 {
            return Ok(filled);
        }
        filled += n;
    }
    Ok(filled)
}

async fn poll_write_all<W: AsyncWrite + Unpin>(
    writer: &mut W,
    buf: &[u8],
) -> Result<(), std::io::Error> {
    let mut written = 0;
    while written < buf.len() {
        let n = poll_fn(|cx| Pin::new(&mut *writer).poll_write(cx, &buf[written..])).await?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "failed to write whole frame buffer",
            ));
        }
        written += n;
    }
    poll_fn(|cx| Pin::new(&mut *writer).poll_flush(cx)).await?;
    Ok(())
}

/// Reads a bounded length-prefixed frame from any [`AsyncRead`] source.
///
/// Returns `Ok(None)` on clean EOF at a frame boundary. Never allocates more than `max_bytes`.
///
/// # Errors
/// Returns [`FramingError`] on oversized/empty header, unexpected EOF, or underlying I/O error.
pub async fn read_bounded_frame<R>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, FramingError>
where
    R: AsyncRead + Unpin,
{
    let mut header = [0_u8; 4];
    let header_read = poll_read_exact(reader, &mut header).await?;
    if header_read == 0 {
        return Ok(None);
    }
    if header_read < header.len() {
        return Err(FramingError::UnexpectedEof);
    }
    let len = validate_frame_header(header, max_bytes)?;
    let mut payload = vec![0_u8; len];
    let payload_read = poll_read_exact(reader, &mut payload).await?;
    if payload_read < len {
        return Err(FramingError::UnexpectedEof);
    }
    Ok(Some(payload))
}

/// Writes a bounded length-prefixed frame to any [`AsyncWrite`] sink.
///
/// # Errors
/// Returns [`FramingError`] on empty/oversized payload or underlying I/O error.
pub async fn write_bounded_frame<W>(
    writer: &mut W,
    bytes: &[u8],
    max_bytes: usize,
) -> Result<(), FramingError>
where
    W: AsyncWrite + Unpin,
{
    if bytes.is_empty() {
        return Err(FramingError::EmptyFrame);
    }
    if bytes.len() > max_bytes {
        return Err(FramingError::FrameTooLarge {
            len: bytes.len(),
            max: max_bytes,
        });
    }
    let len = u32::try_from(bytes.len()).map_err(|_| FramingError::FrameTooLarge {
        len: bytes.len(),
        max: max_bytes,
    })?;
    poll_write_all(writer, &len.to_le_bytes()).await?;
    poll_write_all(writer, bytes).await?;
    Ok(())
}

/// Reads a pre-authentication [`ClientPacket`] bounded by [`MAX_PREAUTH_FRAME_BYTES`].
///
/// # Errors
/// Returns [`FramingError`] on framing violation or packet decode error.
pub async fn read_preauth_client_packet(
    recv: &mut quinn::RecvStream,
) -> Result<Option<ClientPacket>, FramingError> {
    let Some(bytes) = read_quic_frame(recv, MAX_PREAUTH_FRAME_BYTES).await? else {
        return Ok(None);
    };
    Ok(Some(ClientPacket::decode(&bytes)?))
}

/// Reads a post-authentication [`ClientPacket`] bounded by [`MAX_STREAM_FRAME_BYTES`].
///
/// # Errors
/// Returns [`FramingError`] on framing violation or packet decode error.
pub async fn read_postauth_client_packet(
    recv: &mut quinn::RecvStream,
) -> Result<Option<ClientPacket>, FramingError> {
    let Some(bytes) = read_quic_frame(recv, MAX_STREAM_FRAME_BYTES).await? else {
        return Ok(None);
    };
    Ok(Some(ClientPacket::decode(&bytes)?))
}

/// Writes a [`ClientPacket`] onto Stream 0 with bounded framing.
///
/// # Errors
/// Returns [`FramingError`] if the encoded packet exceeds `max_bytes` or writing fails.
pub async fn write_client_packet(
    send: &mut quinn::SendStream,
    packet: &ClientPacket,
    max_bytes: usize,
) -> Result<(), FramingError> {
    write_quic_frame(send, &packet.encode(), max_bytes).await
}

/// Reads a [`ServerFrame`] from Stream 0 bounded by `max_bytes`.
///
/// # Errors
/// Returns [`FramingError`] on framing violation or frame decode error.
pub async fn read_server_frame(
    recv: &mut quinn::RecvStream,
    max_bytes: usize,
) -> Result<Option<ServerFrame>, FramingError> {
    let Some(bytes) = read_quic_frame(recv, max_bytes).await? else {
        return Ok(None);
    };
    Ok(Some(ServerFrame::decode(&bytes)?))
}

/// Writes a [`ServerFrame`] onto Stream 0 bounded by `max_bytes`.
///
/// # Errors
/// Returns [`FramingError`] if the encoded frame exceeds `max_bytes` or writing fails.
pub async fn write_server_frame(
    send: &mut quinn::SendStream,
    frame: &ServerFrame,
    max_bytes: usize,
) -> Result<(), FramingError> {
    write_quic_frame(send, &frame.encode(), max_bytes).await
}

/// Reads a coalesced Stream 0 [`ControlFrame`] bounded by `max_bytes`.
///
/// # Errors
/// Returns [`FramingError`] on framing violation or control frame decode error.
pub async fn read_control_frame(
    recv: &mut quinn::RecvStream,
    max_bytes: usize,
) -> Result<Option<ControlFrame>, FramingError> {
    let Some(bytes) = read_quic_frame(recv, max_bytes).await? else {
        return Ok(None);
    };
    Ok(Some(ControlFrame::decode(&bytes)?))
}

/// Writes a coalesced Stream 0 [`ControlFrame`] bounded by `max_bytes`.
///
/// # Errors
/// Returns [`FramingError`] if the encoded control frame exceeds `max_bytes` or writing fails.
pub async fn write_control_frame(
    send: &mut quinn::SendStream,
    frame: &ControlFrame,
    max_bytes: usize,
) -> Result<(), FramingError> {
    write_quic_frame(send, &frame.encode(), max_bytes).await
}

/// Sends a single compressed chunk payload on a dedicated server->client unidirectional QUIC stream.
///
/// # Errors
/// Returns [`FramingError`] if opening or writing the unidirectional stream fails.
pub async fn send_chunk_uni_stream(
    connection: &quinn::Connection,
    chunk: &ChunkDataPacket,
) -> Result<(), FramingError> {
    let mut send = connection.open_uni().await?;
    let encoded = chunk.encode();
    write_quic_frame(&mut send, &encoded, MAX_STREAM_FRAME_BYTES).await?;
    let _ = send.finish();
    Ok(())
}

/// Receives a single compressed chunk payload from a per-chunk unidirectional QUIC stream.
///
/// # Errors
/// Returns [`FramingError`] on unexpected EOF, bounds violation, or chunk decode failure.
pub async fn recv_chunk_uni_stream(
    recv: &mut quinn::RecvStream,
) -> Result<ChunkDataPacket, FramingError> {
    let bytes = read_quic_frame(recv, MAX_STREAM_FRAME_BYTES)
        .await?
        .ok_or(FramingError::UnexpectedEof)?;
    Ok(ChunkDataPacket::decode(&bytes)?)
}

/// Sends a real-time entity or Opus voice payload via an RFC 9221 QUIC Unreliable Datagram.
///
/// # Errors
/// Returns [`FramingError`] if datagrams are unsupported, bounds fail, or sending fails.
pub fn send_datagram(
    connection: &quinn::Connection,
    packet: &DatagramPacket,
) -> Result<(), FramingError> {
    let peer_max = connection
        .max_datagram_size()
        .ok_or(FramingError::DatagramsUnsupported)?;
    let max_bytes = peer_max.min(MAX_DATAGRAM_BYTES);
    packet.validate_bounds()?;
    let encoded = packet.encode();
    if encoded.len() > max_bytes {
        return Err(FramingError::DatagramTooLarge {
            len: encoded.len(),
            max: max_bytes,
        });
    }
    connection.send_datagram(encoded.into())?;
    Ok(())
}

/// Receives and decodes a real-time RFC 9221 QUIC Unreliable Datagram.
///
/// # Errors
/// Returns [`FramingError`] on empty/oversized datagram, connection failure, or decode error.
pub async fn recv_datagram(connection: &quinn::Connection) -> Result<DatagramPacket, FramingError> {
    let bytes = connection.read_datagram().await?;
    if bytes.is_empty() {
        return Err(FramingError::EmptyFrame);
    }
    if bytes.len() > MAX_DATAGRAM_BYTES {
        return Err(FramingError::DatagramTooLarge {
            len: bytes.len(),
            max: MAX_DATAGRAM_BYTES,
        });
    }
    let packet = DatagramPacket::decode(&bytes)?;
    packet.validate_bounds()?;
    Ok(packet)
}

#[cfg(test)]
mod tests {
    use super::{
        FramingError, MAX_PREAUTH_FRAME_BYTES, MAX_STREAM_FRAME_BYTES, read_bounded_frame,
        validate_frame_header, write_bounded_frame,
    };

    #[test]
    fn rejects_4gib_header_before_allocating() {
        let header = u32::MAX.to_le_bytes();
        let err = validate_frame_header(header, MAX_PREAUTH_FRAME_BYTES)
            .expect_err("4 GiB frame must be rejected immediately");
        assert!(matches!(
            err,
            FramingError::FrameTooLarge {
                max: MAX_PREAUTH_FRAME_BYTES,
                ..
            }
        ));
    }

    #[test]
    fn rejects_zero_length_header() {
        let err = validate_frame_header(0_u32.to_le_bytes(), MAX_STREAM_FRAME_BYTES)
            .expect_err("zero-length header must be rejected");
        assert!(matches!(err, FramingError::EmptyFrame));
    }

    #[tokio::test]
    async fn async_bounded_reader_rejects_oversized_and_truncated_frames() {
        // 4 KiB + 1 byte declared length with no body — must fail on header check without OOM.
        let oversized = u32::try_from(MAX_PREAUTH_FRAME_BYTES + 1)
            .expect("fits u32")
            .to_le_bytes();
        let mut cursor: &[u8] = &oversized;
        let err = read_bounded_frame(&mut cursor, MAX_PREAUTH_FRAME_BYTES)
            .await
            .expect_err("pre-auth limit enforced");
        assert!(matches!(err, FramingError::FrameTooLarge { .. }));

        // Truncated body
        let mut truncated = Vec::new();
        truncated.extend_from_slice(&16_u32.to_le_bytes());
        truncated.extend_from_slice(&[1, 2, 3, 4]);
        let mut cursor: &[u8] = &truncated;
        let err = read_bounded_frame(&mut cursor, MAX_PREAUTH_FRAME_BYTES)
            .await
            .expect_err("truncated payload rejected");
        assert!(matches!(err, FramingError::UnexpectedEof));

        // Clean round-trip
        let mut buf = Vec::new();
        write_bounded_frame(&mut buf, b"cosmos-frame", MAX_PREAUTH_FRAME_BYTES)
            .await
            .expect("write bounded frame");
        let mut cursor: &[u8] = &buf;
        let decoded = read_bounded_frame(&mut cursor, MAX_PREAUTH_FRAME_BYTES)
            .await
            .expect("read bounded frame")
            .expect("frame present");
        assert_eq!(decoded, b"cosmos-frame");
        assert!(
            read_bounded_frame(&mut cursor, MAX_PREAUTH_FRAME_BYTES)
                .await
                .expect("clean eof")
                .is_none()
        );
    }
}
