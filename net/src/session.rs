//! Zero-panic connection handshake, session registry, and QUIC disconnect codes.
//!
//! All untrusted client protocol mistakes — unexpected pre-auth packets, duplicate `Hello`
//! frames, colliding `SessionId` claims, expired timestamps, invalid signatures, or oversized
//! frames — convert into typed [`HandshakeError`] values and deterministic [`DisconnectCode`]s
//! so no peer can ever panic the server.

use cosmos_core::identity::SignedPlayerIdentity;
use rand_core::{OsRng, RngCore};
use rustc_hash::FxHashMap;

use crate::access::{AccessDeniedReason, ServerAccessConfig};
use crate::protocol::{
    AUTH_CHALLENGE_BYTES, AuthError, AuthTimestampPolicy, ClientPacket, FramingError, PlayerId,
    PlayerPublicKey, SessionId,
};

/// Application-level QUIC `CONNECTION_CLOSE` error codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum DisconnectCode {
    /// Normal graceful disconnect.
    Normal = 0,
    /// Unrecoverable protocol violation (e.g., unexpected pre-auth packet or malformed payload).
    ProtocolViolation = 1,
    /// Authentication or authorization failure.
    AuthFailed = 2,
    /// Frame exceeded pre-auth or post-auth byte limit.
    FrameTooLarge = 3,
    /// Authenticated peer sent a duplicate `Hello`.
    DuplicateHello = 4,
    /// Peer attempted to claim an already active `SessionId`.
    SessionCollision = 5,
    /// Peer's 32-byte Ed25519 key is banned.
    Banned = 6,
    /// Peer exceeded rate limits or anti-cheat anomaly threshold.
    AntiCheatViolation = 7,
}

impl DisconnectCode {
    /// Converts this code into a Quinn `VarInt` for `quinn::Connection::close`.
    #[must_use]
    pub const fn as_varint(self) -> quinn::VarInt {
        quinn::VarInt::from_u32(self as u32)
    }
}

/// Typed zero-panic errors raised during connection handshake and session lifecycle management.
#[derive(Debug, thiserror::Error)]
pub enum HandshakeError {
    /// Client closed the control stream before completing the `Hello` handshake.
    #[error("client closed connection before completing Hello handshake")]
    ConnectionClosedBeforeHello,
    /// Client sent a non-`Hello` packet while awaiting authentication.
    #[error("expected ClientPacket::Hello during handshake, got {got}")]
    ExpectedHello {
        /// Variant name of the unexpected packet.
        got: &'static str,
    },
    /// Authenticated client sent a second `Hello` packet.
    #[error("duplicate Hello received for authenticated session {session:?}")]
    DuplicateHello {
        /// Active session ID.
        session: SessionId,
    },
    /// Client requested an incompatible protocol version.
    #[error("protocol version mismatch: server expects {expected}, client sent {actual}")]
    ProtocolVersionMismatch {
        /// Server protocol version.
        expected: u32,
        /// Client protocol version.
        actual: u32,
    },
    /// Another active connection already owns the requested `SessionId`.
    #[error("session ID {session:?} is already active")]
    SessionIdCollision {
        /// Colliding session ID.
        session: SessionId,
    },
    /// Ed25519 signature or challenge timestamp freshness check failed.
    #[error("authentication failed: {0}")]
    Auth(#[from] AuthError),
    /// Access control rejected the verified 32-byte public key.
    #[error("access denied: {0}")]
    AccessDenied(#[from] AccessDeniedReason),
    /// Bounded framing or wire decode failed.
    #[error("framing error: {0}")]
    Framing(#[from] FramingError),
}

impl HandshakeError {
    /// Maps this error to the corresponding QUIC application [`DisconnectCode`].
    #[must_use]
    pub const fn disconnect_code(&self) -> DisconnectCode {
        match self {
            Self::ConnectionClosedBeforeHello => DisconnectCode::Normal,
            Self::ExpectedHello { .. } | Self::ProtocolVersionMismatch { .. } => {
                DisconnectCode::ProtocolViolation
            }
            Self::DuplicateHello { .. } => DisconnectCode::DuplicateHello,
            Self::SessionIdCollision { .. } => DisconnectCode::SessionCollision,
            Self::AccessDenied(AccessDeniedReason::Banned) => DisconnectCode::Banned,
            Self::Auth(_) | Self::AccessDenied(_) => DisconnectCode::AuthFailed,
            Self::Framing(FramingError::FrameTooLarge { .. }) => DisconnectCode::FrameTooLarge,
            Self::Framing(_) => DisconnectCode::ProtocolViolation,
        }
    }
}

/// Authenticated session record held by [`SessionRegistry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthenticatedSession {
    /// Unique connection session identifier.
    pub session: SessionId,
    /// Runtime player identifier assigned on admission.
    pub player_id: PlayerId,
    /// Verified full 32-byte Ed25519 public key.
    pub public_key: PlayerPublicKey,
    /// Verified display name.
    pub display_name: String,
    /// Optional invitation token presented during handshake.
    pub invitation_code: Option<String>,
}

/// Per-connection state machine guarding pre-auth vs post-auth transitions without panics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectionPhase {
    /// Challenge nonce issued; waiting for the client's single `ClientPacket::Hello`.
    AwaitingHello {
        /// Random 32-byte server challenge nonce.
        challenge_nonce: [u8; AUTH_CHALLENGE_BYTES],
        /// Server Unix millisecond timestamp when the challenge was issued.
        issued_unix_ms: u64,
    },
    /// Handshake verified and session admitted; any further `Hello` is a protocol violation.
    Authenticated(AuthenticatedSession),
}

impl ConnectionPhase {
    /// Begins a new pre-authentication phase with a cryptographically random 32-byte challenge nonce.
    #[must_use]
    pub fn new_challenge(issued_unix_ms: u64) -> Self {
        let mut nonce = [0_u8; AUTH_CHALLENGE_BYTES];
        OsRng.fill_bytes(&mut nonce);
        Self::with_nonce(nonce, issued_unix_ms)
    }

    /// Begins a new pre-authentication phase with an explicit nonce (useful for deterministic tests).
    #[must_use]
    pub const fn with_nonce(
        challenge_nonce: [u8; AUTH_CHALLENGE_BYTES],
        issued_unix_ms: u64,
    ) -> Self {
        Self::AwaitingHello {
            challenge_nonce,
            issued_unix_ms,
        }
    }

    /// Returns the challenge nonce while in [`Self::AwaitingHello`].
    #[must_use]
    pub const fn challenge_nonce(&self) -> Option<[u8; AUTH_CHALLENGE_BYTES]> {
        match self {
            Self::AwaitingHello {
                challenge_nonce, ..
            } => Some(*challenge_nonce),
            Self::Authenticated(_) => None,
        }
    }

    /// Returns the authenticated session record once admitted.
    #[must_use]
    pub const fn authenticated(&self) -> Option<&AuthenticatedSession> {
        match self {
            Self::AwaitingHello { .. } => None,
            Self::Authenticated(session) => Some(session),
        }
    }
}

/// Authoritative registry tracking active sessions and enforcing zero-panic admission rules.
#[derive(Debug)]
pub struct SessionRegistry {
    expected_protocol: u32,
    timestamp_policy: AuthTimestampPolicy,
    access: ServerAccessConfig,
    next_player_id: u64,
    sessions: FxHashMap<SessionId, AuthenticatedSession>,
}

impl SessionRegistry {
    /// Creates a new [`SessionRegistry`] with the given protocol version and access policy.
    #[must_use]
    pub fn new(
        expected_protocol: u32,
        access: ServerAccessConfig,
        timestamp_policy: AuthTimestampPolicy,
    ) -> Self {
        Self {
            expected_protocol,
            timestamp_policy,
            access,
            next_player_id: 1,
            sessions: FxHashMap::default(),
        }
    }

    /// Returns a read-only reference to the active [`ServerAccessConfig`].
    #[must_use]
    pub const fn access(&self) -> &ServerAccessConfig {
        &self.access
    }

    /// Returns a mutable reference to the active [`ServerAccessConfig`].
    pub const fn access_mut(&mut self) -> &mut ServerAccessConfig {
        &mut self.access
    }

    /// Returns the number of currently active authenticated sessions.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.sessions.len()
    }

    /// Looks up an active authenticated session by [`SessionId`].
    #[must_use]
    pub fn get(&self, session: SessionId) -> Option<&AuthenticatedSession> {
        self.sessions.get(&session)
    }

    /// Processes a client packet against a connection's [`ConnectionPhase`].
    ///
    /// - In `AwaitingHello`: requires `ClientPacket::Hello`, verifies protocol version,
    ///   Ed25519 signature + challenge timestamp freshness, full 32-byte `ServerAccessConfig`,
    ///   and unique `SessionId`. Transitions `phase` to `Authenticated` on success.
    /// - In `Authenticated`: rejects duplicate `ClientPacket::Hello` with
    ///   [`HandshakeError::DuplicateHello`] and passes all other packets through cleanly.
    ///
    /// # Errors
    /// Returns [`HandshakeError`] on unexpected pre-auth packets, duplicate `Hello`,
    /// protocol mismatch, `SessionId` collision, auth failure, or access denial.
    pub fn handle_packet(
        &mut self,
        phase: &mut ConnectionPhase,
        packet: ClientPacket,
        server_unix_ms: u64,
        has_valid_invite: bool,
    ) -> Result<Option<ClientPacket>, HandshakeError> {
        match phase {
            ConnectionPhase::AwaitingHello {
                challenge_nonce, ..
            } => {
                let nonce = *challenge_nonce;
                let admitted = self.admit_hello(packet, nonce, server_unix_ms, has_valid_invite)?;
                *phase = ConnectionPhase::Authenticated(admitted);
                Ok(None)
            }
            ConnectionPhase::Authenticated(active) => match packet {
                ClientPacket::Hello { .. } => Err(HandshakeError::DuplicateHello {
                    session: active.session,
                }),
                other => Ok(Some(other)),
            },
        }
    }

    /// Removes a session on disconnect without panicking if already removed.
    pub fn remove(&mut self, session: SessionId) -> Option<AuthenticatedSession> {
        self.sessions.remove(&session)
    }

    fn admit_hello(
        &mut self,
        packet: ClientPacket,
        challenge_nonce: [u8; AUTH_CHALLENGE_BYTES],
        server_unix_ms: u64,
        has_valid_invite: bool,
    ) -> Result<AuthenticatedSession, HandshakeError> {
        let ClientPacket::Hello {
            session,
            protocol,
            auth,
        } = packet
        else {
            return Err(HandshakeError::ExpectedHello {
                got: packet.variant_name(),
            });
        };

        if protocol != self.expected_protocol {
            return Err(HandshakeError::ProtocolVersionMismatch {
                expected: self.expected_protocol,
                actual: protocol,
            });
        }

        if self.sessions.contains_key(&session) {
            return Err(HandshakeError::SessionIdCollision { session });
        }

        let verified: SignedPlayerIdentity =
            auth.verify_with_freshness(challenge_nonce, server_unix_ms, self.timestamp_policy)?;
        let public_key = PlayerPublicKey::from_signed_identity(&verified);

        self.access
            .authorize(public_key, has_valid_invite, self.sessions.len())?;

        let player_id = PlayerId(self.next_player_id);
        self.next_player_id = self.next_player_id.saturating_add(1);

        let record = AuthenticatedSession {
            session,
            player_id,
            public_key,
            display_name: verified.display_name().as_str().to_owned(),
            invitation_code: auth.invitation_code,
        };
        self.sessions.insert(session, record.clone());
        Ok(record)
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::identity::DisplayName;
    use ed25519_dalek::SigningKey;

    use super::{ConnectionPhase, DisconnectCode, HandshakeError, SessionRegistry};
    use crate::access::ServerAccessConfig;
    use crate::protocol::{
        AUTH_CHALLENGE_BYTES, AuthRequest, AuthTimestampPolicy, ClientPacket, SessionId, Tick,
    };

    fn signed_hello(
        seed: u8,
        session: SessionId,
        nonce: [u8; AUTH_CHALLENGE_BYTES],
        ts_ms: u64,
    ) -> ClientPacket {
        let auth = AuthRequest::signed(
            &SigningKey::from_bytes(&[seed; 32]),
            DisplayName::new(format!("player-{seed}")).expect("display name"),
            nonce,
            ts_ms,
            None,
        );
        ClientPacket::hello(session, 1, auth)
    }

    #[test]
    fn non_hello_preauth_duplicate_hello_and_session_collision_never_panic() {
        let mut registry = SessionRegistry::new(
            1,
            ServerAccessConfig::default(),
            AuthTimestampPolicy::default(),
        );
        let nonce_a = [1_u8; AUTH_CHALLENGE_BYTES];
        let mut phase_a = ConnectionPhase::with_nonce(nonce_a, 1_000_000);

        // Non-Hello before auth -> typed error, no panic.
        let err = registry
            .handle_packet(&mut phase_a, ClientPacket::ping(Tick(1)), 1_000_050, false)
            .expect_err("non-Hello pre-auth must fail cleanly");
        assert!(matches!(err, HandshakeError::ExpectedHello { got: "Ping" }));
        assert_eq!(err.disconnect_code(), DisconnectCode::ProtocolViolation);

        // Valid Hello succeeds.
        let res = registry
            .handle_packet(
                &mut phase_a,
                signed_hello(1, SessionId(42), nonce_a, 1_000_040),
                1_000_050,
                false,
            )
            .expect("valid hello succeeds");
        assert!(res.is_none());
        assert_eq!(registry.active_count(), 1);

        // Duplicate Hello on authenticated connection -> typed error, no panic.
        let dup = registry
            .handle_packet(
                &mut phase_a,
                signed_hello(1, SessionId(42), nonce_a, 1_000_060),
                1_000_070,
                false,
            )
            .expect_err("duplicate hello must fail cleanly");
        assert!(matches!(
            dup,
            HandshakeError::DuplicateHello {
                session: SessionId(42)
            }
        ));
        assert_eq!(dup.disconnect_code(), DisconnectCode::DuplicateHello);

        // Colliding SessionId from second peer -> typed error, no panic.
        let nonce_b = [2_u8; AUTH_CHALLENGE_BYTES];
        let mut phase_b = ConnectionPhase::with_nonce(nonce_b, 1_000_080);
        let collision = registry
            .handle_packet(
                &mut phase_b,
                signed_hello(2, SessionId(42), nonce_b, 1_000_085),
                1_000_090,
                false,
            )
            .expect_err("colliding session ID must fail cleanly");
        assert!(matches!(
            collision,
            HandshakeError::SessionIdCollision {
                session: SessionId(42)
            }
        ));
        assert_eq!(
            collision.disconnect_code(),
            DisconnectCode::SessionCollision
        );
        assert_eq!(registry.active_count(), 1);
    }
}
