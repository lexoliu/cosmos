//! Core wire data structures, Ed25519 authentication payloads, and RLE+LZ4 chunk packets.

use std::fmt::{Display, Formatter};
use std::str::FromStr;

use bitcode::{Decode, Encode};
use cosmos_core::actor::ActorPose;
use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, WorldPos};
use cosmos_core::creature::{BodyVariation, DropEntry};
use cosmos_core::identity::{
    DisplayName, IdentityCode, IdentityError, PUBLIC_KEY_BYTES, SIGNATURE_BYTES,
    SignedPlayerIdentity,
};
use cosmos_core::script::{ComputeChip, ScriptProgram};
use cosmos_core::voxel::MaterialId;
use cosmos_voxel::{ChunkData, ChunkExtData};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use glam::{DVec3, Vec3};
use serde::de::Error as _;
use serde::{Deserialize, Serialize};

use crate::protocol::framing::MAX_CHUNK_UNCOMPRESSED_BYTES;
use crate::protocol::rle::{rle_decode_u8, rle_decode_u16, rle_encode_u8, rle_encode_u16};
use crate::protocol::{ChunkSnapshotField, PacketKind, ProtocolError};

/// Length in bytes of the server-generated authentication challenge nonce.
pub const AUTH_CHALLENGE_BYTES: usize = 32;

/// Default maximum clock skew / replay window for `AuthRequest` timestamps (30 seconds).
pub const DEFAULT_AUTH_TIMESTAMP_SKEW_MS: u64 = 30_000;

/// Full 32-byte Ed25519 public key used as the sole authoritative player security identity.
///
/// Serializes as a 64-character lowercase hexadecimal string in TOML/JSON configuration files
/// (never as a 64-bit display short code).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Encode, Decode)]
pub struct PlayerPublicKey([u8; PUBLIC_KEY_BYTES]);

/// Errors raised when parsing a hexadecimal [`PlayerPublicKey`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PublicKeyParseError {
    /// A truncated `COSMOS-...` display short code was supplied where a full 32-byte key is required.
    #[error(
        "truncated COSMOS short codes are not permitted for security boundaries; provide a 64-char hex Ed25519 public key"
    )]
    ShortCodeNotAllowed,
    /// Input hex string did not have exactly 64 hex characters (32 bytes).
    #[error("public key hex must be exactly 64 characters (32 bytes), got {actual}")]
    InvalidLength {
        /// Actual string length in bytes.
        actual: usize,
    },
    /// Input contained a non-hexadecimal character.
    #[error("public key contains invalid hexadecimal character at byte offset {offset}")]
    InvalidHex {
        /// Byte offset of the invalid character.
        offset: usize,
    },
}

impl PlayerPublicKey {
    /// Wraps raw 32-byte Ed25519 public key bytes.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; PUBLIC_KEY_BYTES]) -> Self {
        Self(bytes)
    }

    /// Extracts the 32-byte public key from a verified [`VerifyingKey`].
    #[must_use]
    pub fn from_verifying_key(key: &VerifyingKey) -> Self {
        Self(key.to_bytes())
    }

    /// Extracts the 32-byte public key from a [`SignedPlayerIdentity`].
    #[must_use]
    pub fn from_signed_identity(identity: &SignedPlayerIdentity) -> Self {
        Self(identity.public_key_bytes())
    }

    /// Returns the underlying 32-byte public key array.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; PUBLIC_KEY_BYTES] {
        &self.0
    }

    /// Converts into an Ed25519 [`VerifyingKey`], rejecting invalid curve points.
    ///
    /// # Errors
    /// Returns [`IdentityError::InvalidPublicKeyBytes`] if the 32 bytes do not form a valid point.
    pub fn to_verifying_key(self) -> Result<VerifyingKey, IdentityError> {
        VerifyingKey::from_bytes(&self.0).map_err(|_| IdentityError::InvalidPublicKeyBytes)
    }

    /// Returns the display-only 64-bit short code for UI/friend badges.
    ///
    /// Never use this value for access control, bans, whitelists, or persistence keys.
    #[must_use]
    pub fn display_short_code(self) -> IdentityCode {
        let mut prefix = [0_u8; 8];
        prefix.copy_from_slice(&self.0[..8]);
        IdentityCode::from_bytes(prefix)
    }

    /// Encodes the full 32-byte public key as a 64-character lowercase hex string.
    #[must_use]
    pub fn to_hex(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(PUBLIC_KEY_BYTES * 2);
        for byte in self.0 {
            out.push(char::from(HEX[usize::from(byte >> 4)]));
            out.push(char::from(HEX[usize::from(byte & 0x0f)]));
        }
        out
    }
}

impl Display for PlayerPublicKey {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl FromStr for PlayerPublicKey {
    type Err = PublicKeyParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let trimmed = value.trim();
        if trimmed.starts_with("COSMOS-") || trimmed.starts_with("cosmos-") {
            return Err(PublicKeyParseError::ShortCodeNotAllowed);
        }
        let hex = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
            .unwrap_or(trimmed);
        if hex.len() != PUBLIC_KEY_BYTES * 2 {
            return Err(PublicKeyParseError::InvalidLength { actual: hex.len() });
        }
        let mut out = [0_u8; PUBLIC_KEY_BYTES];
        let raw = hex.as_bytes();
        for (index, slot) in out.iter_mut().enumerate() {
            let hi = decode_hex_nibble(raw[index * 2])
                .ok_or(PublicKeyParseError::InvalidHex { offset: index * 2 })?;
            let lo =
                decode_hex_nibble(raw[index * 2 + 1]).ok_or(PublicKeyParseError::InvalidHex {
                    offset: index * 2 + 1,
                })?;
            *slot = (hi << 4) | lo;
        }
        Ok(Self(out))
    }
}

const fn decode_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

impl Serialize for PlayerPublicKey {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for PlayerPublicKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        value.parse().map_err(D::Error::custom)
    }
}

/// Fixed 64-byte Ed25519 signature wrapper with serde/bitcode support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub struct SignatureBytes([u8; SIGNATURE_BYTES]);

impl SignatureBytes {
    /// Creates a new signature wrapper from raw 64-byte Ed25519 signature bytes.
    #[must_use]
    pub const fn new(bytes: [u8; SIGNATURE_BYTES]) -> Self {
        Self(bytes)
    }

    /// Extracts the underlying 64-byte Ed25519 signature array.
    #[must_use]
    pub const fn into_array(self) -> [u8; SIGNATURE_BYTES] {
        self.0
    }
}

impl Serialize for SignatureBytes {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_bytes(&self.0)
    }
}

impl<'de> Deserialize<'de> for SignatureBytes {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let bytes = Vec::<u8>::deserialize(deserializer)?;
        let bytes: [u8; SIGNATURE_BYTES] = bytes.try_into().map_err(|bytes: Vec<u8>| {
            D::Error::custom(format!(
                "signature must be exactly {SIGNATURE_BYTES} bytes, got {}",
                bytes.len()
            ))
        })?;
        Ok(Self(bytes))
    }
}

/// Unique connection session identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct SessionId(pub u64);

/// Monotonic simulation or prediction tick counter.
#[derive(
    Debug,
    Default,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    Encode,
    Decode,
)]
pub struct Tick(pub u64);

/// Identifier for a deployed processor script.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct ScriptId(pub u64);

/// Runtime player identifier assigned on session admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct PlayerId(pub u64);

/// Authoritative server time synchronization payload transmitted at 1 Hz on Stream 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct TimeSync {
    /// Current authoritative server world tick (20 Hz).
    pub server_tick: u64,
    /// Server wall-clock timestamp in Unix epoch milliseconds.
    pub server_unix_ms: u64,
}

/// Serializable processor script state sent from server to client.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct ScriptData {
    /// World voxel coordinates of the processor block.
    pub pos: WorldPos,
    /// Installed compute chip tier governing fuel and memory quotas.
    pub chip: ComputeChip,
    /// Whether the script is currently executing.
    pub running: bool,
    /// Player-editable UTF-8 source buffer.
    pub editor_buffer: String,
    /// Executable program payload (Python source or Wasm component bytes).
    pub program: ScriptProgram,
}

/// Public presence record for a connected player.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct PlayerPresence {
    /// Session-assigned runtime player ID.
    pub player: PlayerId,
    /// Display-only short code badge (never used for authorization).
    pub identity_code: IdentityCode,
    /// Player-chosen display name.
    pub display_name: String,
}

/// Wire representation of a self-signed Ed25519 player identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct AuthIdentity {
    /// Full 32-byte Ed25519 public key.
    pub public_key: [u8; PUBLIC_KEY_BYTES],
    /// Signed display name.
    pub display_name: String,
    /// Ed25519 signature over `display_name`.
    pub signature: SignatureBytes,
}

impl AuthIdentity {
    /// Builds a wire [`AuthIdentity`] from a [`SignedPlayerIdentity`].
    #[must_use]
    pub fn from_signed(identity: &SignedPlayerIdentity) -> Self {
        Self {
            public_key: identity.public_key_bytes(),
            display_name: identity.display_name().as_str().to_owned(),
            signature: SignatureBytes::new(identity.signature_bytes()),
        }
    }

    /// Converts the wire identity into a [`SignedPlayerIdentity`] for signature verification.
    ///
    /// # Errors
    /// Returns [`IdentityError`] if the public key bytes are invalid or the display name is blank.
    pub fn into_signed(self) -> Result<SignedPlayerIdentity, IdentityError> {
        SignedPlayerIdentity::from_bytes(
            self.public_key,
            self.display_name,
            self.signature.into_array(),
        )
    }

    /// Returns the full 32-byte [`PlayerPublicKey`].
    #[must_use]
    pub const fn full_public_key(&self) -> PlayerPublicKey {
        PlayerPublicKey::from_bytes(self.public_key)
    }
}

/// Freshness window governing `AuthRequest` challenge timestamp validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuthTimestampPolicy {
    /// Maximum age (in milliseconds) a signed challenge timestamp may lag behind server time.
    pub max_past_skew_ms: u64,
    /// Maximum lead (in milliseconds) a signed challenge timestamp may lead server time.
    pub max_future_skew_ms: u64,
}

impl Default for AuthTimestampPolicy {
    fn default() -> Self {
        Self {
            max_past_skew_ms: DEFAULT_AUTH_TIMESTAMP_SKEW_MS,
            max_future_skew_ms: DEFAULT_AUTH_TIMESTAMP_SKEW_MS,
        }
    }
}

/// Errors produced when authenticating a client's [`AuthRequest`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AuthError {
    /// Cryptographic identity or challenge signature check failed.
    #[error("identity verification failed: {0}")]
    Identity(#[from] IdentityError),
    /// Signed challenge timestamp is older than the allowed freshness window.
    #[error(
        "auth challenge timestamp {client_unix_ms} ms is expired relative to server time {server_unix_ms} ms (max past skew {max_past_skew_ms} ms)"
    )]
    ChallengeExpired {
        /// Timestamp claimed and signed by the client.
        client_unix_ms: u64,
        /// Authoritative server Unix time when verifying the handshake.
        server_unix_ms: u64,
        /// Maximum allowed past skew in milliseconds.
        max_past_skew_ms: u64,
    },
    /// Signed challenge timestamp is too far ahead of server time.
    #[error(
        "auth challenge timestamp {client_unix_ms} ms is too far ahead of server time {server_unix_ms} ms (max future skew {max_future_skew_ms} ms)"
    )]
    TimestampTooFarInFuture {
        /// Timestamp claimed and signed by the client.
        client_unix_ms: u64,
        /// Authoritative server Unix time when verifying the handshake.
        server_unix_ms: u64,
        /// Maximum allowed future skew in milliseconds.
        max_future_skew_ms: u64,
    },
}

/// Client challenge-response authentication payload sent inside `ClientPacket::Hello`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct AuthRequest {
    /// Self-signed player identity carrying the full 32-byte Ed25519 public key.
    pub identity: AuthIdentity,
    /// Client Unix epoch timestamp in milliseconds signed alongside the server challenge nonce.
    pub timestamp_millis: u64,
    /// Ed25519 signature over `(challenge_nonce, timestamp_millis)`.
    pub challenge_signature: SignatureBytes,
    /// Optional server invitation token when `invite_only` is enabled.
    pub invitation_code: Option<String>,
}

impl AuthRequest {
    /// Signs an [`AuthRequest`] for the server-issued `challenge_nonce` and `timestamp_millis`.
    #[must_use]
    pub fn signed(
        signing_key: &SigningKey,
        display_name: DisplayName,
        challenge_nonce: [u8; AUTH_CHALLENGE_BYTES],
        timestamp_millis: u64,
        invitation_code: Option<String>,
    ) -> Self {
        let signed_identity = SignedPlayerIdentity::sign(signing_key, display_name);
        let challenge_signature = SignatureBytes::new(
            signing_key
                .sign(&challenge_message(challenge_nonce, timestamp_millis))
                .to_bytes(),
        );
        Self {
            identity: AuthIdentity::from_signed(&signed_identity),
            timestamp_millis,
            challenge_signature,
            invitation_code,
        }
    }

    /// Verifies cryptographic identity and challenge nonce signatures.
    ///
    /// Prefer [`Self::verify_with_freshness`] on servers to also enforce challenge timestamp freshness.
    ///
    /// # Errors
    /// Returns [`IdentityError`] if key decoding, display-name signature, or challenge signature fails.
    pub fn verify(
        &self,
        challenge_nonce: [u8; AUTH_CHALLENGE_BYTES],
    ) -> Result<SignedPlayerIdentity, IdentityError> {
        let signed_identity = self.identity.clone().into_signed()?;
        signed_identity.verify()?;
        let challenge_signature = Signature::from_bytes(&self.challenge_signature.into_array());
        signed_identity
            .public_key()
            .verify(
                &challenge_message(challenge_nonce, self.timestamp_millis),
                &challenge_signature,
            )
            .map_err(|_| IdentityError::InvalidSignature)?;
        Ok(signed_identity)
    }

    /// Verifies timestamp freshness against `server_unix_ms` AND validates Ed25519 identity
    /// and challenge nonce signatures.
    ///
    /// # Errors
    /// Returns [`AuthError`] if the challenge timestamp is expired, too far in the future, or
    /// cryptographic signature verification fails.
    pub fn verify_with_freshness(
        &self,
        challenge_nonce: [u8; AUTH_CHALLENGE_BYTES],
        server_unix_ms: u64,
        policy: AuthTimestampPolicy,
    ) -> Result<SignedPlayerIdentity, AuthError> {
        if self.timestamp_millis < server_unix_ms.saturating_sub(policy.max_past_skew_ms) {
            return Err(AuthError::ChallengeExpired {
                client_unix_ms: self.timestamp_millis,
                server_unix_ms,
                max_past_skew_ms: policy.max_past_skew_ms,
            });
        }
        if self.timestamp_millis > server_unix_ms.saturating_add(policy.max_future_skew_ms) {
            return Err(AuthError::TimestampTooFarInFuture {
                client_unix_ms: self.timestamp_millis,
                server_unix_ms,
                max_future_skew_ms: policy.max_future_skew_ms,
            });
        }
        self.verify(challenge_nonce).map_err(AuthError::from)
    }
}

fn challenge_message(
    challenge_nonce: [u8; AUTH_CHALLENGE_BYTES],
    timestamp_millis: u64,
) -> [u8; AUTH_CHALLENGE_BYTES + 8] {
    let mut bytes = [0_u8; AUTH_CHALLENGE_BYTES + 8];
    bytes[..AUTH_CHALLENGE_BYTES].copy_from_slice(&challenge_nonce);
    bytes[AUTH_CHALLENGE_BYTES..].copy_from_slice(&timestamp_millis.to_le_bytes());
    bytes
}

/// Client spatial chunk subscription request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct SubscribeRegion {
    /// Center chunk coordinate of the client's view sphere.
    pub center: ChunkCoord,
    /// View radius in chunks.
    pub radius: u32,
}

/// Wire 3D vector in single-precision SI units (metres or m/s).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct Vec3Wire {
    /// X component.
    pub x: f32,
    /// Y component.
    pub y: f32,
    /// Z component.
    pub z: f32,
}

impl Vec3Wire {
    /// Constructs a new [`Vec3Wire`].
    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Zero vector.
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);

    /// Returns `true` when all three components are finite (not `NaN` or infinite).
    #[must_use]
    pub const fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    /// Converts into a `glam::Vec3`.
    #[must_use]
    pub const fn to_vec3(self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z)
    }

    /// Converts into a `glam::DVec3`.
    #[must_use]
    pub fn to_dvec3(self) -> DVec3 {
        DVec3::new(f64::from(self.x), f64::from(self.y), f64::from(self.z))
    }

    /// Converts from a `glam::Vec3`.
    #[must_use]
    pub const fn from_vec3(v: Vec3) -> Self {
        Self::new(v.x, v.y, v.z)
    }

    /// Converts from a `glam::DVec3` (narrowing to `f32`).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn from_dvec3(v: DVec3) -> Self {
        Self::new(v.x as f32, v.y as f32, v.z as f32)
    }
}

/// Compressed chunk snapshot payload transferred over dedicated per-chunk unidirectional QUIC streams.
///
/// Uses an RLE pre-pass over voxel arrays followed by `lz4_flex` block compression with strict
/// pre-allocation uncompressed size bounds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct ChunkDataPacket {
    /// Chunk coordinate in the shared universe grid.
    pub coord: ChunkCoord,
    /// `lz4_flex` size-prepended compressed payload.
    pub compressed_bytes: Vec<u8>,
}

impl ChunkDataPacket {
    /// Compresses raw snapshot bytes with `lz4_flex` prepending the uncompressed length.
    #[must_use]
    pub fn from_uncompressed(coord: ChunkCoord, bytes: &[u8]) -> Self {
        Self {
            coord,
            compressed_bytes: lz4_flex::compress_prepend_size(bytes),
        }
    }

    /// Decompresses the raw payload while enforcing `max_uncompressed_bytes` **before** allocating.
    ///
    /// # Errors
    /// Returns [`ProtocolError::DecompressedSizeExceeded`] or [`ProtocolError::ChunkDecompress`].
    pub fn decompress_bounded(
        &self,
        max_uncompressed_bytes: usize,
    ) -> Result<Vec<u8>, ProtocolError> {
        let Some(size_prefix) = self.compressed_bytes.get(..4) else {
            return Err(ProtocolError::ChunkDecompress(
                lz4_flex::block::DecompressError::ExpectedAnotherByte,
            ));
        };
        let declared_u32 = u32::from_le_bytes([
            size_prefix[0],
            size_prefix[1],
            size_prefix[2],
            size_prefix[3],
        ]);
        let declared =
            usize::try_from(declared_u32).map_err(|_| ProtocolError::DecompressedSizeExceeded {
                declared: usize::MAX,
                max: max_uncompressed_bytes,
            })?;
        if declared > max_uncompressed_bytes {
            return Err(ProtocolError::DecompressedSizeExceeded {
                declared,
                max: max_uncompressed_bytes,
            });
        }
        Ok(lz4_flex::decompress_size_prepended(&self.compressed_bytes)?)
    }

    /// Decompresses the raw payload with the default [`MAX_CHUNK_UNCOMPRESSED_BYTES`] safety bound.
    ///
    /// # Errors
    /// Returns [`ProtocolError::DecompressedSizeExceeded`] or [`ProtocolError::ChunkDecompress`].
    pub fn decompress(&self) -> Result<Vec<u8>, ProtocolError> {
        self.decompress_bounded(MAX_CHUNK_UNCOMPRESSED_BYTES)
    }

    /// Encodes a [`ChunkData`] using the RLE pre-pass + `lz4_flex` pipeline.
    ///
    /// # Errors
    /// Currently infallible; returns `Result` for forward compatibility with validated chunk overlays.
    pub fn encode_chunk(chunk: &ChunkData) -> Result<Self, ProtocolError> {
        let ext = chunk.ext.as_deref();
        let fluid_type = ext.map_or_else(Vec::new, |ext| {
            // Forward-compatible with widened `[MaterialId; CHUNK_VOLUME]` fluid_type (#16).
            let widened: Vec<u16> = ext.fluid_type.iter().copied().map(u16::from).collect();
            rle_encode_u16(&widened)
        });
        let record = RleChunkSnapshot {
            material: rle_encode_u16(chunk.material.as_slice()),
            fluid_type,
            fluid_level: ext.map_or_else(Vec::new, |ext| rle_encode_u8(&ext.fluid_level)),
            temperature: ext.map_or_else(Vec::new, |ext| rle_encode_u16(&ext.temperature)),
            pressure: ext.map_or_else(Vec::new, |ext| rle_encode_u16(&ext.pressure)),
        };
        Ok(Self::from_uncompressed(
            chunk.coord(),
            &bitcode::encode(&record),
        ))
    }

    /// Decodes an RLE + `lz4_flex` [`ChunkDataPacket`] back into [`ChunkData`].
    ///
    /// # Errors
    /// Returns [`ProtocolError`] if decompression, snapshot decode, or RLE decoding fails.
    pub fn decode_chunk(&self) -> Result<ChunkData, ProtocolError> {
        let bytes = self.decompress()?;
        let record = bitcode::decode::<RleChunkSnapshot>(&bytes)
            .map_err(|error| ProtocolError::ChunkSnapshotDecode(error.to_string()))?;
        record.into_chunk(self.coord)
    }

    /// Encodes this [`ChunkDataPacket`] envelope with `bitcode` for transmission on a chunk uni-stream.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        bitcode::encode(self)
    }

    /// Decodes a [`ChunkDataPacket`] envelope from a chunk uni-stream frame.
    ///
    /// # Errors
    /// Returns [`ProtocolError::PacketDecode`] if `bitcode` decoding fails.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        bitcode::decode(bytes)
            .map_err(|error| ProtocolError::packet_decode(PacketKind::Chunk, error))
    }
}

/// Single authoritative voxel mutation event transmitted on Stream 0.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct VoxelChange {
    /// World voxel coordinate.
    pub pos: WorldPos,
    /// New voxel material ID.
    pub material: u16,
}

/// Authoritative creature spawn event transmitted reliably on Stream 0.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct CreatureSpawn {
    /// Unique creature entity ID.
    pub creature_id: u64,
    /// Species identifier key.
    pub species_name: String,
    /// Initial world pose.
    pub pose: ActorPose,
    /// Primary body material ID.
    pub material: MaterialId,
    /// Procedural body variation parameters.
    pub variation: BodyVariation,
    /// Initial health points.
    pub health: f32,
}

/// High-rate creature pose and state snapshot transmitted over RFC 9221 Datagrams.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct CreatureUpdate {
    /// Unique creature entity ID.
    pub creature_id: u64,
    /// Current world pose.
    pub pose: ActorPose,
    /// Current health points.
    pub health: f32,
    /// Current hunger (`0.0..=1.0`).
    pub hunger: f32,
    /// Current fear (`0.0..=1.0`).
    pub fear: f32,
    /// Current fatigue (`0.0..=1.0`).
    pub fatigue: f32,
}

impl CreatureUpdate {
    /// Verifies all floating-point fields are finite.
    ///
    /// # Errors
    /// Returns [`ProtocolError::NonFiniteFloat`] if any float field is `NaN` or infinite.
    pub const fn validate_finite(&self) -> Result<(), ProtocolError> {
        if !self.pose.eye_height.is_finite() {
            return Err(ProtocolError::NonFiniteFloat {
                field: "creature.pose.eye_height",
            });
        }
        if !self.health.is_finite()
            || !self.hunger.is_finite()
            || !self.fear.is_finite()
            || !self.fatigue.is_finite()
        {
            return Err(ProtocolError::NonFiniteFloat {
                field: "creature.stats",
            });
        }
        Ok(())
    }
}

/// Authoritative creature death event transmitted reliably on Stream 0.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct CreatureDeath {
    /// Unique creature entity ID.
    pub creature_id: u64,
    /// Final world pose.
    pub pose: ActorPose,
    /// Loot drops produced on death.
    pub drops: Vec<DropEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
struct RleChunkSnapshot {
    material: Vec<u8>,
    fluid_type: Vec<u8>,
    fluid_level: Vec<u8>,
    temperature: Vec<u8>,
    pressure: Vec<u8>,
}

impl RleChunkSnapshot {
    fn into_chunk(self, coord: ChunkCoord) -> Result<ChunkData, ProtocolError> {
        let material_vec = rle_decode_u16(&self.material, CHUNK_VOLUME)?;
        let material: Box<[u16; CHUNK_VOLUME]> = material_vec
            .into_boxed_slice()
            .try_into()
            .map_err(|values: Box<[u16]>| {
                ProtocolError::chunk_snapshot_len(
                    ChunkSnapshotField::Material,
                    CHUNK_VOLUME,
                    values.len(),
                )
            })?;

        let ext = if self.fluid_type.is_empty()
            && self.fluid_level.is_empty()
            && self.temperature.is_empty()
            && self.pressure.is_empty()
        {
            None
        } else {
            let fluid_type_u16 = rle_decode_u16(&self.fluid_type, CHUNK_VOLUME)?;
            let fluid_type_u8: Vec<u8> = fluid_type_u16
                .into_iter()
                .map(|id| u8::try_from(id).unwrap_or(u8::MAX))
                .collect();
            let fluid_level_vec = rle_decode_u8(&self.fluid_level, CHUNK_VOLUME)?;
            let temperature_vec = rle_decode_u16(&self.temperature, CHUNK_VOLUME)?;
            let pressure_vec = rle_decode_u16(&self.pressure, CHUNK_VOLUME)?;

            if fluid_type_u8.len() != CHUNK_VOLUME {
                return Err(ProtocolError::chunk_snapshot_len(
                    ChunkSnapshotField::FluidType,
                    CHUNK_VOLUME,
                    fluid_type_u8.len(),
                ));
            }
            if fluid_level_vec.len() != CHUNK_VOLUME {
                return Err(ProtocolError::chunk_snapshot_len(
                    ChunkSnapshotField::FluidLevel,
                    CHUNK_VOLUME,
                    fluid_level_vec.len(),
                ));
            }
            if temperature_vec.len() != CHUNK_VOLUME {
                return Err(ProtocolError::chunk_snapshot_len(
                    ChunkSnapshotField::Temperature,
                    CHUNK_VOLUME,
                    temperature_vec.len(),
                ));
            }
            if pressure_vec.len() != CHUNK_VOLUME {
                return Err(ProtocolError::chunk_snapshot_len(
                    ChunkSnapshotField::Pressure,
                    CHUNK_VOLUME,
                    pressure_vec.len(),
                ));
            }

            // Allocate ChunkExtData directly on the heap to avoid constructing a ~192 KiB
            // temporary on async worker stacks.
            let mut uninit = Box::<ChunkExtData>::new_uninit();
            let ptr = uninit.as_mut_ptr();
            // SAFETY: Every field of `ChunkExtData` is a fixed-size `[T; CHUNK_VOLUME]` array
            // and each source slice has been verified to hold exactly `CHUNK_VOLUME` initialized
            // elements before calling `assume_init()`.
            let boxed = unsafe {
                std::ptr::copy_nonoverlapping(
                    fluid_type_u8.as_ptr(),
                    std::ptr::addr_of_mut!((*ptr).fluid_type).cast::<u8>(),
                    CHUNK_VOLUME,
                );
                std::ptr::copy_nonoverlapping(
                    fluid_level_vec.as_ptr(),
                    std::ptr::addr_of_mut!((*ptr).fluid_level).cast::<u8>(),
                    CHUNK_VOLUME,
                );
                std::ptr::copy_nonoverlapping(
                    temperature_vec.as_ptr(),
                    std::ptr::addr_of_mut!((*ptr).temperature).cast::<u16>(),
                    CHUNK_VOLUME,
                );
                std::ptr::copy_nonoverlapping(
                    pressure_vec.as_ptr(),
                    std::ptr::addr_of_mut!((*ptr).pressure).cast::<u16>(),
                    CHUNK_VOLUME,
                );
                uninit.assume_init()
            };
            Some(boxed)
        };
        Ok(ChunkData::from_parts(coord, material, ext))
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, LocalPos};
    use cosmos_core::identity::DisplayName;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::ChunkData;
    use ed25519_dalek::SigningKey;

    use super::{
        AUTH_CHALLENGE_BYTES, AuthError, AuthRequest, AuthTimestampPolicy, ChunkDataPacket,
        PlayerPublicKey, PublicKeyParseError,
    };
    use crate::protocol::ProtocolError;

    #[test]
    fn auth_request_round_trips_signed_identity_and_nonce_proof() {
        let request = AuthRequest::signed(
            &SigningKey::from_bytes(&[7; 32]),
            DisplayName::new("player-7").expect("display name"),
            [9; AUTH_CHALLENGE_BYTES],
            1_000_000,
            Some("INV-1234".into()),
        );

        let verified = request
            .verify_with_freshness(
                [9; AUTH_CHALLENGE_BYTES],
                1_005_000,
                AuthTimestampPolicy::default(),
            )
            .expect("verify fresh request");

        assert_eq!(verified.display_name().as_str(), "player-7");
        assert_eq!(verified.public_key_bytes(), request.identity.public_key);
        assert_eq!(request.invitation_code.as_deref(), Some("INV-1234"));
    }

    #[test]
    fn auth_request_rejects_expired_and_future_timestamps() {
        let request = AuthRequest::signed(
            &SigningKey::from_bytes(&[7; 32]),
            DisplayName::new("player-7").expect("display name"),
            [9; AUTH_CHALLENGE_BYTES],
            100_000,
            None,
        );
        let policy = AuthTimestampPolicy {
            max_past_skew_ms: 10_000,
            max_future_skew_ms: 5_000,
        };

        let expired = request
            .verify_with_freshness([9; AUTH_CHALLENGE_BYTES], 115_000, policy)
            .expect_err("expired timestamp must be rejected");
        assert!(matches!(expired, AuthError::ChallengeExpired { .. }));

        let future = request
            .verify_with_freshness([9; AUTH_CHALLENGE_BYTES], 90_000, policy)
            .expect_err("future timestamp must be rejected");
        assert!(matches!(future, AuthError::TimestampTooFarInFuture { .. }));
    }

    #[test]
    fn player_public_key_hex_round_trips_and_rejects_short_codes() {
        let key =
            PlayerPublicKey::from_verifying_key(&SigningKey::from_bytes(&[3; 32]).verifying_key());
        let hex = key.to_string();
        assert_eq!(hex.len(), 64);
        assert_eq!(hex.parse::<PlayerPublicKey>().expect("parse hex"), key);

        let short_code = key.display_short_code().to_string();
        assert_eq!(
            short_code.parse::<PlayerPublicKey>(),
            Err(PublicKeyParseError::ShortCodeNotAllowed)
        );
    }

    #[test]
    fn chunk_rle_lz4_round_trips_and_compresses_uniform_chunks() {
        let coord = ChunkCoord { x: 2, y: -1, z: 3 };
        let mut chunk = ChunkData::new(coord);
        for x in 0..32_u8 {
            for z in 0..32_u8 {
                let _ = chunk.set(
                    LocalPos::new(x, 0, z),
                    Voxel {
                        material: 2,
                        ..Voxel::VACUUM
                    },
                );
            }
        }
        let packet = ChunkDataPacket::encode_chunk(&chunk).expect("encode chunk");
        assert!(
            packet.compressed_bytes.len() < 128,
            "RLE+LZ4 should compress sparse/uniform chunk dramatically, got {} bytes",
            packet.compressed_bytes.len()
        );
        let decoded = packet.decode_chunk().expect("decode chunk");
        assert_eq!(decoded.coord(), coord);
        assert_eq!(decoded.material.as_slice(), chunk.material.as_slice());
    }

    #[test]
    fn chunk_decompress_rejects_forged_4gib_lz4_header_before_allocating() {
        let bomb = ChunkDataPacket {
            coord: ChunkCoord { x: 0, y: 0, z: 0 },
            compressed_bytes: vec![0xff, 0xff, 0xff, 0xff, 0x00, 0x01],
        };
        let err = bomb
            .decode_chunk()
            .expect_err("forged 4 GiB uncompressed header must fail before allocation");
        assert!(matches!(
            err,
            ProtocolError::DecompressedSizeExceeded { .. }
        ));
    }
}
