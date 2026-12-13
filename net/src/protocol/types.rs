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
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier};
use serde::de::Error as _;
use serde::{Deserialize, Serialize};

use crate::protocol::{ChunkSnapshotField, ProtocolError};

pub const AUTH_CHALLENGE_BYTES: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub struct SignatureBytes([u8; SIGNATURE_BYTES]);

impl SignatureBytes {
    #[must_use]
    pub const fn new(bytes: [u8; SIGNATURE_BYTES]) -> Self {
        Self(bytes)
    }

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct SessionId(pub u64);

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Encode, Decode,
)]
pub struct Tick(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct ScriptId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct PlayerId(pub u64);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct ScriptData {
    pub pos: WorldPos,
    pub chip: ComputeChip,
    pub running: bool,
    pub editor_buffer: String,
    pub program: ScriptProgram,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct PlayerPresence {
    pub player: PlayerId,
    pub identity_code: IdentityCode,
    pub display_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct AuthIdentity {
    pub public_key: [u8; PUBLIC_KEY_BYTES],
    pub display_name: String,
    pub signature: SignatureBytes,
}

impl AuthIdentity {
    #[must_use]
    pub fn from_signed(identity: &SignedPlayerIdentity) -> Self {
        Self {
            public_key: identity.public_key_bytes(),
            display_name: identity.display_name().as_str().to_owned(),
            signature: SignatureBytes::new(identity.signature_bytes()),
        }
    }

    pub fn into_signed(self) -> Result<SignedPlayerIdentity, IdentityError> {
        SignedPlayerIdentity::from_bytes(
            self.public_key,
            self.display_name,
            self.signature.into_array(),
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct AuthRequest {
    pub identity: AuthIdentity,
    pub timestamp_millis: u64,
    pub challenge_signature: SignatureBytes,
    pub invitation_code: Option<String>,
}

impl AuthRequest {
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct SubscribeRegion {
    pub center: ChunkCoord,
    pub radius: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct Vec3Wire {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3Wire {
    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct ChunkDataPacket {
    pub coord: ChunkCoord,
    pub compressed_bytes: Vec<u8>,
}

impl ChunkDataPacket {
    #[must_use]
    pub fn from_uncompressed(coord: ChunkCoord, bytes: &[u8]) -> Self {
        Self {
            coord,
            compressed_bytes: lz4_flex::compress_prepend_size(bytes),
        }
    }

    pub fn decompress(&self) -> Result<Vec<u8>, lz4_flex::block::DecompressError> {
        lz4_flex::decompress_size_prepended(&self.compressed_bytes)
    }

    pub fn encode_chunk(chunk: &ChunkData) -> Result<Self, ProtocolError> {
        let ext = chunk.ext.as_deref();
        let record = ChunkSnapshot {
            material: chunk.material.as_slice().to_vec(),
            fluid_type: ext.map_or_else(Vec::new, |ext| ext.fluid_type.to_vec()),
            fluid_level: ext.map_or_else(Vec::new, |ext| ext.fluid_level.to_vec()),
            temperature: ext.map_or_else(Vec::new, |ext| ext.temperature.to_vec()),
            pressure: ext.map_or_else(Vec::new, |ext| ext.pressure.to_vec()),
        };
        Ok(Self::from_uncompressed(
            chunk.coord(),
            &bitcode::encode(&record),
        ))
    }

    pub fn decode_chunk(&self) -> Result<ChunkData, ProtocolError> {
        let bytes = self.decompress()?;
        let record = bitcode::decode::<ChunkSnapshot>(&bytes)
            .map_err(|error| ProtocolError::ChunkSnapshotDecode(error.to_string()))?;
        record.into_chunk(self.coord)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct VoxelChange {
    pub pos: WorldPos,
    pub material: u16,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct CreatureSpawn {
    pub creature_id: u64,
    pub species_name: String,
    pub pose: ActorPose,
    pub material: MaterialId,
    pub variation: BodyVariation,
    pub health: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct CreatureUpdate {
    pub creature_id: u64,
    pub pose: ActorPose,
    pub health: f32,
    pub hunger: f32,
    pub fear: f32,
    pub fatigue: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct CreatureDeath {
    pub creature_id: u64,
    pub pose: ActorPose,
    pub drops: Vec<DropEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
struct ChunkSnapshot {
    material: Vec<u16>,
    fluid_type: Vec<MaterialId>,
    fluid_level: Vec<u8>,
    temperature: Vec<u16>,
    pressure: Vec<u16>,
}

impl ChunkSnapshot {
    fn into_chunk(self, coord: ChunkCoord) -> Result<ChunkData, ProtocolError> {
        let material: Box<[u16; CHUNK_VOLUME]> =
            self.material.try_into().map_err(|values: Vec<u16>| {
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
            Some(Box::new(ChunkExtData {
                fluid_type: self
                    .fluid_type
                    .try_into()
                    .map_err(|values: Vec<MaterialId>| {
                        ProtocolError::chunk_snapshot_len(
                            ChunkSnapshotField::FluidType,
                            CHUNK_VOLUME,
                            values.len(),
                        )
                    })?,
                fluid_level: self.fluid_level.try_into().map_err(|values: Vec<u8>| {
                    ProtocolError::chunk_snapshot_len(
                        ChunkSnapshotField::FluidLevel,
                        CHUNK_VOLUME,
                        values.len(),
                    )
                })?,
                temperature: self.temperature.try_into().map_err(|values: Vec<u16>| {
                    ProtocolError::chunk_snapshot_len(
                        ChunkSnapshotField::Temperature,
                        CHUNK_VOLUME,
                        values.len(),
                    )
                })?,
                pressure: self.pressure.try_into().map_err(|values: Vec<u16>| {
                    ProtocolError::chunk_snapshot_len(
                        ChunkSnapshotField::Pressure,
                        CHUNK_VOLUME,
                        values.len(),
                    )
                })?,
            }))
        };
        Ok(ChunkData::from_parts(coord, material, ext))
    }
}

#[cfg(test)]
mod tests {
    use super::{AUTH_CHALLENGE_BYTES, AuthRequest};
    use cosmos_core::identity::DisplayName;
    use ed25519_dalek::SigningKey;

    #[test]
    fn auth_request_round_trips_signed_identity_and_nonce_proof() {
        let request = AuthRequest::signed(
            &SigningKey::from_bytes(&[7; 32]),
            DisplayName::new("player-7").expect("display name"),
            [9; AUTH_CHALLENGE_BYTES],
            123,
            Some("INV-1234".into()),
        );

        let verified = request
            .verify([9; AUTH_CHALLENGE_BYTES])
            .expect("verify request");

        assert_eq!(verified.display_name().as_str(), "player-7");
        assert_eq!(verified.public_key_bytes(), request.identity.public_key);
        assert_eq!(request.invitation_code.as_deref(), Some("INV-1234"));
    }
}
