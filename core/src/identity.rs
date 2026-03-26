use std::fmt::{Display, Formatter};
use std::str::FromStr;

use bitcode::{Decode, Encode};
use data_encoding::BASE32_NOPAD;
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

const IDENTITY_CODE_PREFIX: &str = "COSMOS";
const IDENTITY_CODE_BYTES: usize = 8;
const IDENTITY_CODE_ENCODED_LEN: usize = 13;
pub const PUBLIC_KEY_BYTES: usize = 32;
pub const SIGNATURE_BYTES: usize = 64;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum IdentityError {
    #[error("display name must not be blank")]
    BlankDisplayName,
    #[error("identity code must start with COSMOS-")]
    MissingIdentityCodePrefix,
    #[error(
        "identity code payload must be {IDENTITY_CODE_ENCODED_LEN} base32 characters, got {actual}"
    )]
    InvalidIdentityCodeLength { actual: usize },
    #[error("identity code contains invalid base32 data")]
    InvalidIdentityCodeEncoding,
    #[error("identity public key bytes are invalid")]
    InvalidPublicKeyBytes,
    #[error("identity signature bytes are invalid")]
    InvalidSignatureBytes,
    #[error("identity signature verification failed")]
    InvalidSignature,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DisplayName(String);

impl DisplayName {
    pub fn new(value: impl Into<String>) -> Result<Self, IdentityError> {
        let value = value.into();
        if value.trim().is_empty() {
            return Err(IdentityError::BlankDisplayName);
        }
        Ok(Self(value))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Display for DisplayName {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Encode, Decode)]
pub struct IdentityCode([u8; IDENTITY_CODE_BYTES]);

impl IdentityCode {
    #[must_use]
    pub fn from_public_key(key: &VerifyingKey) -> Self {
        let public_key = key.to_bytes();
        Self(
            public_key[..IDENTITY_CODE_BYTES]
                .try_into()
                .expect("identity code slice must match exact byte length"),
        )
    }

    #[must_use]
    pub const fn from_bytes(bytes: [u8; IDENTITY_CODE_BYTES]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub const fn bytes(self) -> [u8; IDENTITY_CODE_BYTES] {
        self.0
    }

    fn encoded_payload(self) -> String {
        BASE32_NOPAD.encode(&self.0)
    }
}

impl Display for IdentityCode {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let payload = self.encoded_payload();
        write!(
            f,
            "{IDENTITY_CODE_PREFIX}-{}-{}-{}",
            &payload[..4],
            &payload[4..8],
            &payload[8..],
        )
    }
}

impl FromStr for IdentityCode {
    type Err = IdentityError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let Some(payload) = value.strip_prefix(&format!("{IDENTITY_CODE_PREFIX}-")) else {
            return Err(IdentityError::MissingIdentityCodePrefix);
        };
        let compact = payload.replace('-', "");
        if compact.len() != IDENTITY_CODE_ENCODED_LEN {
            return Err(IdentityError::InvalidIdentityCodeLength {
                actual: compact.len(),
            });
        }
        let bytes = BASE32_NOPAD
            .decode(compact.as_bytes())
            .map_err(|_| IdentityError::InvalidIdentityCodeEncoding)?;
        Ok(Self(
            bytes
                .try_into()
                .map_err(|_| IdentityError::InvalidIdentityCodeEncoding)?,
        ))
    }
}

impl Serialize for IdentityCode {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for IdentityCode {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        value.parse().map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedPlayerIdentity {
    public_key: VerifyingKey,
    display_name: DisplayName,
    signature: Signature,
}

impl SignedPlayerIdentity {
    #[must_use]
    pub fn sign(signing_key: &SigningKey, display_name: DisplayName) -> Self {
        let signature = signing_key.sign(display_name.as_str().as_bytes());
        Self {
            public_key: signing_key.verifying_key(),
            display_name,
            signature,
        }
    }

    #[must_use]
    pub fn public_key(&self) -> VerifyingKey {
        self.public_key
    }

    #[must_use]
    pub fn display_name(&self) -> &DisplayName {
        &self.display_name
    }

    #[must_use]
    pub fn signature(&self) -> Signature {
        self.signature
    }

    #[must_use]
    pub fn public_key_bytes(&self) -> [u8; PUBLIC_KEY_BYTES] {
        self.public_key.to_bytes()
    }

    #[must_use]
    pub fn signature_bytes(&self) -> [u8; SIGNATURE_BYTES] {
        self.signature.to_bytes()
    }

    #[must_use]
    pub fn code(&self) -> IdentityCode {
        IdentityCode::from_public_key(&self.public_key)
    }

    pub fn from_bytes(
        public_key: [u8; PUBLIC_KEY_BYTES],
        display_name: impl Into<String>,
        signature: [u8; SIGNATURE_BYTES],
    ) -> Result<Self, IdentityError> {
        let public_key = VerifyingKey::from_bytes(&public_key)
            .map_err(|_| IdentityError::InvalidPublicKeyBytes)?;
        let display_name = DisplayName::new(display_name)?;
        let signature = Signature::from_bytes(&signature);
        Ok(Self {
            public_key,
            display_name,
            signature,
        })
    }

    pub fn verify(&self) -> Result<(), IdentityError> {
        self.public_key
            .verify(self.display_name.as_str().as_bytes(), &self.signature)
            .map_err(|_| IdentityError::InvalidSignature)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DisplayName, IDENTITY_CODE_ENCODED_LEN, IdentityCode, IdentityError, SignedPlayerIdentity,
    };
    use ed25519_dalek::SigningKey;

    fn signing_key(seed: u8) -> SigningKey {
        SigningKey::from_bytes(&[seed; 32])
    }

    #[test]
    fn identity_code_round_trips_through_string_form() {
        let key = signing_key(7);
        let code = IdentityCode::from_public_key(&key.verifying_key());
        let text = code.to_string();

        assert_eq!(
            text.split('-').skip(1).collect::<String>().len(),
            IDENTITY_CODE_ENCODED_LEN
        );
        assert_eq!(
            text.parse::<IdentityCode>().expect("parse identity code"),
            code
        );
    }

    #[test]
    fn identity_code_rejects_wrong_prefix() {
        let error = "PLAYER-ABCD-EFGH-IJKLM"
            .parse::<IdentityCode>()
            .expect_err("wrong prefix must fail");

        assert_eq!(error, IdentityError::MissingIdentityCodePrefix);
    }

    #[test]
    fn signed_identity_verifies_display_name_signature() {
        let signed = SignedPlayerIdentity::sign(
            &signing_key(11),
            DisplayName::new("Commander").expect("display name"),
        );

        signed.verify().expect("signature must verify");
        assert_eq!(signed.display_name().as_str(), "Commander");
        assert_eq!(
            signed.code(),
            IdentityCode::from_public_key(&signed.public_key())
        );
    }

    #[test]
    fn signed_identity_round_trips_through_raw_bytes() {
        let signed = SignedPlayerIdentity::sign(
            &signing_key(19),
            DisplayName::new("player-19").expect("display name"),
        );

        let restored = SignedPlayerIdentity::from_bytes(
            signed.public_key_bytes(),
            signed.display_name().as_str(),
            signed.signature_bytes(),
        )
        .expect("restore signed identity");

        restored.verify().expect("restored signature must verify");
        assert_eq!(restored, signed);
    }

    #[test]
    fn blank_display_name_is_rejected() {
        let error = DisplayName::new("   ").expect_err("blank display name must fail");

        assert_eq!(error, IdentityError::BlankDisplayName);
    }
}
