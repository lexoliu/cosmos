use std::collections::BTreeSet;
use std::fmt::{Debug, Formatter};
use std::path::{Path, PathBuf};

use anyhow::Context;
use cosmos_core::identity::{DisplayName, IdentityCode, SignedPlayerIdentity};
use cosmos_net::{AUTH_CHALLENGE_BYTES, AuthRequest};
use ed25519_dalek::{SigningKey, VerifyingKey};
use rand_core::OsRng;
use serde::{Deserialize, Serialize};

const SIGNING_KEY_LEN: usize = 32;

pub struct LocalIdentity {
    signing_key: SigningKey,
}

impl Debug for LocalIdentity {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalIdentity")
            .field("code", &self.code())
            .finish_non_exhaustive()
    }
}

impl LocalIdentity {
    #[must_use]
    pub fn from_secret_bytes(secret_bytes: [u8; SIGNING_KEY_LEN]) -> Self {
        Self {
            signing_key: SigningKey::from_bytes(&secret_bytes),
        }
    }

    pub fn load_or_generate(path: &Path) -> anyhow::Result<Self> {
        if path.exists() {
            return Self::load(path);
        }
        let Some(parent) = path.parent() else {
            panic!("identity path {} has no parent directory", path.display());
        };
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create identity directory {}", parent.display()))?;
        let signing_key = SigningKey::generate(&mut OsRng);
        std::fs::write(path, signing_key.to_bytes())
            .with_context(|| format!("write identity key {}", path.display()))?;
        Ok(Self { signing_key })
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("read identity key {}", path.display()))?;
        let key_bytes: [u8; SIGNING_KEY_LEN] = bytes.try_into().map_err(|bytes: Vec<u8>| {
            anyhow::anyhow!(
                "identity key {} must be exactly {SIGNING_KEY_LEN} bytes, got {}",
                path.display(),
                bytes.len()
            )
        })?;
        Ok(Self {
            signing_key: SigningKey::from_bytes(&key_bytes),
        })
    }

    #[must_use]
    pub fn public_key(&self) -> VerifyingKey {
        self.signing_key.verifying_key()
    }

    #[must_use]
    pub fn code(&self) -> IdentityCode {
        IdentityCode::from_public_key(&self.public_key())
    }

    #[must_use]
    pub fn sign_display_name(&self, display_name: DisplayName) -> SignedPlayerIdentity {
        SignedPlayerIdentity::sign(&self.signing_key, display_name)
    }

    #[must_use]
    pub fn sign_auth_request(
        &self,
        display_name: DisplayName,
        challenge_nonce: [u8; AUTH_CHALLENGE_BYTES],
        timestamp_millis: u64,
        invitation_code: Option<String>,
    ) -> AuthRequest {
        AuthRequest::signed(
            &self.signing_key,
            display_name,
            challenge_nonce,
            timestamp_millis,
            invitation_code,
        )
    }

    #[must_use]
    pub fn secret_bytes(&self) -> [u8; SIGNING_KEY_LEN] {
        self.signing_key.to_bytes()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FriendList {
    codes: BTreeSet<IdentityCode>,
}

impl FriendList {
    pub fn load_or_default(path: &Path) -> anyhow::Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let source = std::fs::read_to_string(path)
            .with_context(|| format!("read friends file {}", path.display()))?;
        let file: FriendListFile = toml::from_str(&source)
            .with_context(|| format!("parse friends file {}", path.display()))?;
        Ok(Self {
            codes: file.codes.into_iter().collect(),
        })
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        let Some(parent) = path.parent() else {
            panic!("friends path {} has no parent directory", path.display());
        };
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create friends directory {}", parent.display()))?;
        let source = toml::to_string_pretty(&FriendListFile {
            codes: self.codes.iter().copied().collect(),
        })
        .context("serialize friends file")?;
        std::fs::write(path, source)
            .with_context(|| format!("write friends file {}", path.display()))
    }

    #[must_use]
    pub fn insert(&mut self, code: IdentityCode) -> bool {
        self.codes.insert(code)
    }

    #[must_use]
    pub fn remove(&mut self, code: &IdentityCode) -> bool {
        self.codes.remove(code)
    }

    #[must_use]
    pub fn contains(&self, code: &IdentityCode) -> bool {
        self.codes.contains(code)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.codes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &IdentityCode> {
        self.codes.iter()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct FriendListFile {
    codes: Vec<IdentityCode>,
}

#[must_use]
pub fn default_identity_path() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| panic!("data directory is unavailable"))
        .join("cosmos")
        .join("identity.key")
}

#[must_use]
pub fn default_friends_path() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| panic!("data directory is unavailable"))
        .join("cosmos")
        .join("friends.toml")
}

#[cfg(test)]
mod tests {
    use cosmos_core::identity::{DisplayName, IdentityCode};
    use tempfile::tempdir;

    use crate::identity::{FriendList, LocalIdentity};

    #[test]
    fn local_identity_generation_persists_same_secret_key() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("identity.key");

        let generated = LocalIdentity::load_or_generate(&path).expect("generate identity");
        let reloaded = LocalIdentity::load_or_generate(&path).expect("reload identity");

        assert_eq!(generated.secret_bytes(), reloaded.secret_bytes());
        assert_eq!(generated.code(), reloaded.code());
    }

    #[test]
    fn local_identity_signs_verifiable_display_name() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("identity.key");
        let identity = LocalIdentity::load_or_generate(&path).expect("generate identity");
        let signed =
            identity.sign_display_name(DisplayName::new("Commander").expect("display name"));

        signed.verify().expect("verify signature");
        assert_eq!(signed.code(), identity.code());
    }

    #[test]
    fn friend_list_round_trips_and_deduplicates_codes() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("friends.toml");
        let alpha = IdentityCode::from_bytes([1; 8]);
        let beta = IdentityCode::from_bytes([2; 8]);
        let mut friends = FriendList::default();

        assert!(friends.insert(alpha));
        assert!(!friends.insert(alpha));
        assert!(friends.insert(beta));
        friends.save(&path).expect("save friends");

        let reloaded = FriendList::load_or_default(&path).expect("reload friends");
        let codes = reloaded.iter().copied().collect::<Vec<_>>();

        assert_eq!(reloaded.len(), 2);
        assert_eq!(codes, vec![alpha, beta]);
        assert!(reloaded.contains(&alpha));
        assert!(reloaded.contains(&beta));
    }

    #[test]
    fn missing_friends_file_loads_empty_list() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("friends.toml");

        let friends = FriendList::load_or_default(&path).expect("load missing friends file");

        assert!(friends.is_empty());
    }

    #[test]
    fn friend_list_iteration_is_stable_for_settings_display() {
        let alpha = IdentityCode::from_bytes([1; 8]);
        let beta = IdentityCode::from_bytes([2; 8]);
        let mut friends = FriendList::default();

        assert!(friends.insert(beta));
        assert!(friends.insert(alpha));

        let displayed = friends.iter().map(ToString::to_string).collect::<Vec<_>>();

        assert_eq!(displayed, vec![alpha.to_string(), beta.to_string()]);
    }
}
