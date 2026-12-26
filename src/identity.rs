use std::collections::BTreeSet;
use std::fmt::{Debug, Formatter};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Context;
use bip39::{Language as Bip39Language, Mnemonic};
use cosmos_core::identity::{DisplayName, IdentityCode, IdentityError, SignedPlayerIdentity};
use cosmos_net::{AUTH_CHALLENGE_BYTES, AuthRequest};
use data_encoding::BASE32_NOPAD;
use ed25519_dalek::{SigningKey, VerifyingKey};
use rand_core::OsRng;
use serde::{Deserialize, Serialize};
use thiserror::Error;

const SIGNING_KEY_LEN: usize = 32;

/// Expected number of words in a 256-bit BIP-39 recovery mnemonic.
pub const MNEMONIC_WORD_COUNT: usize = 24;

/// Canonical display prefix for 13-character RFC 4648 Base32 short codes.
pub const SHORT_CODE_PREFIX: &str = "COSMOS-";

/// Exact Base32 character count for an 8-byte (64-bit) identity prefix without padding.
pub const SHORT_CODE_BASE32_LEN: usize = 13;

/// Typed errors returned during mnemonic or keyfile identity recovery.
#[derive(Debug, Error)]
pub enum IdentityRecoveryError {
    /// Provided mnemonic did not contain 24 words.
    #[error("mnemonic must contain {expected} words, got {actual}")]
    InvalidMnemonicWordCount {
        /// Expected word count (24).
        expected: usize,
        /// Actual whitespace-delimited word count.
        actual: usize,
    },
    /// Mnemonic failed BIP-39 wordlist or checksum validation.
    #[error("invalid BIP-39 mnemonic: {0}")]
    InvalidMnemonic(String),
    /// Decoded mnemonic entropy length did not match 32-byte Ed25519 secret keys.
    #[error("mnemonic entropy must be {expected} bytes, got {actual}")]
    InvalidEntropyLength {
        /// Expected byte length (32).
        expected: usize,
        /// Decoded entropy length.
        actual: usize,
    },
    /// Key file length did not match 32-byte Ed25519 secret keys.
    #[error("identity key {} must be exactly {expected} bytes, got {actual}", path.display())]
    InvalidKeyfileLength {
        /// Path to the invalid key file.
        path: PathBuf,
        /// Expected byte length (32).
        expected: usize,
        /// Actual byte length.
        actual: usize,
    },
    /// Filesystem error reading, backing up, or writing key files.
    #[error("identity I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Formats an [`IdentityCode`] in the canonical 13-character RFC 4648 Base32
/// display form (`COSMOS-<13 Base32 chars>`, e.g. `COSMOS-R5FS5HA2PUI2W`).
#[must_use]
pub fn format_short_code(code: IdentityCode) -> String {
    let encoded = BASE32_NOPAD.encode(&code.bytes());
    format!("{SHORT_CODE_PREFIX}{encoded}")
}

/// Parses a friend/player short code (`COSMOS-R5FS5HA2PUI2W` or legacy
/// hyphenated `COSMOS-XXXX-XXXX-XXXXX`), normalizing ASCII case and whitespace.
///
/// # Errors
///
/// Returns [`IdentityError`] if `input` is not a valid identity short code.
pub fn parse_short_code(input: &str) -> Result<IdentityCode, IdentityError> {
    input.trim().to_ascii_uppercase().parse::<IdentityCode>()
}

/// Local Ed25519 player identity backed by `identity.key`.
pub struct LocalIdentity {
    signing_key: SigningKey,
}

impl Debug for LocalIdentity {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalIdentity")
            .field("code", &self.short_code())
            .finish_non_exhaustive()
    }
}

impl LocalIdentity {
    /// Constructs a [`LocalIdentity`] deterministically from raw 32-byte Ed25519 secret material.
    #[must_use]
    pub fn from_secret_bytes(secret_bytes: [u8; SIGNING_KEY_LEN]) -> Self {
        Self {
            signing_key: SigningKey::from_bytes(&secret_bytes),
        }
    }

    /// Loads `path` or generates and persists a fresh Ed25519 key pair.
    ///
    /// # Errors
    ///
    /// Returns an error if reading an existing keyfile or creating/writing `path` fails.
    pub fn load_or_generate(path: &Path) -> anyhow::Result<Self> {
        if path.exists() {
            return Self::load(path);
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create identity directory {}", parent.display()))?;
        }
        let signing_key = SigningKey::generate(&mut OsRng);
        std::fs::write(path, signing_key.to_bytes())
            .with_context(|| format!("write identity key {}", path.display()))?;
        Ok(Self { signing_key })
    }

    /// Loads and validates a 32-byte Ed25519 secret key from `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if reading `path` fails or its byte length is not 32 bytes.
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("read identity key {}", path.display()))?;
        let actual = bytes.len();
        let key_bytes: [u8; SIGNING_KEY_LEN] =
            bytes
                .try_into()
                .map_err(|_| IdentityRecoveryError::InvalidKeyfileLength {
                    path: path.to_path_buf(),
                    expected: SIGNING_KEY_LEN,
                    actual,
                })?;
        Ok(Self {
            signing_key: SigningKey::from_bytes(&key_bytes),
        })
    }

    /// Derives the 24-word English BIP-39 mnemonic phrase for this identity.
    ///
    /// Callers must display this once to the user and never persist it on disk.
    ///
    /// # Panics
    ///
    /// Panics if the 32-byte secret key fails BIP-39 mnemonic encoding (unreachable).
    #[must_use]
    pub fn export_mnemonic(&self) -> String {
        Mnemonic::from_entropy(&self.signing_key.to_bytes())
            .expect("32-byte Ed25519 secret must produce a 24-word BIP-39 mnemonic")
            .to_string()
    }

    /// Deterministically rebuilds a [`LocalIdentity`] from a 24-word BIP-39 mnemonic.
    ///
    /// # Errors
    ///
    /// Returns [`IdentityRecoveryError`] if the phrase does not have 24 valid
    /// English BIP-39 words or fails checksum/entropy validation.
    pub fn from_mnemonic(phrase: &str) -> Result<Self, IdentityRecoveryError> {
        let words = phrase.split_whitespace().collect::<Vec<_>>();
        if words.len() != MNEMONIC_WORD_COUNT {
            return Err(IdentityRecoveryError::InvalidMnemonicWordCount {
                expected: MNEMONIC_WORD_COUNT,
                actual: words.len(),
            });
        }
        let normalized = words.join(" ").to_ascii_lowercase();
        let mnemonic = Mnemonic::parse_in(Bip39Language::English, &normalized)
            .map_err(|error| IdentityRecoveryError::InvalidMnemonic(error.to_string()))?;
        let entropy = mnemonic.to_entropy();
        let actual = entropy.len();
        let key_bytes: [u8; SIGNING_KEY_LEN] =
            entropy
                .try_into()
                .map_err(|_| IdentityRecoveryError::InvalidEntropyLength {
                    expected: SIGNING_KEY_LEN,
                    actual,
                })?;
        Ok(Self::from_secret_bytes(key_bytes))
    }

    /// Exports the 32-byte private key file to `dest`.
    ///
    /// # Errors
    ///
    /// Returns an error if creating parent directories or writing `dest` fails.
    pub fn export_keyfile(&self, dest: &Path) -> anyhow::Result<()> {
        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create key export directory {}", parent.display()))?;
        }
        std::fs::write(dest, self.signing_key.to_bytes())
            .with_context(|| format!("write exported identity key {}", dest.display()))?;
        Ok(())
    }

    /// Saves this identity into `target`, renaming any pre-existing `target` to
    /// `identity.key.bak.<timestamp>` before writing so no key is overwritten.
    ///
    /// # Errors
    ///
    /// Returns an error if creating directories, backing up `target`, or writing fails.
    pub fn write_with_backup(&self, target: &Path) -> anyhow::Result<Option<PathBuf>> {
        if let Some(parent) = target.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create identity directory {}", parent.display()))?;
        }
        let backup = backup_existing_keyfile(target)?;
        std::fs::write(target, self.signing_key.to_bytes())
            .with_context(|| format!("write identity key {}", target.display()))?;
        Ok(backup)
    }

    /// Imports an external keyfile from `source` into `target`, backing up any
    /// previous key at `target` to `identity.key.bak.<timestamp>`.
    ///
    /// # Errors
    ///
    /// Returns an error if loading `source` or writing/backing up `target` fails.
    pub fn import_keyfile_with_backup(
        source: &Path,
        target: &Path,
    ) -> anyhow::Result<(Self, Option<PathBuf>)> {
        let imported = Self::load(source)?;
        let backup = imported.write_with_backup(target)?;
        Ok((imported, backup))
    }

    /// Restores an identity from a 24-word BIP-39 `phrase` into `target`,
    /// backing up any previous key at `target` to `identity.key.bak.<timestamp>`.
    ///
    /// # Errors
    ///
    /// Returns an error if `phrase` is invalid or writing/backing up `target` fails.
    pub fn import_mnemonic_with_backup(
        phrase: &str,
        target: &Path,
    ) -> anyhow::Result<(Self, Option<PathBuf>)> {
        let imported = Self::from_mnemonic(phrase)?;
        let backup = imported.write_with_backup(target)?;
        Ok((imported, backup))
    }

    /// Returns the Ed25519 verifying (public) key.
    #[must_use]
    pub fn public_key(&self) -> VerifyingKey {
        self.signing_key.verifying_key()
    }

    /// Returns the 8-byte identity code derived from the public key.
    #[must_use]
    pub fn code(&self) -> IdentityCode {
        IdentityCode::from_public_key(&self.public_key())
    }

    /// Returns the canonical 13-character RFC 4648 Base32 short code string.
    #[must_use]
    pub fn short_code(&self) -> String {
        format_short_code(self.code())
    }

    /// Signs `display_name` with the local Ed25519 private key.
    #[must_use]
    pub fn sign_display_name(&self, display_name: DisplayName) -> SignedPlayerIdentity {
        SignedPlayerIdentity::sign(&self.signing_key, display_name)
    }

    /// Builds a signed server authentication request.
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

    /// Returns the raw 32-byte Ed25519 secret key bytes.
    #[must_use]
    pub fn secret_bytes(&self) -> [u8; SIGNING_KEY_LEN] {
        self.signing_key.to_bytes()
    }
}

fn backup_existing_keyfile(target: &Path) -> std::io::Result<Option<PathBuf>> {
    if !target.exists() {
        return Ok(None);
    }
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs());
    let file_name = target
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("identity.key");
    let parent = target.parent().unwrap_or_else(|| Path::new("."));

    let mut suffix = 0u32;
    loop {
        let candidate_name = if suffix == 0 {
            format!("{file_name}.bak.{timestamp}")
        } else {
            format!("{file_name}.bak.{timestamp}.{suffix}")
        };
        let candidate = parent.join(candidate_name);
        if !candidate.exists() {
            std::fs::rename(target, &candidate)?;
            return Ok(Some(candidate));
        }
        suffix += 1;
    }
}

/// Client-side friend list persisted to `friends.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FriendList {
    codes: BTreeSet<IdentityCode>,
}

impl FriendList {
    /// Loads `path` or returns an empty friend list when absent.
    ///
    /// # Errors
    ///
    /// Returns an error if reading or parsing `path` fails.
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

    /// Persists the friend list to `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if creating parent directories, serializing, or writing `path` fails.
    ///
    /// # Panics
    ///
    /// Panics if `path` has no parent directory.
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

    /// Inserts `code` and returns `true` if it was not already present.
    #[must_use]
    pub fn insert(&mut self, code: IdentityCode) -> bool {
        self.codes.insert(code)
    }

    /// Removes `code` and returns `true` if it was present.
    #[must_use]
    pub fn remove(&mut self, code: &IdentityCode) -> bool {
        self.codes.remove(code)
    }

    /// Returns `true` if `code` is in the friend list.
    #[must_use]
    pub fn contains(&self, code: &IdentityCode) -> bool {
        self.codes.contains(code)
    }

    /// Returns the number of saved friends.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.codes.len()
    }

    /// Returns `true` when the friend list is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    /// Iterates saved friend codes in deterministic sorted order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &IdentityCode> {
        self.codes.iter()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct FriendListFile {
    codes: Vec<IdentityCode>,
}

/// Returns the default path for the local Ed25519 private key file.
///
/// # Panics
///
/// Panics if the platform data directory is unavailable.
#[must_use]
pub fn default_identity_path() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| panic!("data directory is unavailable"))
        .join("cosmos")
        .join("identity.key")
}

/// Returns the default path for the client-side friend list file.
///
/// # Panics
///
/// Panics if the platform data directory is unavailable.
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

    use crate::identity::{
        FriendList, LocalIdentity, MNEMONIC_WORD_COUNT, SHORT_CODE_BASE32_LEN, SHORT_CODE_PREFIX,
        format_short_code, parse_short_code,
    };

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
    fn canonical_short_code_uses_13_char_rfc4648_base32_and_round_trips() {
        let identity = LocalIdentity::from_secret_bytes([42; 32]);
        let formatted = identity.short_code();
        let payload = formatted
            .strip_prefix(SHORT_CODE_PREFIX)
            .expect("COSMOS- prefix");
        assert_eq!(payload.len(), SHORT_CODE_BASE32_LEN);
        assert!(!payload.contains('-'));
        assert!(!payload.contains('='));

        let parsed = parse_short_code(&formatted).expect("parse canonical short code");
        assert_eq!(parsed, identity.code());
        assert_eq!(format_short_code(parsed), formatted);

        // Spec example format check
        let spec_example = parse_short_code("COSMOS-R5FS5HA2PUI2W").expect("spec example");
        assert_eq!(format_short_code(spec_example), "COSMOS-R5FS5HA2PUI2W");
    }

    #[test]
    fn bip39_24_word_mnemonic_deterministically_restores_ed25519_identity() {
        let original = LocalIdentity::from_secret_bytes([0x5a; 32]);
        let phrase = original.export_mnemonic();
        let words = phrase.split_whitespace().collect::<Vec<_>>();
        assert_eq!(words.len(), MNEMONIC_WORD_COUNT);

        // Whitespace and casing variations still restore identically.
        let messy_phrase = format!("  {}  ", words.join("  ").to_uppercase());
        let restored = LocalIdentity::from_mnemonic(&messy_phrase).expect("restore mnemonic");

        assert_eq!(restored.secret_bytes(), original.secret_bytes());
        assert_eq!(restored.public_key(), original.public_key());
        assert_eq!(restored.short_code(), original.short_code());
    }

    #[test]
    fn bip39_rejects_wrong_word_count_and_bad_checksum() {
        assert!(LocalIdentity::from_mnemonic("abandon abandon abandon").is_err());

        let original = LocalIdentity::from_secret_bytes([0x11; 32]);
        let mut words = original
            .export_mnemonic()
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        words[0] = if words[0] == "abandon" {
            "ability".to_owned()
        } else {
            "abandon".to_owned()
        };
        assert!(LocalIdentity::from_mnemonic(&words.join(" ")).is_err());
    }

    #[test]
    fn keyfile_import_creates_bak_backup_before_replacing() {
        let dir = tempdir().expect("tempdir");
        let target = dir.path().join("identity.key");
        let external = dir.path().join("external.key");

        let original = LocalIdentity::from_secret_bytes([1; 32]);
        original.export_keyfile(&target).expect("write original");

        let replacement = LocalIdentity::from_secret_bytes([2; 32]);
        replacement
            .export_keyfile(&external)
            .expect("write external");

        let (imported, backup) =
            LocalIdentity::import_keyfile_with_backup(&external, &target).expect("import keyfile");
        let backup_path = backup.expect("backup path must be created");

        assert!(backup_path.exists());
        assert!(
            backup_path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("identity.key.bak.")
        );
        assert_eq!(imported.secret_bytes(), replacement.secret_bytes());
        assert_eq!(
            LocalIdentity::load(&target).unwrap().secret_bytes(),
            replacement.secret_bytes()
        );
        assert_eq!(
            LocalIdentity::load(&backup_path).unwrap().secret_bytes(),
            original.secret_bytes()
        );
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

        let displayed = friends
            .iter()
            .copied()
            .map(format_short_code)
            .collect::<Vec<_>>();

        assert_eq!(
            displayed,
            vec![format_short_code(alpha), format_short_code(beta)]
        );
    }
}
