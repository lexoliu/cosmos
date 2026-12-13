//! Full 32-byte Ed25519 public-key server access control (`admins`, `banned`, `whitelist`).
//!
//! Short 64-bit `COSMOS-...` identity codes are strictly display-only and are never
//! accepted at security boundaries, preventing prefix-collision impersonation or ban evasion.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::protocol::PlayerPublicKey;

/// Reason why a verified player identity was denied admission to a server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum AccessDeniedReason {
    /// Player's 32-byte Ed25519 public key is in `banned`.
    #[error("player public key is banned from this server")]
    Banned,
    /// Server whitelist is enabled and player's 32-byte public key is not listed.
    #[error("player public key is not on the server whitelist")]
    NotWhitelisted,
    /// Server is invite-only and the player neither holds an active entry nor a valid invite.
    #[error("server requires a valid invitation code")]
    InviteRequired,
    /// Server has reached its configured `max_players` cap.
    #[error("server is full ({active}/{max} players)")]
    ServerFull {
        /// Currently connected players.
        active: usize,
        /// Configured player limit.
        max: usize,
    },
}

/// Authoritative server access-control configuration keyed by full 32-byte Ed25519 public keys.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerAccessConfig {
    /// When `true`, only keys present in `whitelist` (or `admins`) may connect.
    pub whitelist_enabled: bool,
    /// When `true`, new players must present a valid invitation token unless already whitelisted/admin.
    pub invite_only: bool,
    /// Optional maximum concurrent authenticated sessions.
    pub max_players: Option<usize>,
    /// Full 32-byte Ed25519 public keys with administrator privileges.
    pub admins: BTreeSet<PlayerPublicKey>,
    /// Full 32-byte Ed25519 public keys denied connection.
    pub banned: BTreeSet<PlayerPublicKey>,
    /// Full 32-byte Ed25519 public keys permitted when `whitelist_enabled` or `invite_only` is active.
    #[serde(alias = "allowed")]
    pub whitelist: BTreeSet<PlayerPublicKey>,
}

impl ServerAccessConfig {
    /// Returns `true` if the full 32-byte public key is in `admins`.
    #[must_use]
    pub fn is_admin(&self, public_key: PlayerPublicKey) -> bool {
        self.admins.contains(&public_key)
    }

    /// Returns `true` if the full 32-byte public key is in `banned`.
    #[must_use]
    pub fn is_banned(&self, public_key: PlayerPublicKey) -> bool {
        self.banned.contains(&public_key)
    }

    /// Returns `true` if the full 32-byte public key is in `whitelist`.
    #[must_use]
    pub fn is_whitelisted(&self, public_key: PlayerPublicKey) -> bool {
        self.whitelist.contains(&public_key)
    }

    /// Grants administrator status to `public_key`.
    pub fn add_admin(&mut self, public_key: PlayerPublicKey) -> bool {
        self.admins.insert(public_key)
    }

    /// Revokes administrator status from `public_key`.
    pub fn remove_admin(&mut self, public_key: PlayerPublicKey) -> bool {
        self.admins.remove(&public_key)
    }

    /// Bans `public_key` from connecting.
    pub fn ban(&mut self, public_key: PlayerPublicKey) -> bool {
        self.banned.insert(public_key)
    }

    /// Removes `public_key` from `banned`.
    pub fn unban(&mut self, public_key: PlayerPublicKey) -> bool {
        self.banned.remove(&public_key)
    }

    /// Adds `public_key` to `whitelist`.
    pub fn whitelist_add(&mut self, public_key: PlayerPublicKey) -> bool {
        self.whitelist.insert(public_key)
    }

    /// Removes `public_key` from `whitelist`.
    pub fn whitelist_remove(&mut self, public_key: PlayerPublicKey) -> bool {
        self.whitelist.remove(&public_key)
    }

    /// Evaluates admission for a cryptographically verified 32-byte Ed25519 public key.
    ///
    /// Order of checks:
    /// 1. `banned` always takes precedence (even over `admins`/`whitelist`).
    /// 2. `whitelist_enabled` requires membership in `whitelist` or `admins`.
    /// 3. `invite_only` requires membership in `whitelist`, `admins`, or `has_valid_invite`.
    /// 4. `max_players` rejects connections once `active_players >= max`.
    ///
    /// # Errors
    /// Returns [`AccessDeniedReason`] if the key is banned, missing from an active whitelist,
    /// lacks an invitation on an invite-only server, or if the server is at `max_players`.
    pub fn authorize(
        &self,
        public_key: PlayerPublicKey,
        has_valid_invite: bool,
        active_players: usize,
    ) -> Result<(), AccessDeniedReason> {
        if self.is_banned(public_key) {
            return Err(AccessDeniedReason::Banned);
        }
        let privileged_or_listed = self.is_admin(public_key) || self.is_whitelisted(public_key);
        if self.whitelist_enabled && !privileged_or_listed {
            return Err(AccessDeniedReason::NotWhitelisted);
        }
        if self.invite_only && !privileged_or_listed && !has_valid_invite {
            return Err(AccessDeniedReason::InviteRequired);
        }
        if let Some(max) = self.max_players
            && active_players >= max
        {
            return Err(AccessDeniedReason::ServerFull {
                active: active_players,
                max,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{AccessDeniedReason, ServerAccessConfig};
    use crate::protocol::PlayerPublicKey;

    #[test]
    fn full_32_byte_keys_defeat_64_bit_short_code_prefix_collisions() {
        // Two distinct 32-byte public keys that share the exact same first 8 bytes
        // (and therefore the exact same 64-bit COSMOS-... display short code).
        let mut admin_bytes = [0xaa_u8; 32];
        admin_bytes[..8].copy_from_slice(&[0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0]);
        let mut attacker_bytes = [0xbb_u8; 32];
        attacker_bytes[..8].copy_from_slice(&[0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0]);

        let admin_key = PlayerPublicKey::from_bytes(admin_bytes);
        let attacker_key = PlayerPublicKey::from_bytes(attacker_bytes);

        // Confirm their display short codes collide.
        assert_eq!(
            admin_key.display_short_code(),
            attacker_key.display_short_code()
        );
        assert_ne!(admin_key, attacker_key);

        let mut access = ServerAccessConfig {
            whitelist_enabled: true,
            ..ServerAccessConfig::default()
        };
        access.add_admin(admin_key);
        access.whitelist_add(admin_key);

        assert!(access.is_admin(admin_key));
        assert!(!access.is_admin(attacker_key));
        assert!(access.authorize(admin_key, false, 0).is_ok());
        assert_eq!(
            access.authorize(attacker_key, false, 0),
            Err(AccessDeniedReason::NotWhitelisted)
        );

        // Banning attacker_key must not ban admin_key, and vice versa.
        access.ban(attacker_key);
        assert!(access.is_banned(attacker_key));
        assert!(!access.is_banned(admin_key));
        assert_eq!(
            access.authorize(attacker_key, false, 0),
            Err(AccessDeniedReason::Banned)
        );
        assert!(access.authorize(admin_key, false, 0).is_ok());
    }

    #[test]
    fn server_access_toml_parses_full_hex_and_rejects_short_codes() {
        let valid_toml = r#"
            whitelist_enabled = true
            invite_only = false
            max_players = 32
            admins = ["8f4b2e9c1a7d3065b4c8e2f190a3d7c5e1b8f4a29c0d6e3f7a1b5c9d2e4f8a01"]
            banned = []
            whitelist = ["8f4b2e9c1a7d3065b4c8e2f190a3d7c5e1b8f4a29c0d6e3f7a1b5c9d2e4f8a01"]
        "#;
        let parsed: ServerAccessConfig = toml::from_str(valid_toml).expect("parse valid access");
        assert!(parsed.whitelist_enabled);
        assert_eq!(parsed.admins.len(), 1);
        assert_eq!(parsed.whitelist.len(), 1);

        let short_code_toml = r#"
            admins = ["COSMOS-R5FS-5HA2-PUI2W"]
        "#;
        assert!(toml::from_str::<ServerAccessConfig>(short_code_toml).is_err());
    }
}
