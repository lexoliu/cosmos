use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::i18n::Localizer;

/// Playable game mode ruleset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, clap::ValueEnum)]
pub enum GameMode {
    /// Scarce resources, survival stats, and hazards enabled.
    #[default]
    Survival,
    /// Unrestricted building with full material access.
    Creative,
    /// Guided scripting and robotics sandbox.
    Educational,
    /// Exploration-focused progression with world hazards.
    Adventure,
}

impl GameMode {
    /// All supported game modes in display order.
    pub const ALL: [Self; 4] = [
        Self::Survival,
        Self::Creative,
        Self::Educational,
        Self::Adventure,
    ];

    /// Cycles forward to the next game mode.
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Survival => Self::Creative,
            Self::Creative => Self::Educational,
            Self::Educational => Self::Adventure,
            Self::Adventure => Self::Survival,
        }
    }

    /// Cycles backward to the previous game mode.
    #[must_use]
    pub const fn previous(self) -> Self {
        match self {
            Self::Survival => Self::Adventure,
            Self::Creative => Self::Survival,
            Self::Educational => Self::Creative,
            Self::Adventure => Self::Educational,
        }
    }

    /// Returns the localized display label for this game mode.
    #[must_use]
    pub fn label(self, localizer: &Localizer) -> &str {
        localizer.get(self.i18n_key())
    }

    /// Returns the short key suffix (`survival`, `creative`, ...).
    #[must_use]
    pub const fn label_key(self) -> &'static str {
        match self {
            Self::Survival => "survival",
            Self::Creative => "creative",
            Self::Educational => "educational",
            Self::Adventure => "adventure",
        }
    }

    /// Returns the full dotted localization key (`game_mode.*`).
    #[must_use]
    pub const fn i18n_key(self) -> &'static str {
        match self {
            Self::Survival => "game_mode.survival",
            Self::Creative => "game_mode.creative",
            Self::Educational => "game_mode.educational",
            Self::Adventure => "game_mode.adventure",
        }
    }
}

impl FromStr for GameMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "survival" => Ok(Self::Survival),
            "creative" => Ok(Self::Creative),
            "educational" => Ok(Self::Educational),
            "adventure" => Ok(Self::Adventure),
            other => Err(format!("unknown game mode {other}")),
        }
    }
}
