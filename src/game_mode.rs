use crate::i18n::GameModeStrings;

use serde::{Deserialize, Serialize};
use std::str::FromStr;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, clap::ValueEnum,
)]
pub enum GameMode {
    #[default]
    Survival,
    Creative,
    Educational,
    Adventure,
}

impl GameMode {
    pub const ALL: [Self; 4] = [
        Self::Survival,
        Self::Creative,
        Self::Educational,
        Self::Adventure,
    ];

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Survival => Self::Creative,
            Self::Creative => Self::Educational,
            Self::Educational => Self::Adventure,
            Self::Adventure => Self::Survival,
        }
    }

    #[must_use]
    pub const fn previous(self) -> Self {
        match self {
            Self::Survival => Self::Adventure,
            Self::Creative => Self::Survival,
            Self::Educational => Self::Creative,
            Self::Adventure => Self::Educational,
        }
    }

    #[must_use]
    pub fn label(self, strings: &GameModeStrings) -> &str {
        match self {
            Self::Survival => &strings.survival,
            Self::Creative => &strings.creative,
            Self::Educational => &strings.educational,
            Self::Adventure => &strings.adventure,
        }
    }

    #[must_use]
    pub const fn label_key(self) -> &'static str {
        match self {
            Self::Survival => "survival",
            Self::Creative => "creative",
            Self::Educational => "educational",
            Self::Adventure => "adventure",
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
