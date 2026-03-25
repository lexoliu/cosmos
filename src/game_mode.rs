use crate::i18n::GameModeStrings;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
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
}
