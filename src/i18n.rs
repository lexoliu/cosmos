use serde::Deserialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    English,
    Japanese,
}

impl Language {
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::English => Self::Japanese,
            Self::Japanese => Self::English,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct MenuStrings {
    pub title: String,
    pub single_player: String,
    pub multi_player: String,
    pub settings: String,
    pub quit: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LoadingStrings {
    pub title: String,
    pub generate_world: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SettingsStrings {
    pub title: String,
    pub language: String,
    pub english: String,
    pub japanese: String,
    pub back: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HudStrings {
    pub health: String,
    pub hunger: String,
    pub oxygen: String,
    pub quickbar: String,
    pub target: String,
    pub no_target: String,
    pub chat_hint: String,
    pub achievements: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Strings {
    pub menu: MenuStrings,
    pub loading: LoadingStrings,
    pub settings: SettingsStrings,
    pub hud: HudStrings,
}

#[derive(Debug, Clone)]
pub struct Localizer {
    language: Language,
    strings: Strings,
}

impl Localizer {
    #[must_use]
    pub fn load(language: Language) -> Self {
        let source = match language {
            Language::English => {
                include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/i18n/en.toml"))
            }
            Language::Japanese => {
                include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/i18n/ja.toml"))
            }
        };
        let strings: Strings = toml::from_str(source).expect("failed to parse localization file");
        Self { language, strings }
    }

    #[must_use]
    pub fn language(&self) -> Language {
        self.language
    }

    #[must_use]
    pub fn strings(&self) -> &Strings {
        &self.strings
    }
}
