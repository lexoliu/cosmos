use serde::Deserialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    English,
    Japanese,
    SimplifiedChinese,
    Korean,
}

impl Language {
    #[must_use]
    pub const fn all() -> [Self; 4] {
        [
            Self::English,
            Self::Japanese,
            Self::SimplifiedChinese,
            Self::Korean,
        ]
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::English => Self::Japanese,
            Self::Japanese => Self::SimplifiedChinese,
            Self::SimplifiedChinese => Self::Korean,
            Self::Korean => Self::English,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct MenuStrings {
    pub title: String,
    pub new_game: String,
    pub continue_game: String,
    pub continue_unavailable: String,
    pub game_mode: String,
    pub settings: String,
    pub exit: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GameModeStrings {
    pub survival: String,
    pub creative: String,
    pub educational: String,
    pub adventure: String,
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
    pub simplified_chinese: String,
    pub korean: String,
    pub back: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HudStrings {
    pub health: String,
    pub hunger: String,
    pub oxygen: String,
    pub body_temperature: String,
    pub radiation: String,
    pub quickbar: String,
    pub selected: String,
    pub target: String,
    pub no_target: String,
    pub next_hint: String,
    pub chat_hint: String,
    pub achievements: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HintStrings {
    pub find_trees: String,
    pub build_shelter: String,
    pub smelt_ingot: String,
    pub automate_line: String,
    pub launch_ship: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Strings {
    pub menu: MenuStrings,
    pub game_mode: GameModeStrings,
    pub loading: LoadingStrings,
    pub settings: SettingsStrings,
    pub hud: HudStrings,
    pub hints: HintStrings,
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
            Language::SimplifiedChinese => {
                include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/i18n/zh-CN.toml"))
            }
            Language::Korean => {
                include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/i18n/ko.toml"))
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

    #[must_use]
    pub fn language_label(&self, language: Language) -> &str {
        let settings = &self.strings.settings;
        match language {
            Language::English => &settings.english,
            Language::Japanese => &settings.japanese,
            Language::SimplifiedChinese => &settings.simplified_chinese,
            Language::Korean => &settings.korean,
        }
    }
}
