use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::{Deserialize, Serialize};
use winit::keyboard::Key;

use crate::i18n::Language;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GraphicsQuality {
    Standard,
    High,
}

impl GraphicsQuality {
    #[must_use]
    pub const fn all() -> [Self; 2] {
        [Self::Standard, Self::High]
    }
}

impl Default for GraphicsQuality {
    fn default() -> Self {
        Self::Standard
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AudioLevels {
    pub master: f32,
    pub music: f32,
    pub effects: f32,
    pub voice: f32,
    pub ambient: f32,
}

impl Default for AudioLevels {
    fn default() -> Self {
        Self {
            master: 1.0,
            music: 0.8,
            effects: 1.0,
            voice: 1.0,
            ambient: 0.9,
        }
    }
}

impl AudioLevels {
    pub fn validate(self) {
        validate_gain("master", self.master);
        validate_gain("music", self.music);
        validate_gain("effects", self.effects);
        validate_gain("voice", self.voice);
        validate_gain("ambient", self.ambient);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameplaySettings {
    pub hints_enabled: bool,
    pub coordinates_visible: bool,
}

impl Default for GameplaySettings {
    fn default() -> Self {
        Self {
            hints_enabled: true,
            coordinates_visible: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharacterBinding {
    key: char,
}

impl CharacterBinding {
    #[must_use]
    pub fn new(key: char) -> Self {
        assert!(
            key.is_ascii_alphanumeric(),
            "unsupported key binding {key:?}; only ASCII letters and digits are supported"
        );
        Self {
            key: key.to_ascii_lowercase(),
        }
    }

    #[must_use]
    pub fn from_key(key: &Key) -> Option<Self> {
        let Key::Character(text) = key else {
            return None;
        };
        let mut chars = text.chars();
        let key = chars.next()?;
        if chars.next().is_some() || !key.is_ascii_alphanumeric() {
            return None;
        }
        Some(Self::new(key))
    }

    #[must_use]
    pub const fn key(self) -> char {
        self.key
    }

    #[must_use]
    pub fn label(self) -> String {
        self.key.to_ascii_uppercase().to_string()
    }

    #[must_use]
    pub fn matches(self, key: &Key) -> bool {
        Self::from_key(key) == Some(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BindingAction {
    MoveForward,
    MoveBackward,
    MoveLeft,
    MoveRight,
    OpenChat,
    ToggleScriptEditor,
}

impl BindingAction {
    #[must_use]
    pub const fn all() -> [Self; 6] {
        [
            Self::MoveForward,
            Self::MoveBackward,
            Self::MoveLeft,
            Self::MoveRight,
            Self::OpenChat,
            Self::ToggleScriptEditor,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputBindings {
    pub move_forward: CharacterBinding,
    pub move_backward: CharacterBinding,
    pub move_left: CharacterBinding,
    pub move_right: CharacterBinding,
    pub open_chat: CharacterBinding,
    pub toggle_script_editor: CharacterBinding,
}

impl Default for InputBindings {
    fn default() -> Self {
        Self {
            move_forward: CharacterBinding::new('w'),
            move_backward: CharacterBinding::new('s'),
            move_left: CharacterBinding::new('a'),
            move_right: CharacterBinding::new('d'),
            open_chat: CharacterBinding::new('t'),
            toggle_script_editor: CharacterBinding::new('p'),
        }
    }
}

impl InputBindings {
    #[must_use]
    pub const fn binding(self, action: BindingAction) -> CharacterBinding {
        match action {
            BindingAction::MoveForward => self.move_forward,
            BindingAction::MoveBackward => self.move_backward,
            BindingAction::MoveLeft => self.move_left,
            BindingAction::MoveRight => self.move_right,
            BindingAction::OpenChat => self.open_chat,
            BindingAction::ToggleScriptEditor => self.toggle_script_editor,
        }
    }

    pub fn set_binding(&mut self, action: BindingAction, binding: CharacterBinding) {
        match action {
            BindingAction::MoveForward => self.move_forward = binding,
            BindingAction::MoveBackward => self.move_backward = binding,
            BindingAction::MoveLeft => self.move_left = binding,
            BindingAction::MoveRight => self.move_right = binding,
            BindingAction::OpenChat => self.open_chat = binding,
            BindingAction::ToggleScriptEditor => self.toggle_script_editor = binding,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppSettings {
    pub language: Language,
    pub graphics_quality: GraphicsQuality,
    pub audio: AudioLevels,
    pub controls: InputBindings,
    pub gameplay: GameplaySettings,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            language: Language::English,
            graphics_quality: GraphicsQuality::default(),
            audio: AudioLevels::default(),
            controls: InputBindings::default(),
            gameplay: GameplaySettings::default(),
        }
    }
}

impl AppSettings {
    pub fn load_or_default(path: &Path) -> anyhow::Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let source = std::fs::read_to_string(path)
            .with_context(|| format!("read settings file {}", path.display()))?;
        let settings: Self = toml::from_str(&source)
            .with_context(|| format!("parse settings file {}", path.display()))?;
        settings.validate();
        Ok(settings)
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        self.validate();
        let Some(parent) = path.parent() else {
            panic!("settings path {} has no parent directory", path.display());
        };
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create settings directory {}", parent.display()))?;
        let source = toml::to_string_pretty(self).context("serialize app settings")?;
        std::fs::write(path, source)
            .with_context(|| format!("write settings file {}", path.display()))
    }

    pub fn validate(&self) {
        self.audio.validate();
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SettingsScreenState {
    pub awaiting_binding: Option<BindingAction>,
}

#[must_use]
pub fn default_settings_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| panic!("config directory is unavailable"))
        .join("cosmos")
        .join("settings.toml")
}

fn validate_gain(name: &str, value: f32) {
    assert!(
        (0.0..=1.0).contains(&value),
        "settings audio {name} gain {value} is outside 0.0..=1.0"
    );
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;
    use winit::keyboard::Key;

    use super::{
        AppSettings, BindingAction, CharacterBinding, GameplaySettings, GraphicsQuality,
        InputBindings, default_settings_path,
    };
    use crate::i18n::Language;

    #[test]
    fn character_binding_matches_case_insensitive_key_input() {
        let binding = CharacterBinding::new('t');
        assert!(binding.matches(&Key::Character("t".into())));
        assert!(binding.matches(&Key::Character("T".into())));
        assert!(!binding.matches(&Key::Character("p".into())));
    }

    #[test]
    fn input_bindings_can_update_target_action() {
        let mut bindings = InputBindings::default();
        bindings.set_binding(BindingAction::OpenChat, CharacterBinding::new('y'));
        assert_eq!(bindings.binding(BindingAction::OpenChat).key(), 'y');
        assert_eq!(bindings.binding(BindingAction::MoveForward).key(), 'w');
    }

    #[test]
    fn settings_round_trip_through_toml() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("settings.toml");
        let mut settings = AppSettings {
            language: Language::Japanese,
            graphics_quality: GraphicsQuality::High,
            gameplay: GameplaySettings {
                hints_enabled: false,
                coordinates_visible: true,
            },
            ..AppSettings::default()
        };
        settings.controls.set_binding(
            BindingAction::ToggleScriptEditor,
            CharacterBinding::new('o'),
        );
        settings.audio.master = 0.75;
        settings.audio.voice = 0.65;
        settings.save(&path).expect("save settings");

        let loaded = AppSettings::load_or_default(&path).expect("load settings");
        assert_eq!(loaded, settings);
    }

    #[test]
    fn default_settings_path_ends_with_expected_file_name() {
        let path = default_settings_path();
        assert_eq!(
            path.file_name().and_then(std::ffi::OsStr::to_str),
            Some("settings.toml")
        );
    }
}
