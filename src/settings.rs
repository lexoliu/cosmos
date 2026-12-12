use std::path::{Path, PathBuf};

use anyhow::Context;
use cosmos_planet::SpawnArea;
use cosmos_render::{
    DEFAULT_CAMERA_FOV_DEGREES, MAX_CAMERA_FOV_DEGREES, MIN_CAMERA_FOV_DEGREES, QualityTier,
    RenderScale,
};
use serde::{Deserialize, Serialize};
use winit::keyboard::Key;

use crate::i18n::Language;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum GraphicsQuality {
    #[default]
    Standard,
    High,
}

impl GraphicsQuality {
    #[must_use]
    pub const fn all() -> [Self; 2] {
        [Self::Standard, Self::High]
    }

    /// The sampling counts this setting stands for.
    ///
    /// The setting existed and drove nothing: it was a radio button that
    /// changed a saved value and no pixel. Spec 05 defines the two tiers as
    /// sampling budgets -- shadow rays and denoise iterations -- so this is
    /// where the setting becomes the render graph's behaviour.
    #[must_use]
    pub const fn tier(self) -> QualityTier {
        match self {
            Self::Standard => QualityTier::STANDARD,
            Self::High => QualityTier::HIGH,
        }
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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GameplaySettings {
    pub hints_enabled: bool,
    pub coordinates_visible: bool,
    pub crosshair_style: CrosshairStyle,
    pub camera_fov_degrees: f32,
}

impl Default for GameplaySettings {
    fn default() -> Self {
        Self {
            hints_enabled: true,
            coordinates_visible: false,
            crosshair_style: CrosshairStyle::Plus,
            camera_fov_degrees: DEFAULT_CAMERA_FOV_DEGREES,
        }
    }
}

impl GameplaySettings {
    pub fn validate(self) {
        assert!(
            (MIN_CAMERA_FOV_DEGREES..=MAX_CAMERA_FOV_DEGREES).contains(&self.camera_fov_degrees),
            "camera fov {} is outside {}..={}",
            self.camera_fov_degrees,
            MIN_CAMERA_FOV_DEGREES,
            MAX_CAMERA_FOV_DEGREES
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CrosshairStyle {
    Plus,
    Dot,
    Ring,
}

impl CrosshairStyle {
    #[must_use]
    pub const fn all() -> [Self; 3] {
        [Self::Plus, Self::Dot, Self::Ring]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LookSettings {
    pub mouse_sensitivity: f32,
    pub invert_y: bool,
}

impl Default for LookSettings {
    fn default() -> Self {
        Self {
            mouse_sensitivity: 1.0,
            invert_y: false,
        }
    }
}

impl LookSettings {
    pub fn validate(self) {
        assert!(
            (0.1..=4.0).contains(&self.mouse_sensitivity),
            "mouse sensitivity {} is outside 0.1..=4.0",
            self.mouse_sensitivity
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AccessibilitySettings {
    pub ui_scale: f32,
}

impl Default for AccessibilitySettings {
    fn default() -> Self {
        Self { ui_scale: 1.0 }
    }
}

impl AccessibilitySettings {
    pub fn validate(self) {
        assert!(
            (0.75..=1.75).contains(&self.ui_scale),
            "ui scale {} is outside 0.75..=1.75",
            self.ui_scale
        );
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
pub enum GamepadBindingAction {
    OpenChat,
    ToggleScriptEditor,
    InteractTarget,
    BreakTarget,
    QuickbarPrevious,
    QuickbarNext,
}

impl GamepadBindingAction {
    #[must_use]
    pub const fn all() -> [Self; 6] {
        [
            Self::OpenChat,
            Self::ToggleScriptEditor,
            Self::InteractTarget,
            Self::BreakTarget,
            Self::QuickbarPrevious,
            Self::QuickbarNext,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GamepadButtonBinding {
    South,
    East,
    North,
    West,
    LeftTrigger,
    RightTrigger,
    LeftTrigger2,
    RightTrigger2,
    Select,
    Start,
    DPadUp,
    DPadDown,
    DPadLeft,
    DPadRight,
}

impl GamepadButtonBinding {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::South => "South",
            Self::East => "East",
            Self::North => "North",
            Self::West => "West",
            Self::LeftTrigger => "L1",
            Self::RightTrigger => "R1",
            Self::LeftTrigger2 => "L2",
            Self::RightTrigger2 => "R2",
            Self::Select => "Select",
            Self::Start => "Start",
            Self::DPadUp => "D-Pad Up",
            Self::DPadDown => "D-Pad Down",
            Self::DPadLeft => "D-Pad Left",
            Self::DPadRight => "D-Pad Right",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GamepadBindings {
    pub open_chat: GamepadButtonBinding,
    pub toggle_script_editor: GamepadButtonBinding,
    pub interact_target: GamepadButtonBinding,
    pub break_target: GamepadButtonBinding,
    pub quickbar_previous: GamepadButtonBinding,
    pub quickbar_next: GamepadButtonBinding,
}

impl Default for GamepadBindings {
    fn default() -> Self {
        Self {
            open_chat: GamepadButtonBinding::Select,
            toggle_script_editor: GamepadButtonBinding::North,
            interact_target: GamepadButtonBinding::South,
            break_target: GamepadButtonBinding::West,
            quickbar_previous: GamepadButtonBinding::LeftTrigger,
            quickbar_next: GamepadButtonBinding::RightTrigger,
        }
    }
}

impl GamepadBindings {
    #[must_use]
    pub const fn binding(self, action: GamepadBindingAction) -> GamepadButtonBinding {
        match action {
            GamepadBindingAction::OpenChat => self.open_chat,
            GamepadBindingAction::ToggleScriptEditor => self.toggle_script_editor,
            GamepadBindingAction::InteractTarget => self.interact_target,
            GamepadBindingAction::BreakTarget => self.break_target,
            GamepadBindingAction::QuickbarPrevious => self.quickbar_previous,
            GamepadBindingAction::QuickbarNext => self.quickbar_next,
        }
    }

    pub fn set_binding(&mut self, action: GamepadBindingAction, binding: GamepadButtonBinding) {
        match action {
            GamepadBindingAction::OpenChat => self.open_chat = binding,
            GamepadBindingAction::ToggleScriptEditor => self.toggle_script_editor = binding,
            GamepadBindingAction::InteractTarget => self.interact_target = binding,
            GamepadBindingAction::BreakTarget => self.break_target = binding,
            GamepadBindingAction::QuickbarPrevious => self.quickbar_previous = binding,
            GamepadBindingAction::QuickbarNext => self.quickbar_next = binding,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingBinding {
    Keyboard(BindingAction),
    Gamepad(GamepadBindingAction),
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

/// How far the world is generated around the player, in chunks.
///
/// The client used to hardcode a radius of one chunk: a 3x3x3 box, 96 voxels
/// on a side, which put the edge of the world roughly 48 voxels from the
/// player's face in every direction. Terrain simply stopped there, which is the
/// single biggest reason the scene reads as empty rather than as a world.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum RenderDistance {
    Near,
    #[default]
    Medium,
    Far,
}

impl RenderDistance {
    #[must_use]
    pub const fn all() -> [Self; 3] {
        [Self::Near, Self::Medium, Self::Far]
    }

    /// Vertical reach stays short at every setting: the player is on a planet
    /// surface, so chunks far above and below are sky and bedrock.
    #[must_use]
    pub const fn spawn_area(self) -> SpawnArea {
        match self {
            Self::Near => SpawnArea::new(4, 2),
            Self::Medium => SpawnArea::new(6, 2),
            Self::Far => SpawnArea::new(8, 2),
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Near => "Near",
            Self::Medium => "Medium",
            Self::Far => "Far",
        }
    }
}

const fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppSettings {
    pub language: Language,
    pub graphics_quality: GraphicsQuality,
    pub render_scale: RenderScale,
    #[serde(default)]
    pub render_distance: RenderDistance,
    /// Let the renderer trade internal resolution for frame rate.
    #[serde(default = "default_true")]
    pub dynamic_resolution: bool,
    pub vsync_enabled: bool,
    pub fps_cap: Option<u16>,
    pub audio: AudioLevels,
    pub controls: InputBindings,
    pub gamepad: GamepadBindings,
    pub look: LookSettings,
    pub gameplay: GameplaySettings,
    pub accessibility: AccessibilitySettings,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            language: Language::English,
            graphics_quality: GraphicsQuality::default(),
            // Above native by default: supersampling is the only
            // anti-aliasing the renderer has, and dynamic resolution is the
            // safety net — if the frame budget slips the controller walks the
            // scale back within a few hundred milliseconds. Spare GPU headroom
            // becomes image quality rather than idle time.
            render_scale: RenderScale::new(1.5),
            render_distance: RenderDistance::default(),
            dynamic_resolution: true,
            vsync_enabled: true,
            fps_cap: Some(60),
            audio: AudioLevels::default(),
            controls: InputBindings::default(),
            gamepad: GamepadBindings::default(),
            look: LookSettings::default(),
            gameplay: GameplaySettings::default(),
            accessibility: AccessibilitySettings::default(),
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
        let document: toml::Value = toml::from_str(&source)
            .with_context(|| format!("parse settings file {}", path.display()))?;
        let loaded: Self = toml::from_str(&source)
            .with_context(|| format!("parse settings file {}", path.display()))?;
        let settings = loaded.clone().normalize_legacy_runtime_budget(&document);
        settings.validate();
        if settings != loaded {
            settings.save(path)?;
        }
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
        if let Some(fps_cap) = self.fps_cap {
            assert!(
                (30..=240).contains(&fps_cap),
                "fps cap {fps_cap} is outside 30..=240"
            );
        }
        self.audio.validate();
        self.look.validate();
        self.gameplay.validate();
        self.accessibility.validate();
    }

    fn normalize_legacy_runtime_budget(mut self, document: &toml::Value) -> Self {
        let Some(table) = document.as_table() else {
            panic!("settings file must deserialize to a top-level table");
        };
        let defaults = Self::default();
        let has_fps_cap = table.contains_key("fps_cap");
        if !has_fps_cap {
            self.fps_cap = defaults.fps_cap;
        }
        // A settings file that predates the key gets the current default. The
        // clause that used to sit here also pushed anyone at full resolution
        // down to two thirds, on the theory that a machine missing the frame
        // budget should render fewer pixels forever. Dynamic resolution now
        // answers that per frame, so the configured scale is a ceiling and
        // native is the right ceiling to start from.
        if !table.contains_key("render_scale") {
            self.render_scale = defaults.render_scale;
        }
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SettingsCategory {
    #[default]
    Language,
    Identity,
    Graphics,
    Audio,
    Controls,
    Gameplay,
    Accessibility,
}

impl SettingsCategory {
    pub const ALL: [Self; 7] = [
        Self::Language,
        Self::Identity,
        Self::Graphics,
        Self::Audio,
        Self::Controls,
        Self::Gameplay,
        Self::Accessibility,
    ];
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SettingsScreenState {
    pub awaiting_binding: Option<PendingBinding>,
    pub friend_code_buffer: String,
    pub friend_status: Option<String>,
    pub category: SettingsCategory,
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
        AccessibilitySettings, AppSettings, BindingAction, CharacterBinding, CrosshairStyle,
        GamepadBindingAction, GamepadBindings, GamepadButtonBinding, GameplaySettings,
        GraphicsQuality, InputBindings, LookSettings, default_settings_path,
    };
    use crate::i18n::Language;
    use cosmos_render::RenderScale;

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
    fn gamepad_bindings_can_update_target_action() {
        let mut bindings = GamepadBindings::default();
        bindings.set_binding(
            GamepadBindingAction::ToggleScriptEditor,
            GamepadButtonBinding::Start,
        );
        assert_eq!(
            bindings.binding(GamepadBindingAction::ToggleScriptEditor),
            GamepadButtonBinding::Start
        );
        assert_eq!(
            bindings.binding(GamepadBindingAction::InteractTarget),
            GamepadButtonBinding::South
        );
    }

    #[test]
    fn settings_round_trip_through_toml() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("settings.toml");
        let mut settings = AppSettings {
            language: Language::Japanese,
            graphics_quality: GraphicsQuality::High,
            render_scale: RenderScale::new(0.75),
            vsync_enabled: false,
            fps_cap: Some(120),
            look: LookSettings {
                mouse_sensitivity: 1.75,
                invert_y: true,
            },
            gameplay: GameplaySettings {
                hints_enabled: false,
                coordinates_visible: true,
                crosshair_style: CrosshairStyle::Ring,
                camera_fov_degrees: 72.0,
            },
            accessibility: AccessibilitySettings { ui_scale: 1.25 },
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
    fn look_settings_reject_out_of_range_sensitivity() {
        let settings = AppSettings {
            look: LookSettings {
                mouse_sensitivity: 5.0,
                invert_y: false,
            },
            ..AppSettings::default()
        };
        let result = std::panic::catch_unwind(|| settings.validate());
        assert!(result.is_err());
    }

    #[test]
    fn accessibility_settings_reject_out_of_range_scale() {
        let settings = AppSettings {
            accessibility: AccessibilitySettings { ui_scale: 2.0 },
            ..AppSettings::default()
        };
        let result = std::panic::catch_unwind(|| settings.validate());
        assert!(result.is_err());
    }

    #[test]
    fn gameplay_settings_reject_out_of_range_fov() {
        let settings = AppSettings {
            gameplay: GameplaySettings {
                camera_fov_degrees: 45.0,
                ..GameplaySettings::default()
            },
            ..AppSettings::default()
        };
        let result = std::panic::catch_unwind(|| settings.validate());
        assert!(result.is_err());
    }

    #[test]
    fn fps_cap_rejects_out_of_range_values() {
        let settings = AppSettings {
            fps_cap: Some(241),
            ..AppSettings::default()
        };
        let result = std::panic::catch_unwind(|| settings.validate());
        assert!(result.is_err());
    }

    /// The configured scale is the ceiling dynamic resolution works down from.
    /// It starts above native so spare headroom supersamples; the default used
    /// to be two thirds of native, which made every frame soft on hardware
    /// that never needed it and had nothing to give the quality back.
    #[test]
    fn default_settings_supersample_with_dynamic_resolution_as_the_safety_net() {
        let settings = AppSettings::default();
        assert!(settings.render_scale.get() > RenderScale::full().get());
        assert!(settings.render_scale.get() <= RenderScale::MAX);
        assert!(settings.dynamic_resolution);
        assert_eq!(settings.fps_cap, Some(60));
    }

    #[test]
    fn load_or_default_migrates_legacy_runtime_budget() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("settings.toml");
        let legacy_settings = AppSettings {
            render_scale: RenderScale::full(),
            ..AppSettings::default()
        };
        let legacy_source = toml::to_string(&legacy_settings)
            .expect("serialize legacy settings")
            .lines()
            .filter(|line| !line.starts_with("fps_cap = "))
            .map(str::to_owned)
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(&path, legacy_source).expect("write legacy settings");

        let loaded = AppSettings::load_or_default(&path).expect("load migrated settings");
        // The scale the file asked for is honoured; only the missing frame cap
        // is filled in.
        assert_eq!(loaded.render_scale, RenderScale::full());
        assert_eq!(loaded.fps_cap, Some(60));

        let persisted = std::fs::read_to_string(&path).expect("read migrated settings");
        assert!(persisted.contains("fps_cap = 60"));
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
