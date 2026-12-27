use std::path::{Path, PathBuf};

use anyhow::Context;
use cosmos_planet::SpawnArea;
use cosmos_render::{
    DEFAULT_CAMERA_FOV_DEGREES, MAX_CAMERA_FOV_DEGREES, MIN_CAMERA_FOV_DEGREES, QualityTier,
    RenderScale,
};
use serde::{Deserialize, Serialize};
use winit::event::MouseButton;
use winit::keyboard::{Key, NamedKey};

use crate::i18n::{Language, Localizer};

/// Graphics quality preset determining ray-tracing and denoising sample counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum GraphicsQuality {
    /// Standard sampling budget.
    Standard,
    /// High sampling budget.
    #[default]
    High,
}

impl GraphicsQuality {
    /// All graphics quality tiers.
    #[must_use]
    pub const fn all() -> [Self; 2] {
        [Self::Standard, Self::High]
    }

    /// The sampling counts this setting stands for.
    #[must_use]
    pub const fn tier(self) -> QualityTier {
        match self {
            Self::Standard => QualityTier::STANDARD,
            Self::High => QualityTier::HIGH,
        }
    }
}

/// Audio bus gain settings in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AudioLevels {
    /// Master output gain.
    pub master: f32,
    /// Background music gain.
    pub music: f32,
    /// World and UI sound effects gain.
    pub effects: f32,
    /// Proximity voice chat gain.
    pub voice: f32,
    /// Environmental ambience gain.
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
    /// Asserts that every bus gain is within `0.0..=1.0`.
    pub fn validate(self) {
        validate_gain("master", self.master);
        validate_gain("music", self.music);
        validate_gain("effects", self.effects);
        validate_gain("voice", self.voice);
        validate_gain("ambient", self.ambient);
    }
}

/// Gameplay presentation preferences.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GameplaySettings {
    /// Whether contextual survival hints are displayed.
    pub hints_enabled: bool,
    /// Whether coordinates are displayed on the HUD.
    pub coordinates_visible: bool,
    /// Active crosshair reticle style.
    pub crosshair_style: CrosshairStyle,
    /// Horizontal/vertical camera field of view in degrees.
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
    /// Asserts that gameplay settings stay within valid bounds.
    ///
    /// # Panics
    ///
    /// Panics if `camera_fov_degrees` is outside `MIN_CAMERA_FOV_DEGREES..=MAX_CAMERA_FOV_DEGREES`.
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

/// Crosshair reticle style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CrosshairStyle {
    /// Classic four-line plus crosshair.
    Plus,
    /// Minimal center dot.
    Dot,
    /// Hollow center ring.
    Ring,
}

impl CrosshairStyle {
    /// All crosshair styles.
    #[must_use]
    pub const fn all() -> [Self; 3] {
        [Self::Plus, Self::Dot, Self::Ring]
    }
}

/// Mouse look sensitivity and Y-axis inversion settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LookSettings {
    /// Look sensitivity multiplier in `0.1..=4.0`.
    pub mouse_sensitivity: f32,
    /// Invert vertical camera pitch.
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
    /// Asserts that look settings stay within valid bounds.
    ///
    /// # Panics
    ///
    /// Panics if `mouse_sensitivity` is outside `0.1..=4.0`.
    pub fn validate(self) {
        assert!(
            (0.1..=4.0).contains(&self.mouse_sensitivity),
            "mouse sensitivity {} is outside 0.1..=4.0",
            self.mouse_sensitivity
        );
    }
}

/// Colorblind palette compensation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ColorblindMode {
    /// Standard unmodified palette.
    #[default]
    None,
    /// Red-weak (protanopia) compensation.
    Protanopia,
    /// Green-weak (deuteranopia) compensation.
    Deuteranopia,
    /// Blue-weak (tritanopia) compensation.
    Tritanopia,
}

impl ColorblindMode {
    /// All colorblind compensation modes.
    pub const ALL: [Self; 4] = [
        Self::None,
        Self::Protanopia,
        Self::Deuteranopia,
        Self::Tritanopia,
    ];

    /// Localization key for this mode.
    #[must_use]
    pub const fn label_key(self) -> &'static str {
        match self {
            Self::None => "settings.colorblind_none",
            Self::Protanopia => "settings.colorblind_protanopia",
            Self::Deuteranopia => "settings.colorblind_deuteranopia",
            Self::Tritanopia => "settings.colorblind_tritanopia",
        }
    }
}

const fn default_subtitle_size() -> f32 {
    1.0
}

/// Accessibility preferences (UI scale, subtitle size, colorblind mode).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AccessibilitySettings {
    /// Global UI zoom scale in `0.75..=1.75`.
    pub ui_scale: f32,
    /// Subtitle/toast text multiplier in `0.75..=2.0`.
    #[serde(default = "default_subtitle_size")]
    pub subtitle_size: f32,
    /// Colorblind assistance mode.
    #[serde(default)]
    pub colorblind_mode: ColorblindMode,
}

impl Default for AccessibilitySettings {
    fn default() -> Self {
        Self {
            ui_scale: 1.0,
            subtitle_size: 1.0,
            colorblind_mode: ColorblindMode::None,
        }
    }
}

impl AccessibilitySettings {
    /// Asserts that accessibility parameters are within supported ranges.
    ///
    /// # Panics
    ///
    /// Panics if `ui_scale` is outside `0.75..=1.75` or `subtitle_size` is outside `0.75..=2.0`.
    pub fn validate(self) {
        assert!(
            (0.75..=1.75).contains(&self.ui_scale),
            "ui scale {} is outside 0.75..=1.75",
            self.ui_scale
        );
        assert!(
            (0.75..=2.0).contains(&self.subtitle_size),
            "subtitle size {} is outside 0.75..=2.0",
            self.subtitle_size
        );
    }
}

/// ASCII character keyboard binding (case-insensitive).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharacterBinding {
    key: char,
}

impl CharacterBinding {
    /// Creates a normalized lowercase ASCII alphanumeric key binding.
    ///
    /// # Panics
    ///
    /// Panics if `key` is not an ASCII alphanumeric character.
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

    /// Attempts to extract an ASCII alphanumeric binding from a `winit` logical key.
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

    /// Returns the lowercase bound character.
    #[must_use]
    pub const fn key(self) -> char {
        self.key
    }

    /// Returns an uppercase display label for this key.
    #[must_use]
    pub fn label(self) -> String {
        self.key.to_ascii_uppercase().to_string()
    }

    /// Returns `true` if `key` matches this binding.
    #[must_use]
    pub fn matches(self, key: &Key) -> bool {
        Self::from_key(key) == Some(self)
    }
}

/// Supported non-character named keyboard keys for rebinding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NamedBindingKey {
    /// Space bar.
    Space,
    /// Left or right Shift.
    Shift,
    /// Left or right Control.
    Control,
    /// Left or right Alt.
    Alt,
    /// Tab key.
    Tab,
    /// Enter / Return.
    Enter,
    /// Escape key.
    Escape,
    /// Backspace key.
    Backspace,
    /// Up arrow key.
    ArrowUp,
    /// Down arrow key.
    ArrowDown,
    /// Left arrow key.
    ArrowLeft,
    /// Right arrow key.
    ArrowRight,
    /// Function key F1.
    F1,
    /// Function key F2.
    F2,
    /// Function key F3.
    F3,
    /// Function key F4.
    F4,
    /// Function key F5.
    F5,
    /// Function key F6.
    F6,
    /// Function key F7.
    F7,
    /// Function key F8.
    F8,
    /// Function key F9.
    F9,
    /// Function key F10.
    F10,
    /// Function key F11.
    F11,
    /// Function key F12.
    F12,
}

impl NamedBindingKey {
    /// Converts a `winit` [`NamedKey`] into a rebindable [`NamedBindingKey`].
    #[must_use]
    pub const fn from_named_key(key: NamedKey) -> Option<Self> {
        match key {
            NamedKey::Space => Some(Self::Space),
            NamedKey::Shift => Some(Self::Shift),
            NamedKey::Control => Some(Self::Control),
            NamedKey::Alt => Some(Self::Alt),
            NamedKey::Tab => Some(Self::Tab),
            NamedKey::Enter => Some(Self::Enter),
            NamedKey::Escape => Some(Self::Escape),
            NamedKey::Backspace => Some(Self::Backspace),
            NamedKey::ArrowUp => Some(Self::ArrowUp),
            NamedKey::ArrowDown => Some(Self::ArrowDown),
            NamedKey::ArrowLeft => Some(Self::ArrowLeft),
            NamedKey::ArrowRight => Some(Self::ArrowRight),
            NamedKey::F1 => Some(Self::F1),
            NamedKey::F2 => Some(Self::F2),
            NamedKey::F3 => Some(Self::F3),
            NamedKey::F4 => Some(Self::F4),
            NamedKey::F5 => Some(Self::F5),
            NamedKey::F6 => Some(Self::F6),
            NamedKey::F7 => Some(Self::F7),
            NamedKey::F8 => Some(Self::F8),
            NamedKey::F9 => Some(Self::F9),
            NamedKey::F10 => Some(Self::F10),
            NamedKey::F11 => Some(Self::F11),
            NamedKey::F12 => Some(Self::F12),
            _ => None,
        }
    }

    /// Returns a human-readable key label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Space => "Space",
            Self::Shift => "Shift",
            Self::Control => "Ctrl",
            Self::Alt => "Alt",
            Self::Tab => "Tab",
            Self::Enter => "Enter",
            Self::Escape => "Esc",
            Self::Backspace => "Backspace",
            Self::ArrowUp => "Up",
            Self::ArrowDown => "Down",
            Self::ArrowLeft => "Left",
            Self::ArrowRight => "Right",
            Self::F1 => "F1",
            Self::F2 => "F2",
            Self::F3 => "F3",
            Self::F4 => "F4",
            Self::F5 => "F5",
            Self::F6 => "F6",
            Self::F7 => "F7",
            Self::F8 => "F8",
            Self::F9 => "F9",
            Self::F10 => "F10",
            Self::F11 => "F11",
            Self::F12 => "F12",
        }
    }
}

/// Supported mouse button bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MouseButtonBinding {
    /// Primary (left) mouse button.
    Left,
    /// Secondary (right) mouse button.
    Right,
    /// Middle mouse button.
    Middle,
    /// Mouse side back button.
    Back,
    /// Mouse side forward button.
    Forward,
}

impl MouseButtonBinding {
    /// Converts a `winit` [`MouseButton`] into a [`MouseButtonBinding`].
    #[must_use]
    pub const fn from_mouse_button(button: MouseButton) -> Option<Self> {
        match button {
            MouseButton::Left => Some(Self::Left),
            MouseButton::Right => Some(Self::Right),
            MouseButton::Middle => Some(Self::Middle),
            MouseButton::Back => Some(Self::Back),
            MouseButton::Forward => Some(Self::Forward),
            MouseButton::Other(_) => None,
        }
    }

    /// Returns a localized display label for this mouse button.
    #[must_use]
    pub fn localized_label(self, localizer: &Localizer) -> String {
        match self {
            Self::Left => localizer.get("settings.mouse_button_left").to_owned(),
            Self::Right => localizer.get("settings.mouse_button_right").to_owned(),
            Self::Middle => localizer.get("settings.mouse_button_middle").to_owned(),
            Self::Back => "Mouse 4".to_owned(),
            Self::Forward => "Mouse 5".to_owned(),
        }
    }
}

/// Full keyboard or mouse binding supporting ASCII keys, named keys, and mouse buttons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum InputBinding {
    /// ASCII alphanumeric key.
    Character(CharacterBinding),
    /// Named keyboard key (Space, Shift, F1-F12, Arrows, etc.).
    Named {
        /// Bound named key.
        named: NamedBindingKey,
    },
    /// Mouse button binding.
    Mouse {
        /// Bound mouse button.
        mouse: MouseButtonBinding,
    },
}

impl From<CharacterBinding> for InputBinding {
    fn from(binding: CharacterBinding) -> Self {
        Self::Character(binding)
    }
}

impl From<NamedBindingKey> for InputBinding {
    fn from(named: NamedBindingKey) -> Self {
        Self::Named { named }
    }
}

impl From<MouseButtonBinding> for InputBinding {
    fn from(mouse: MouseButtonBinding) -> Self {
        Self::Mouse { mouse }
    }
}

impl InputBinding {
    /// Constructs an ASCII character binding.
    #[must_use]
    pub fn character(key: char) -> Self {
        Self::Character(CharacterBinding::new(key))
    }

    /// Constructs a named keyboard key binding.
    #[must_use]
    pub const fn named(named: NamedBindingKey) -> Self {
        Self::Named { named }
    }

    /// Constructs a mouse button binding.
    #[must_use]
    pub const fn mouse(mouse: MouseButtonBinding) -> Self {
        Self::Mouse { mouse }
    }

    /// Parses a `winit` logical key into an [`InputBinding`].
    #[must_use]
    pub fn from_key(key: &Key) -> Option<Self> {
        if let Some(ch) = CharacterBinding::from_key(key) {
            return Some(Self::Character(ch));
        }
        if let Key::Named(named) = key {
            return NamedBindingKey::from_named_key(*named).map(Self::named);
        }
        None
    }

    /// Parses a `winit` mouse button into an [`InputBinding`].
    #[must_use]
    pub const fn from_mouse_button(button: MouseButton) -> Option<Self> {
        match MouseButtonBinding::from_mouse_button(button) {
            Some(mouse) => Some(Self::Mouse { mouse }),
            None => None,
        }
    }

    /// Returns `true` when `key` matches this binding.
    #[must_use]
    pub fn matches_key(self, key: &Key) -> bool {
        match self {
            Self::Character(ch) => ch.matches(key),
            Self::Named { named } => matches!(
                key,
                Key::Named(k) if NamedBindingKey::from_named_key(*k) == Some(named)
            ),
            Self::Mouse { .. } => false,
        }
    }

    /// Returns `true` when `button` matches this binding.
    #[must_use]
    pub fn matches_mouse(self, button: MouseButton) -> bool {
        matches!(
            self,
            Self::Mouse { mouse } if MouseButtonBinding::from_mouse_button(button) == Some(mouse)
        )
    }

    /// Returns a compact display label for this binding.
    #[must_use]
    pub fn label(self) -> String {
        match self {
            Self::Character(ch) => ch.label(),
            Self::Named { named } => named.label().to_owned(),
            Self::Mouse { mouse } => match mouse {
                MouseButtonBinding::Left => "LMB".to_owned(),
                MouseButtonBinding::Right => "RMB".to_owned(),
                MouseButtonBinding::Middle => "MMB".to_owned(),
                MouseButtonBinding::Back => "Mouse 4".to_owned(),
                MouseButtonBinding::Forward => "Mouse 5".to_owned(),
            },
        }
    }

    /// Returns a localized display label for this binding.
    #[must_use]
    pub fn localized_label(self, localizer: &Localizer) -> String {
        match self {
            Self::Mouse { mouse } => mouse.localized_label(localizer),
            _ => self.label(),
        }
    }

    /// Returns the character if this binding is a [`CharacterBinding`].
    #[must_use]
    pub const fn key_char(self) -> Option<char> {
        match self {
            Self::Character(ch) => Some(ch.key()),
            _ => None,
        }
    }
}

/// All rebindable keyboard/mouse actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BindingAction {
    /// Move forward.
    MoveForward,
    /// Move backward.
    MoveBackward,
    /// Strafe left.
    MoveLeft,
    /// Strafe right.
    MoveRight,
    /// Jump / jetpack boost.
    Jump,
    /// Crouch / descend.
    Crouch,
    /// Sprint.
    Sprint,
    /// Open chat prompt.
    OpenChat,
    /// Toggle processor script editor.
    ToggleScriptEditor,
    /// Toggle build tools / blueprint panel.
    ToggleBuildTools,
    /// Toggle inventory panel.
    ToggleInventory,
    /// Toggle F3 debug overlay.
    ToggleDebugOverlay,
    /// Toggle lightweight F6 FPS counter overlay.
    ToggleFpsOverlay,
    /// Toggle minimal HUD.
    ToggleMinimalHud,
    /// Toggle achievement tree panel.
    ToggleAchievements,
    /// Toggle player roster panel.
    TogglePlayers,
    /// Primary action (break / attack).
    PrimaryAction,
    /// Secondary action (place / interact).
    SecondaryAction,
    /// Pause menu.
    PauseMenu,
}

impl BindingAction {
    /// All rebindable keyboard/mouse actions in settings display order.
    #[must_use]
    pub const fn all() -> [Self; 19] {
        [
            Self::MoveForward,
            Self::MoveBackward,
            Self::MoveLeft,
            Self::MoveRight,
            Self::Jump,
            Self::Crouch,
            Self::Sprint,
            Self::PrimaryAction,
            Self::SecondaryAction,
            Self::OpenChat,
            Self::ToggleScriptEditor,
            Self::ToggleBuildTools,
            Self::ToggleInventory,
            Self::ToggleDebugOverlay,
            Self::ToggleFpsOverlay,
            Self::ToggleMinimalHud,
            Self::ToggleAchievements,
            Self::TogglePlayers,
            Self::PauseMenu,
        ]
    }

    /// Returns the localization key for this action.
    #[must_use]
    pub const fn label_key(self) -> &'static str {
        match self {
            Self::MoveForward => "settings.move_forward",
            Self::MoveBackward => "settings.move_backward",
            Self::MoveLeft => "settings.move_left",
            Self::MoveRight => "settings.move_right",
            Self::Jump => "settings.jump",
            Self::Crouch => "settings.crouch",
            Self::Sprint => "settings.sprint",
            Self::OpenChat => "settings.open_chat",
            Self::ToggleScriptEditor => "settings.toggle_script_editor",
            Self::ToggleBuildTools => "settings.toggle_build_tools",
            Self::ToggleInventory => "settings.toggle_inventory",
            Self::ToggleDebugOverlay => "settings.toggle_debug_overlay",
            Self::ToggleFpsOverlay => "settings.toggle_fps_overlay",
            Self::ToggleMinimalHud => "settings.toggle_minimal_hud",
            Self::ToggleAchievements => "settings.toggle_achievements",
            Self::TogglePlayers => "settings.toggle_players",
            Self::PrimaryAction => "settings.primary_action",
            Self::SecondaryAction => "settings.secondary_action",
            Self::PauseMenu => "settings.pause_menu",
        }
    }
}

/// Rebindable gamepad actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GamepadBindingAction {
    /// Jump.
    Jump,
    /// Crouch.
    Crouch,
    /// Sprint.
    Sprint,
    /// Open chat.
    OpenChat,
    /// Toggle script editor.
    ToggleScriptEditor,
    /// Toggle build tools.
    ToggleBuildTools,
    /// Toggle inventory.
    ToggleInventory,
    /// Toggle achievements.
    ToggleAchievements,
    /// Toggle player list.
    TogglePlayers,
    /// Interact / place.
    InteractTarget,
    /// Break targeted voxel.
    BreakTarget,
    /// Previous quickbar slot.
    QuickbarPrevious,
    /// Next quickbar slot.
    QuickbarNext,
    /// Pause menu.
    PauseMenu,
}

impl GamepadBindingAction {
    /// All rebindable gamepad actions in settings display order.
    #[must_use]
    pub const fn all() -> [Self; 14] {
        [
            Self::Jump,
            Self::Crouch,
            Self::Sprint,
            Self::InteractTarget,
            Self::BreakTarget,
            Self::QuickbarPrevious,
            Self::QuickbarNext,
            Self::OpenChat,
            Self::ToggleScriptEditor,
            Self::ToggleBuildTools,
            Self::ToggleInventory,
            Self::ToggleAchievements,
            Self::TogglePlayers,
            Self::PauseMenu,
        ]
    }

    /// Returns the localization key for this gamepad action.
    #[must_use]
    pub const fn label_key(self) -> &'static str {
        match self {
            Self::Jump => "settings.jump",
            Self::Crouch => "settings.crouch",
            Self::Sprint => "settings.sprint",
            Self::OpenChat => "settings.open_chat",
            Self::ToggleScriptEditor => "settings.toggle_script_editor",
            Self::ToggleBuildTools => "settings.toggle_build_tools",
            Self::ToggleInventory => "settings.toggle_inventory",
            Self::ToggleAchievements => "settings.toggle_achievements",
            Self::TogglePlayers => "settings.toggle_players",
            Self::InteractTarget => "settings.interact_target",
            Self::BreakTarget => "settings.break_target",
            Self::QuickbarPrevious => "settings.quickbar_previous",
            Self::QuickbarNext => "settings.quickbar_next",
            Self::PauseMenu => "settings.pause_menu",
        }
    }
}

/// Supported gamepad digital buttons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GamepadButtonBinding {
    /// Bottom face button (A / Cross).
    South,
    /// Right face button (B / Circle).
    East,
    /// Top face button (Y / Triangle).
    North,
    /// Left face button (X / Square).
    West,
    /// Left shoulder bumper (L1 / LB).
    LeftTrigger,
    /// Right shoulder bumper (R1 / RB).
    RightTrigger,
    /// Left trigger digital threshold (L2 / LT).
    LeftTrigger2,
    /// Right trigger digital threshold (R2 / RT).
    RightTrigger2,
    /// Left stick click (L3).
    LeftThumb,
    /// Right stick click (R3).
    RightThumb,
    /// Back / View / Select button.
    Select,
    /// Start / Menu button.
    Start,
    /// D-pad Up.
    DPadUp,
    /// D-pad Down.
    DPadDown,
    /// D-pad Left.
    DPadLeft,
    /// D-pad Right.
    DPadRight,
}

impl GamepadButtonBinding {
    /// Display label for the gamepad button.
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
            Self::LeftThumb => "L3",
            Self::RightThumb => "R3",
            Self::Select => "Select",
            Self::Start => "Start",
            Self::DPadUp => "D-Pad Up",
            Self::DPadDown => "D-Pad Down",
            Self::DPadLeft => "D-Pad Left",
            Self::DPadRight => "D-Pad Right",
        }
    }
}

const fn default_gp_jump() -> GamepadButtonBinding {
    GamepadButtonBinding::South
}
const fn default_gp_crouch() -> GamepadButtonBinding {
    GamepadButtonBinding::East
}
const fn default_gp_sprint() -> GamepadButtonBinding {
    GamepadButtonBinding::LeftThumb
}
const fn default_gp_build_tools() -> GamepadButtonBinding {
    GamepadButtonBinding::DPadUp
}
const fn default_gp_inventory() -> GamepadButtonBinding {
    GamepadButtonBinding::DPadDown
}
const fn default_gp_achievements() -> GamepadButtonBinding {
    GamepadButtonBinding::DPadLeft
}
const fn default_gp_players() -> GamepadButtonBinding {
    GamepadButtonBinding::DPadRight
}
const fn default_gp_pause() -> GamepadButtonBinding {
    GamepadButtonBinding::Start
}

/// Persisted gamepad control bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GamepadBindings {
    /// Jump.
    #[serde(default = "default_gp_jump")]
    pub jump: GamepadButtonBinding,
    /// Crouch.
    #[serde(default = "default_gp_crouch")]
    pub crouch: GamepadButtonBinding,
    /// Sprint.
    #[serde(default = "default_gp_sprint")]
    pub sprint: GamepadButtonBinding,
    /// Open chat.
    pub open_chat: GamepadButtonBinding,
    /// Toggle script editor.
    pub toggle_script_editor: GamepadButtonBinding,
    /// Toggle build tools.
    #[serde(default = "default_gp_build_tools")]
    pub toggle_build_tools: GamepadButtonBinding,
    /// Toggle inventory.
    #[serde(default = "default_gp_inventory")]
    pub toggle_inventory: GamepadButtonBinding,
    /// Toggle achievements.
    #[serde(default = "default_gp_achievements")]
    pub toggle_achievements: GamepadButtonBinding,
    /// Toggle player list.
    #[serde(default = "default_gp_players")]
    pub toggle_players: GamepadButtonBinding,
    /// Interact / place.
    pub interact_target: GamepadButtonBinding,
    /// Break target.
    pub break_target: GamepadButtonBinding,
    /// Previous quickbar slot.
    pub quickbar_previous: GamepadButtonBinding,
    /// Next quickbar slot.
    pub quickbar_next: GamepadButtonBinding,
    /// Pause menu.
    #[serde(default = "default_gp_pause")]
    pub pause_menu: GamepadButtonBinding,
}

impl Default for GamepadBindings {
    fn default() -> Self {
        Self {
            jump: default_gp_jump(),
            crouch: default_gp_crouch(),
            sprint: default_gp_sprint(),
            open_chat: GamepadButtonBinding::Select,
            toggle_script_editor: GamepadButtonBinding::North,
            toggle_build_tools: default_gp_build_tools(),
            toggle_inventory: default_gp_inventory(),
            toggle_achievements: default_gp_achievements(),
            toggle_players: default_gp_players(),
            interact_target: GamepadButtonBinding::LeftTrigger2,
            break_target: GamepadButtonBinding::RightTrigger2,
            quickbar_previous: GamepadButtonBinding::LeftTrigger,
            quickbar_next: GamepadButtonBinding::RightTrigger,
            pause_menu: default_gp_pause(),
        }
    }
}

impl GamepadBindings {
    /// Returns the button bound to `action`.
    #[must_use]
    pub const fn binding(self, action: GamepadBindingAction) -> GamepadButtonBinding {
        match action {
            GamepadBindingAction::Jump => self.jump,
            GamepadBindingAction::Crouch => self.crouch,
            GamepadBindingAction::Sprint => self.sprint,
            GamepadBindingAction::OpenChat => self.open_chat,
            GamepadBindingAction::ToggleScriptEditor => self.toggle_script_editor,
            GamepadBindingAction::ToggleBuildTools => self.toggle_build_tools,
            GamepadBindingAction::ToggleInventory => self.toggle_inventory,
            GamepadBindingAction::ToggleAchievements => self.toggle_achievements,
            GamepadBindingAction::TogglePlayers => self.toggle_players,
            GamepadBindingAction::InteractTarget => self.interact_target,
            GamepadBindingAction::BreakTarget => self.break_target,
            GamepadBindingAction::QuickbarPrevious => self.quickbar_previous,
            GamepadBindingAction::QuickbarNext => self.quickbar_next,
            GamepadBindingAction::PauseMenu => self.pause_menu,
        }
    }

    /// Rebinds `action` to `binding`.
    pub const fn set_binding(
        &mut self,
        action: GamepadBindingAction,
        binding: GamepadButtonBinding,
    ) {
        match action {
            GamepadBindingAction::Jump => self.jump = binding,
            GamepadBindingAction::Crouch => self.crouch = binding,
            GamepadBindingAction::Sprint => self.sprint = binding,
            GamepadBindingAction::OpenChat => self.open_chat = binding,
            GamepadBindingAction::ToggleScriptEditor => self.toggle_script_editor = binding,
            GamepadBindingAction::ToggleBuildTools => self.toggle_build_tools = binding,
            GamepadBindingAction::ToggleInventory => self.toggle_inventory = binding,
            GamepadBindingAction::ToggleAchievements => self.toggle_achievements = binding,
            GamepadBindingAction::TogglePlayers => self.toggle_players = binding,
            GamepadBindingAction::InteractTarget => self.interact_target = binding,
            GamepadBindingAction::BreakTarget => self.break_target = binding,
            GamepadBindingAction::QuickbarPrevious => self.quickbar_previous = binding,
            GamepadBindingAction::QuickbarNext => self.quickbar_next = binding,
            GamepadBindingAction::PauseMenu => self.pause_menu = binding,
        }
    }
}

/// Active binding capture slot in the Controls settings UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingBinding {
    /// Waiting for a keyboard key or mouse button.
    Keyboard(BindingAction),
    /// Waiting for a gamepad button press.
    Gamepad(GamepadBindingAction),
}

const fn default_jump() -> InputBinding {
    InputBinding::named(NamedBindingKey::Space)
}
const fn default_crouch() -> InputBinding {
    InputBinding::named(NamedBindingKey::Control)
}
const fn default_sprint() -> InputBinding {
    InputBinding::named(NamedBindingKey::Shift)
}
const fn default_build_tools() -> InputBinding {
    InputBinding::named(NamedBindingKey::F2)
}
fn default_inventory() -> InputBinding {
    InputBinding::character('e')
}
const fn default_debug_overlay() -> InputBinding {
    InputBinding::named(NamedBindingKey::F3)
}
const fn default_fps_overlay() -> InputBinding {
    InputBinding::named(NamedBindingKey::F6)
}
const fn default_minimal_hud() -> InputBinding {
    InputBinding::named(NamedBindingKey::F1)
}
const fn default_achievements() -> InputBinding {
    InputBinding::named(NamedBindingKey::F4)
}
const fn default_players() -> InputBinding {
    InputBinding::named(NamedBindingKey::F5)
}
const fn default_primary_action() -> InputBinding {
    InputBinding::mouse(MouseButtonBinding::Left)
}
const fn default_secondary_action() -> InputBinding {
    InputBinding::mouse(MouseButtonBinding::Right)
}
const fn default_pause_menu() -> InputBinding {
    InputBinding::named(NamedBindingKey::Escape)
}

/// Persisted keyboard and mouse bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputBindings {
    /// Move forward.
    pub move_forward: InputBinding,
    /// Move backward.
    pub move_backward: InputBinding,
    /// Move left.
    pub move_left: InputBinding,
    /// Move right.
    pub move_right: InputBinding,
    /// Jump.
    #[serde(default = "default_jump")]
    pub jump: InputBinding,
    /// Crouch.
    #[serde(default = "default_crouch")]
    pub crouch: InputBinding,
    /// Sprint.
    #[serde(default = "default_sprint")]
    pub sprint: InputBinding,
    /// Open chat.
    pub open_chat: InputBinding,
    /// Toggle script editor.
    pub toggle_script_editor: InputBinding,
    /// Toggle build tools.
    #[serde(default = "default_build_tools")]
    pub toggle_build_tools: InputBinding,
    /// Toggle inventory.
    #[serde(default = "default_inventory")]
    pub toggle_inventory: InputBinding,
    /// Toggle debug overlay.
    #[serde(default = "default_debug_overlay")]
    pub toggle_debug_overlay: InputBinding,
    /// Toggle lightweight FPS counter overlay.
    #[serde(default = "default_fps_overlay")]
    pub toggle_fps_overlay: InputBinding,
    /// Toggle minimal HUD.
    #[serde(default = "default_minimal_hud")]
    pub toggle_minimal_hud: InputBinding,
    /// Toggle achievements panel.
    #[serde(default = "default_achievements")]
    pub toggle_achievements: InputBinding,
    /// Toggle player list.
    #[serde(default = "default_players")]
    pub toggle_players: InputBinding,
    /// Primary mouse/key action.
    #[serde(default = "default_primary_action")]
    pub primary_action: InputBinding,
    /// Secondary mouse/key action.
    #[serde(default = "default_secondary_action")]
    pub secondary_action: InputBinding,
    /// Pause menu toggle.
    #[serde(default = "default_pause_menu")]
    pub pause_menu: InputBinding,
}

impl Default for InputBindings {
    fn default() -> Self {
        Self {
            move_forward: InputBinding::character('w'),
            move_backward: InputBinding::character('s'),
            move_left: InputBinding::character('a'),
            move_right: InputBinding::character('d'),
            jump: default_jump(),
            crouch: default_crouch(),
            sprint: default_sprint(),
            open_chat: InputBinding::character('t'),
            toggle_script_editor: InputBinding::character('p'),
            toggle_build_tools: default_build_tools(),
            toggle_inventory: default_inventory(),
            toggle_debug_overlay: default_debug_overlay(),
            toggle_fps_overlay: default_fps_overlay(),
            toggle_minimal_hud: default_minimal_hud(),
            toggle_achievements: default_achievements(),
            toggle_players: default_players(),
            primary_action: default_primary_action(),
            secondary_action: default_secondary_action(),
            pause_menu: default_pause_menu(),
        }
    }
}

impl InputBindings {
    /// Returns the binding assigned to `action`.
    #[must_use]
    pub const fn binding(self, action: BindingAction) -> InputBinding {
        match action {
            BindingAction::MoveForward => self.move_forward,
            BindingAction::MoveBackward => self.move_backward,
            BindingAction::MoveLeft => self.move_left,
            BindingAction::MoveRight => self.move_right,
            BindingAction::Jump => self.jump,
            BindingAction::Crouch => self.crouch,
            BindingAction::Sprint => self.sprint,
            BindingAction::OpenChat => self.open_chat,
            BindingAction::ToggleScriptEditor => self.toggle_script_editor,
            BindingAction::ToggleBuildTools => self.toggle_build_tools,
            BindingAction::ToggleInventory => self.toggle_inventory,
            BindingAction::ToggleDebugOverlay => self.toggle_debug_overlay,
            BindingAction::ToggleFpsOverlay => self.toggle_fps_overlay,
            BindingAction::ToggleMinimalHud => self.toggle_minimal_hud,
            BindingAction::ToggleAchievements => self.toggle_achievements,
            BindingAction::TogglePlayers => self.toggle_players,
            BindingAction::PrimaryAction => self.primary_action,
            BindingAction::SecondaryAction => self.secondary_action,
            BindingAction::PauseMenu => self.pause_menu,
        }
    }

    /// Rebinds `action` to `binding`.
    pub fn set_binding(&mut self, action: BindingAction, binding: impl Into<InputBinding>) {
        let binding = binding.into();
        match action {
            BindingAction::MoveForward => self.move_forward = binding,
            BindingAction::MoveBackward => self.move_backward = binding,
            BindingAction::MoveLeft => self.move_left = binding,
            BindingAction::MoveRight => self.move_right = binding,
            BindingAction::Jump => self.jump = binding,
            BindingAction::Crouch => self.crouch = binding,
            BindingAction::Sprint => self.sprint = binding,
            BindingAction::OpenChat => self.open_chat = binding,
            BindingAction::ToggleScriptEditor => self.toggle_script_editor = binding,
            BindingAction::ToggleBuildTools => self.toggle_build_tools = binding,
            BindingAction::ToggleInventory => self.toggle_inventory = binding,
            BindingAction::ToggleDebugOverlay => self.toggle_debug_overlay = binding,
            BindingAction::ToggleFpsOverlay => self.toggle_fps_overlay = binding,
            BindingAction::ToggleMinimalHud => self.toggle_minimal_hud = binding,
            BindingAction::ToggleAchievements => self.toggle_achievements = binding,
            BindingAction::TogglePlayers => self.toggle_players = binding,
            BindingAction::PrimaryAction => self.primary_action = binding,
            BindingAction::SecondaryAction => self.secondary_action = binding,
            BindingAction::PauseMenu => self.pause_menu = binding,
        }
    }
}

/// How far the world is generated around the player, in chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum RenderDistance {
    /// Short spawn radius (`4` horizontal chunks).
    Near,
    /// Default spawn radius (`6` horizontal chunks).
    #[default]
    Medium,
    /// Extended spawn radius (`8` horizontal chunks).
    Far,
}

impl RenderDistance {
    /// All render distance presets.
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

    /// Returns the localization key for this preset.
    #[must_use]
    pub const fn label_key(self) -> &'static str {
        match self {
            Self::Near => "settings.render_distance_near",
            Self::Medium => "settings.render_distance_medium",
            Self::Far => "settings.render_distance_far",
        }
    }

    /// Fallback English label.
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

/// Persisted client configuration stored in `settings.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppSettings {
    /// Active UI language.
    pub language: Language,
    /// Rendering quality tier.
    pub graphics_quality: GraphicsQuality,
    /// Internal render resolution multiplier.
    pub render_scale: RenderScale,
    /// Active chunk generation / render radius.
    #[serde(default)]
    pub render_distance: RenderDistance,
    /// Let the renderer trade internal resolution for frame rate.
    #[serde(default = "default_true")]
    pub dynamic_resolution: bool,
    /// Enable linear scRGB HDR presentation when supported by the swapchain.
    #[serde(default = "default_true")]
    pub hdr_enabled: bool,
    /// Synchronize presentation with display refresh.
    pub vsync_enabled: bool,
    /// Optional frame rate ceiling in `30..=240`.
    pub fps_cap: Option<u16>,
    /// Audio bus gains.
    pub audio: AudioLevels,
    /// Keyboard and mouse bindings.
    pub controls: InputBindings,
    /// Gamepad button bindings.
    pub gamepad: GamepadBindings,
    /// Mouse look configuration.
    pub look: LookSettings,
    /// Gameplay preferences.
    pub gameplay: GameplaySettings,
    /// Accessibility options.
    pub accessibility: AccessibilitySettings,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            language: Language::English,
            graphics_quality: GraphicsQuality::default(),
            render_scale: RenderScale::full(),
            render_distance: RenderDistance::default(),
            dynamic_resolution: true,
            hdr_enabled: true,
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
    /// Loads `settings.toml` from `path`, normalizing legacy fields or returning defaults.
    ///
    /// # Errors
    ///
    /// Returns an error if reading, parsing, or re-saving the settings file fails.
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

    /// Validates and persists settings to `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if creating parent directories, serializing, or writing `path` fails.
    ///
    /// # Panics
    ///
    /// Panics if any setting is out of range or `path` has no parent directory.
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

    /// Asserts that all persisted settings remain within valid bounds.
    ///
    /// # Panics
    ///
    /// Panics if `fps_cap` or any nested settings group is outside supported bounds.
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
        if !table.contains_key("fps_cap") {
            self.fps_cap = defaults.fps_cap;
        }
        if !table.contains_key("render_scale") {
            self.render_scale = defaults.render_scale;
        }
        self
    }
}

/// Top-level tab categories in the Settings UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SettingsCategory {
    /// Language selection.
    #[default]
    Language,
    /// Identity short code, BIP-39 mnemonic, keyfile backup, and friend list.
    Identity,
    /// Graphics quality, render scale, HDR, `VSync`, and reference screenshot.
    Graphics,
    /// Audio bus sliders.
    Audio,
    /// Keyboard, mouse, and gamepad bindings.
    Controls,
    /// FOV, hints, crosshair, and coordinates.
    Gameplay,
    /// UI scale, subtitle size, and colorblind mode.
    Accessibility,
}

impl SettingsCategory {
    /// Ordered settings tabs.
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

/// Transient UI state while the Settings screen is open.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SettingsScreenState {
    /// Active key/mouse/gamepad rebind prompt, if any.
    pub awaiting_binding: Option<PendingBinding>,
    /// Friend code input box contents.
    pub friend_code_buffer: String,
    /// Feedback banner for friend-list operations.
    pub friend_status: Option<String>,
    /// One-time displayed 24-word BIP-39 mnemonic (never persisted on disk).
    pub mnemonic_display: Option<String>,
    /// Text buffer for entering a 24-word BIP-39 recovery phrase.
    pub mnemonic_input_buffer: String,
    /// Feedback banner for identity export/import operations.
    pub identity_status: Option<String>,
    /// Selected settings tab.
    pub category: SettingsCategory,
}

/// Returns the default path for `settings.toml`.
///
/// # Panics
///
/// Panics if the platform configuration directory is unavailable.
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
    use winit::event::MouseButton;
    use winit::keyboard::{Key, NamedKey};

    use super::{
        AccessibilitySettings, AppSettings, BindingAction, CharacterBinding, ColorblindMode,
        CrosshairStyle, GamepadBindingAction, GamepadBindings, GamepadButtonBinding,
        GameplaySettings, GraphicsQuality, InputBinding, InputBindings, LookSettings,
        MouseButtonBinding, NamedBindingKey, default_settings_path,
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
    fn input_binding_supports_named_keys_and_mouse_buttons() {
        let space = InputBinding::from_key(&Key::Named(NamedKey::Space)).unwrap();
        assert_eq!(space, InputBinding::named(NamedBindingKey::Space));
        assert!(space.matches_key(&Key::Named(NamedKey::Space)));
        assert!(!space.matches_key(&Key::Named(NamedKey::Enter)));

        let rmb = InputBinding::from_mouse_button(MouseButton::Right).unwrap();
        assert_eq!(rmb, InputBinding::mouse(MouseButtonBinding::Right));
        assert!(rmb.matches_mouse(MouseButton::Right));
        assert!(!rmb.matches_mouse(MouseButton::Left));
    }

    #[test]
    fn input_bindings_can_update_target_action() {
        let mut bindings = InputBindings::default();
        bindings.set_binding(BindingAction::OpenChat, CharacterBinding::new('y'));
        bindings.set_binding(BindingAction::Jump, NamedBindingKey::F1);
        bindings.set_binding(BindingAction::PrimaryAction, MouseButtonBinding::Middle);

        assert_eq!(
            bindings.binding(BindingAction::OpenChat).key_char(),
            Some('y')
        );
        assert_eq!(
            bindings.binding(BindingAction::Jump),
            InputBinding::named(NamedBindingKey::F1)
        );
        assert_eq!(
            bindings.binding(BindingAction::PrimaryAction),
            InputBinding::mouse(MouseButtonBinding::Middle)
        );
        assert_eq!(
            bindings.binding(BindingAction::MoveForward).key_char(),
            Some('w')
        );
        assert_eq!(
            bindings.binding(BindingAction::ToggleFpsOverlay),
            InputBinding::named(NamedBindingKey::F6)
        );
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
            bindings.binding(GamepadBindingAction::Jump),
            GamepadButtonBinding::South
        );
    }

    #[test]
    fn settings_round_trip_through_toml() {
        assert_eq!(
            AppSettings::default().graphics_quality,
            GraphicsQuality::High
        );
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("settings.toml");
        let mut settings = AppSettings {
            language: Language::Japanese,
            graphics_quality: GraphicsQuality::Standard,
            render_scale: RenderScale::new(0.75),
            hdr_enabled: false,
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
            accessibility: AccessibilitySettings {
                ui_scale: 1.25,
                subtitle_size: 1.5,
                colorblind_mode: ColorblindMode::Deuteranopia,
            },
            ..AppSettings::default()
        };
        settings.controls.set_binding(
            BindingAction::ToggleScriptEditor,
            CharacterBinding::new('o'),
        );
        settings
            .controls
            .set_binding(BindingAction::Sprint, MouseButtonBinding::Forward);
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
            accessibility: AccessibilitySettings {
                ui_scale: 2.0,
                ..AccessibilitySettings::default()
            },
            ..AppSettings::default()
        };
        let result = std::panic::catch_unwind(|| settings.validate());
        assert!(result.is_err());
    }

    #[test]
    fn default_settings_path_targets_cosmos_settings_toml() {
        let path = default_settings_path();
        assert!(path.ends_with("cosmos/settings.toml"));
    }
}
