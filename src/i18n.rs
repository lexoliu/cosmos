use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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
    pub host_game: String,
    pub join_server: String,
    pub continue_unavailable: String,
    pub saves_title: String,
    pub no_saves: String,
    pub save_name: String,
    pub last_played: String,
    pub play_time: String,
    pub load_save: String,
    pub export_save: String,
    pub import_save: String,
    pub rename_save: String,
    pub delete_save: String,
    pub thumbnail_unavailable: String,
    pub game_mode: String,
    pub player_name: String,
    pub host_port: String,
    pub server_address: String,
    pub start_host: String,
    pub connect_server: String,
    pub network_error: String,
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
    pub open_host: String,
    pub connect_server: String,
    pub sync_world: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SettingsStrings {
    pub title: String,
    pub language: String,
    pub identity: String,
    pub identity_code: String,
    pub friends: String,
    pub friend_code: String,
    pub friend_count: String,
    pub add_friend: String,
    pub remove_friend: String,
    pub graphics: String,
    pub quality: String,
    pub render_scale: String,
    pub render_distance: String,
    pub dynamic_resolution: String,
    pub render_distance_chunks: String,
    pub render_distance_reach: String,
    pub vsync: String,
    pub fps_cap: String,
    pub uncapped: String,
    pub quality_standard: String,
    pub quality_high: String,
    pub audio: String,
    pub master_volume: String,
    pub music_volume: String,
    pub effects_volume: String,
    pub voice_volume: String,
    pub ambient_volume: String,
    pub controls: String,
    pub mouse_sensitivity: String,
    pub invert_y: String,
    pub move_forward: String,
    pub move_backward: String,
    pub move_left: String,
    pub move_right: String,
    pub open_chat: String,
    pub toggle_script_editor: String,
    pub gamepad: String,
    pub interact_target: String,
    pub break_target: String,
    pub quickbar_previous: String,
    pub quickbar_next: String,
    pub press_button: String,
    pub gameplay: String,
    pub hints_enabled: String,
    pub coordinates_visible: String,
    pub camera_fov: String,
    pub crosshair_style: String,
    pub crosshair_plus: String,
    pub crosshair_dot: String,
    pub crosshair_ring: String,
    pub accessibility: String,
    pub ui_scale: String,
    pub press_key: String,
    pub english: String,
    pub japanese: String,
    pub simplified_chinese: String,
    pub korean: String,
    pub back: String,
    pub friend_added: String,
    pub friend_removed: String,
    pub friend_already_added: String,
    pub friend_missing: String,
    pub friend_invalid: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HudStrings {
    pub compass: String,
    pub north: String,
    pub east: String,
    pub south: String,
    pub west: String,
    pub spawn: String,
    pub debug: String,
    pub planet: String,
    pub biome: String,
    pub light: String,
    pub temperature: String,
    pub fps: String,
    pub entities: String,
    pub health: String,
    pub hunger: String,
    pub oxygen: String,
    pub body_temperature: String,
    pub radiation: String,
    pub warning_low_health: String,
    pub warning_freezing: String,
    pub warning_overheating: String,
    pub warning_low_oxygen: String,
    pub warning_radiation: String,
    pub head: String,
    pub torso: String,
    pub left_arm: String,
    pub right_arm: String,
    pub left_leg: String,
    pub right_leg: String,
    pub quickbar: String,
    pub selected: String,
    pub build_tools: String,
    pub build_brush: String,
    pub build_size: String,
    pub build_secondary: String,
    pub build_symmetry: String,
    pub build_symmetry_off: String,
    pub build_brush_point: String,
    pub build_brush_line: String,
    pub build_brush_plane: String,
    pub build_brush_box: String,
    pub build_brush_sphere: String,
    pub build_brush_cylinder: String,
    pub blueprint_name: String,
    pub blueprint_selection: String,
    pub blueprint_active: String,
    pub blueprint_none: String,
    pub blueprint_start: String,
    pub blueprint_end: String,
    pub blueprint_clear: String,
    pub blueprint_capture: String,
    pub blueprint_save: String,
    pub blueprint_load: String,
    pub blueprint_stamp: String,
    pub blueprint_export: String,
    pub blueprint_import: String,
    pub machine_recipe: String,
    pub machine_no_recipe: String,
    pub machine_status: String,
    pub machine_status_idle: String,
    pub machine_status_working: String,
    pub machine_status_blocked: String,
    pub machine_status_unpowered: String,
    pub machine_progress: String,
    pub machine_power: String,
    pub machine_temperature: String,
    pub machine_input: String,
    pub machine_output: String,
    pub machine_empty: String,
    pub machine_insert_selected: String,
    pub machine_extract_output: String,
    pub target: String,
    pub mouse_left: String,
    pub mouse_right: String,
    pub action_break: String,
    pub action_harvest: String,
    pub action_place: String,
    pub action_open: String,
    pub action_program: String,
    pub action_install_chip: String,
    pub action_toggle_mode: String,
    pub probe_title: String,
    pub probe_signal: String,
    pub probe_channel: String,
    pub probe_machine: String,
    pub probe_logistics: String,
    pub probe_direction: String,
    pub probe_speed: String,
    pub probe_filter: String,
    pub probe_capacity: String,
    pub probe_stored: String,
    pub probe_powered: String,
    pub probe_fluid_only: String,
    pub probe_on: String,
    pub probe_off: String,
    pub probe_yes: String,
    pub probe_no: String,
    pub probe_belt: String,
    pub probe_sorter: String,
    pub probe_container: String,
    pub probe_pipe: String,
    pub probe_pump: String,
    pub probe_hopper: String,
    pub next_hint: String,
    pub players: String,
    pub player_badge_you: String,
    pub player_badge_friend: String,
    pub chat_hint: String,
    pub chat_action_whisper: String,
    pub chat_action_mute: String,
    pub chat_action_unmute: String,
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
pub struct ScriptEditorStrings {
    pub title: String,
    pub runtime: String,
    pub chip: String,
    pub power: String,
    pub running: String,
    pub fuel_per_tick: String,
    pub memory: String,
    pub on: String,
    pub off: String,
    pub target: String,
    pub python: String,
    pub wasm: String,
    pub python_help: String,
    pub wasm_help: String,
    pub save: String,
    pub run: String,
    pub stop: String,
    pub reset: String,
    pub close: String,
    pub terminal: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SystemStrings {
    pub blueprint_saved: String,
    pub blueprint_save_failed: String,
    pub blueprint_loaded: String,
    pub blueprint_load_failed: String,
    pub blueprint_exported: String,
    pub blueprint_export_failed: String,
    pub blueprint_imported: String,
    pub blueprint_import_failed: String,
    pub blueprint_stamped: String,
    pub blueprint_stamp_failed: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PauseMenuStrings {
    pub title: String,
    pub resume: String,
    pub achievements: String,
    pub players: String,
    pub build_tools: String,
    pub host_game: String,
    pub return_to_menu: String,
    pub exit_game: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Strings {
    pub menu: MenuStrings,
    pub game_mode: GameModeStrings,
    pub loading: LoadingStrings,
    pub settings: SettingsStrings,
    pub hud: HudStrings,
    pub hints: HintStrings,
    pub script_editor: ScriptEditorStrings,
    pub system: SystemStrings,
    pub pause_menu: PauseMenuStrings,
}

#[derive(Debug, Clone)]
pub struct Localizer {
    language: Language,
    strings: std::sync::Arc<Strings>,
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
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/assets/i18n/zh-CN.toml"
                ))
            }
            Language::Korean => {
                include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/i18n/ko.toml"))
            }
        };
        let strings: Strings = toml::from_str(source).expect("failed to parse localization file");
        Self {
            language,
            strings: std::sync::Arc::new(strings),
        }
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
