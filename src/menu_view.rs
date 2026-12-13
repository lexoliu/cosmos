use crate::game_mode::GameMode;
use crate::i18n::{Localizer, format_local_timestamp};
use crate::loading::LoadingState;
use crate::menu::{StartMenuAction, StartMenuState};
use crate::save::format_play_time;

/// View model for a single button in the start menu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartMenuItemViewModel {
    /// Triggered action.
    pub action: StartMenuAction,
    /// Localized display label.
    pub label: String,
    /// Whether the button is enabled.
    pub enabled: bool,
}

/// Localized view model for the start menu and save browser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartMenuViewModel {
    /// Application title.
    pub title: String,
    /// Game mode label.
    pub game_mode_label: String,
    /// Selected game mode.
    pub selected_mode: GameMode,
    /// Localized selected game mode name.
    pub selected_mode_label: String,
    /// Hint shown when no singleplayer saves exist.
    pub continue_hint: Option<String>,
    /// Saves panel heading.
    pub saves_title: String,
    /// Empty save list message.
    pub no_saves_label: String,
    /// Save name column label.
    pub save_name_label: String,
    /// Last-played column label.
    pub last_played_label: String,
    /// Play-time column label.
    pub play_time_label: String,
    /// Load button label.
    pub load_save_label: String,
    /// Export button label.
    pub export_save_label: String,
    /// Import button label.
    pub import_save_label: String,
    /// Rename button label.
    pub rename_save_label: String,
    /// Delete button label.
    pub delete_save_label: String,
    /// Fallback text when thumbnail is absent.
    pub thumbnail_unavailable_label: String,
    /// Player name field label.
    pub player_name_label: String,
    /// Host port field label.
    pub host_port_label: String,
    /// Server address field label.
    pub server_address_label: String,
    /// Invitation code field label.
    pub invitation_code_label: String,
    /// Invitation code hint text.
    pub invitation_code_hint: String,
    /// Host launch button label.
    pub start_host_label: String,
    /// Connect button label.
    pub connect_server_label: String,
    /// Network error prefix label.
    pub network_error_label: String,
    /// Player name buffer value.
    pub player_name_value: String,
    /// Host port buffer value.
    pub host_port_value: String,
    /// Server address buffer value.
    pub server_address_value: String,
    /// Invitation code buffer value.
    pub invitation_code_value: String,
    /// Network error banner, if present.
    pub network_error: Option<String>,
    /// Whether save browser is open.
    pub save_browser_open: bool,
    /// Highlighted save index, if any.
    pub selected_save: Option<usize>,
    /// Rendered save slot list.
    pub save_slots: Vec<SaveSlotViewModel>,
    /// Top-level menu items.
    pub items: Vec<StartMenuItemViewModel>,
    /// Currently selected menu item.
    pub selected: StartMenuAction,
}

/// View model for one singleplayer save slot entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveSlotViewModel {
    /// Index in `save_slots`.
    pub index: usize,
    /// Save display name.
    pub name: String,
    /// Localized game mode name.
    pub game_mode_label: String,
    /// Local wall-clock last-played timestamp (without `"UTC"` suffix).
    pub last_played: String,
    /// Formatted play duration.
    pub play_time: String,
    /// Whether this save is currently selected.
    pub selected: bool,
}

impl StartMenuViewModel {
    /// Builds a localized [`StartMenuViewModel`] from `state` and `localizer`.
    #[must_use]
    pub fn from_state(state: &StartMenuState, localizer: &Localizer) -> Self {
        let items = StartMenuState::ITEMS
            .iter()
            .copied()
            .map(|action| StartMenuItemViewModel {
                action,
                label: action.label(localizer).to_owned(),
                enabled: state.is_enabled(action),
            })
            .collect();
        Self {
            title: localizer.get("menu.title").to_owned(),
            game_mode_label: localizer.get("menu.game_mode").to_owned(),
            selected_mode: state.selected_mode(),
            selected_mode_label: state.selected_mode().label(localizer).to_owned(),
            continue_hint: (!state.continue_available())
                .then(|| localizer.get("menu.continue_unavailable").to_owned()),
            saves_title: localizer.get("menu.saves_title").to_owned(),
            no_saves_label: localizer.get("menu.no_saves").to_owned(),
            save_name_label: localizer.get("menu.save_name").to_owned(),
            last_played_label: localizer.get("menu.last_played").to_owned(),
            play_time_label: localizer.get("menu.play_time").to_owned(),
            load_save_label: localizer.get("menu.load_save").to_owned(),
            export_save_label: localizer.get("menu.export_save").to_owned(),
            import_save_label: localizer.get("menu.import_save").to_owned(),
            rename_save_label: localizer.get("menu.rename_save").to_owned(),
            delete_save_label: localizer.get("menu.delete_save").to_owned(),
            thumbnail_unavailable_label: localizer.get("menu.thumbnail_unavailable").to_owned(),
            player_name_label: localizer.get("menu.player_name").to_owned(),
            host_port_label: localizer.get("menu.host_port").to_owned(),
            server_address_label: localizer.get("menu.server_address").to_owned(),
            invitation_code_label: localizer.get("menu.invitation_code").to_owned(),
            invitation_code_hint: localizer.get("menu.invitation_code_hint").to_owned(),
            start_host_label: localizer.get("menu.start_host").to_owned(),
            connect_server_label: localizer.get("menu.connect_server").to_owned(),
            network_error_label: localizer.get("menu.network_error").to_owned(),
            player_name_value: state.player_name_buffer().to_owned(),
            host_port_value: state.host_port_buffer().to_owned(),
            server_address_value: state.server_addr_buffer().to_owned(),
            invitation_code_value: state.invitation_code_buffer().to_owned(),
            network_error: state.network_error().map(ToOwned::to_owned),
            save_browser_open: state.save_browser_open(),
            selected_save: state.selected_save_index(),
            save_slots: state
                .save_slots()
                .iter()
                .enumerate()
                .map(|(index, save)| SaveSlotViewModel {
                    index,
                    name: save.meta.name.clone(),
                    game_mode_label: save.meta.game_mode.label(localizer).to_owned(),
                    last_played: format_local_timestamp(save.meta.last_played),
                    play_time: format_play_time(save.meta.play_time_seconds),
                    selected: state.selected_save_index() == Some(index),
                })
                .collect(),
            items,
            selected: state.selected(),
        }
    }
}

/// Localized view model for the loading screen and remote loading overlay.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadingViewModel {
    /// Loading screen heading.
    pub title: String,
    /// Localized active phase label.
    pub label: String,
    /// Discrete spinner symbol.
    pub spinner: char,
    /// Orbital animation phase angle in radians.
    pub pulse_phase: f32,
    /// Completed/total step counter (`"1/4"`).
    pub progress_text: String,
    /// Progress fraction in `0.0..=1.0`.
    pub progress_fraction: f32,
}

impl LoadingViewModel {
    /// Builds a localized [`LoadingViewModel`] from `state` and `localizer`.
    #[must_use]
    pub fn from_state(state: &LoadingState, localizer: &Localizer) -> Self {
        Self {
            title: localizer.get("loading.title").to_owned(),
            label: state.localized_label(localizer).to_owned(),
            spinner: state.spinner(),
            pulse_phase: state.pulse_phase(),
            progress_text: format!("{}/{}", state.completed_steps(), state.total_steps()),
            progress_fraction: state.progress_fraction(),
        }
    }
}
