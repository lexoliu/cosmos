use crate::game_mode::GameMode;
use crate::i18n::Localizer;
use crate::loading::LoadingState;
use crate::menu::{StartMenuAction, StartMenuState};
use crate::save::{format_last_played, format_play_time};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartMenuItemViewModel {
    pub action: StartMenuAction,
    pub label: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartMenuViewModel {
    pub title: String,
    pub game_mode_label: String,
    pub selected_mode: GameMode,
    pub selected_mode_label: String,
    pub continue_hint: Option<String>,
    pub saves_title: String,
    pub no_saves_label: String,
    pub save_name_label: String,
    pub last_played_label: String,
    pub play_time_label: String,
    pub load_save_label: String,
    pub export_save_label: String,
    pub import_save_label: String,
    pub rename_save_label: String,
    pub delete_save_label: String,
    pub thumbnail_unavailable_label: String,
    pub player_name_label: String,
    pub host_port_label: String,
    pub server_address_label: String,
    pub start_host_label: String,
    pub connect_server_label: String,
    pub network_error_label: String,
    pub player_name_value: String,
    pub host_port_value: String,
    pub server_address_value: String,
    pub network_error: Option<String>,
    pub save_browser_open: bool,
    pub selected_save: Option<usize>,
    pub save_slots: Vec<SaveSlotViewModel>,
    pub items: Vec<StartMenuItemViewModel>,
    pub selected: StartMenuAction,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveSlotViewModel {
    pub index: usize,
    pub name: String,
    pub game_mode_label: String,
    pub last_played: String,
    pub play_time: String,
    pub selected: bool,
}

impl StartMenuViewModel {
    #[must_use]
    pub fn from_state(state: &StartMenuState, localizer: &Localizer) -> Self {
        let menu = &localizer.strings().menu;
        let game_modes = &localizer.strings().game_mode;
        let items = StartMenuState::ITEMS
            .iter()
            .copied()
            .map(|action| StartMenuItemViewModel {
                action,
                label: action.label(menu).to_owned(),
                enabled: state.is_enabled(action),
            })
            .collect();
        Self {
            title: menu.title.clone(),
            game_mode_label: menu.game_mode.clone(),
            selected_mode: state.selected_mode(),
            selected_mode_label: state.selected_mode().label(game_modes).to_owned(),
            continue_hint: (!state.continue_available()).then(|| menu.continue_unavailable.clone()),
            saves_title: menu.saves_title.clone(),
            no_saves_label: menu.no_saves.clone(),
            save_name_label: menu.save_name.clone(),
            last_played_label: menu.last_played.clone(),
            play_time_label: menu.play_time.clone(),
            load_save_label: menu.load_save.clone(),
            export_save_label: menu.export_save.clone(),
            import_save_label: menu.import_save.clone(),
            rename_save_label: menu.rename_save.clone(),
            delete_save_label: menu.delete_save.clone(),
            thumbnail_unavailable_label: menu.thumbnail_unavailable.clone(),
            player_name_label: menu.player_name.clone(),
            host_port_label: menu.host_port.clone(),
            server_address_label: menu.server_address.clone(),
            start_host_label: menu.start_host.clone(),
            connect_server_label: menu.connect_server.clone(),
            network_error_label: menu.network_error.clone(),
            player_name_value: state.player_name_buffer().to_owned(),
            host_port_value: state.host_port_buffer().to_owned(),
            server_address_value: state.server_addr_buffer().to_owned(),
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
                    game_mode_label: save.meta.game_mode.label(game_modes).to_owned(),
                    last_played: format_last_played(save.meta.last_played),
                    play_time: format_play_time(save.meta.play_time_seconds),
                    selected: state.selected_save_index() == Some(index),
                })
                .collect(),
            items,
            selected: state.selected(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoadingViewModel {
    pub title: String,
    pub label: String,
    pub spinner: char,
    pub progress_text: String,
    pub progress_fraction: f32,
}

impl LoadingViewModel {
    #[must_use]
    pub fn from_state(state: &LoadingState, localizer: &Localizer) -> Self {
        let loading = &localizer.strings().loading;
        Self {
            title: loading.title.clone(),
            label: state
                .label(
                    &loading.generate_world,
                    &loading.open_host,
                    &loading.connect_server,
                    &loading.sync_world,
                )
                .to_owned(),
            spinner: state.spinner(),
            progress_text: format!("{}/{}", state.completed_steps(), state.total_steps()),
            progress_fraction: state.progress_fraction(),
        }
    }
}
