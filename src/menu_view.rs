use crate::game_mode::GameMode;
use crate::i18n::Localizer;
use crate::loading::LoadingState;
use crate::menu::{StartMenuAction, StartMenuState};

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
    pub items: Vec<StartMenuItemViewModel>,
    pub selected: StartMenuAction,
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
            label: state.label(&loading.generate_world).to_owned(),
            spinner: state.spinner(),
            progress_text: format!("{}/{}", state.completed_steps(), state.total_steps()),
            progress_fraction: state.progress_fraction(),
        }
    }
}
