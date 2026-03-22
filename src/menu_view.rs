use crate::i18n::Localizer;
use crate::loading::LoadingState;
use crate::menu::{StartMenuAction, StartMenuState};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartMenuViewModel {
    pub title: String,
    pub items: Vec<(StartMenuAction, String)>,
    pub selected: StartMenuAction,
}

impl StartMenuViewModel {
    #[must_use]
    pub fn from_state(state: &StartMenuState, localizer: &Localizer) -> Self {
        let menu = &localizer.strings().menu;
        let items = StartMenuState::ITEMS
            .iter()
            .copied()
            .map(|action| (action, action.label(menu).to_owned()))
            .collect();
        Self {
            title: menu.title.clone(),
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
