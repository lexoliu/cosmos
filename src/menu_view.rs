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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadingViewModel {
    pub label: String,
    pub spinner: char,
}

impl LoadingViewModel {
    #[must_use]
    pub fn from_state(state: &LoadingState, localizer: &Localizer) -> Self {
        let loading = localizer.strings().menu.loading.as_str();
        Self {
            label: state.label(loading).to_owned(),
            spinner: state.spinner(),
        }
    }
}
