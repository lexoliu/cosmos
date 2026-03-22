use cosmos::i18n::{Language, Localizer};
use cosmos::loading::{LoadingPhase, LoadingState};
use cosmos::menu::StartMenuState;
use cosmos::menu_view::{LoadingViewModel, StartMenuViewModel};

#[test]
fn start_menu_view_model_uses_localized_labels() {
    let state = StartMenuState::default();
    let localizer = Localizer::load(Language::Japanese);
    let vm = StartMenuViewModel::from_state(&state, &localizer);
    assert_eq!(vm.title, "Cosmos");
    assert_eq!(vm.items[0].1, "シングルプレイ");
}

#[test]
fn loading_view_model_exposes_spinner_and_label() {
    let state = LoadingState::new(LoadingPhase::GenerateWorld);
    let localizer = Localizer::load(Language::English);
    let vm = LoadingViewModel::from_state(&state, &localizer);
    assert_eq!(vm.label, "Loading...");
    assert_eq!(vm.spinner, '|');
}
