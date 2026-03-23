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
    assert_eq!(vm.items[0].label, "新しいゲーム");
    assert_eq!(vm.selected_mode_label, "サバイバル");
    assert!(vm.continue_hint.is_some());
}

#[test]
fn loading_view_model_exposes_spinner_label_and_progress() {
    let mut state = LoadingState::with_total(LoadingPhase::GenerateWorld, 4);
    state.set_completed_steps(1);
    let localizer = Localizer::load(Language::English);
    let vm = LoadingViewModel::from_state(&state, &localizer);
    assert_eq!(vm.title, "Launching Cosmos");
    assert_eq!(vm.label, "Generating world");
    assert_eq!(vm.spinner, '|');
    assert_eq!(vm.progress_text, "1/4");
    assert!((vm.progress_fraction - 0.25).abs() < f32::EPSILON);
}
