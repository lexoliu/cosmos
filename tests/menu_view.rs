use cosmos::i18n::{Language, Localizer};
use cosmos::loading::{LoadingPhase, LoadingState};
use cosmos::menu::{StartMenuAction, StartMenuState};
use cosmos::menu_view::{LoadingViewModel, StartMenuViewModel};
use cosmos::save::{SaveMeta, SaveSlotSummary};
use std::path::PathBuf;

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

#[test]
fn start_menu_view_model_surfaces_save_browser_details() {
    let mut state = StartMenuState::default();
    state.replace_saves(vec![SaveSlotSummary {
        save_dir: PathBuf::from("/tmp/save-1"),
        directory_name: "save-1".into(),
        meta: SaveMeta {
            name: "Save 1".into(),
            created: 1,
            last_played: 1_700_000_000,
            play_time_seconds: 125,
            world_seed: 42,
            game_mode: cosmos::game_mode::GameMode::Creative,
        },
    }]);
    state.select(StartMenuAction::Continue);
    state.open_save_browser();
    let localizer = Localizer::load(Language::English);
    let vm = StartMenuViewModel::from_state(&state, &localizer);

    assert!(vm.save_browser_open);
    assert_eq!(vm.saves_title, "Saves");
    assert_eq!(vm.save_slots.len(), 1);
    assert_eq!(vm.save_slots[0].name, "Save 1");
    assert_eq!(vm.save_slots[0].game_mode_label, "Creative");
    assert_eq!(vm.play_time_label, "Play Time");
    assert_eq!(vm.load_save_label, "Load");
}

#[test]
fn start_menu_view_model_keeps_empty_save_browser_open_for_import() {
    let mut state = StartMenuState::default();
    state.select(StartMenuAction::Continue);
    state.open_save_browser();
    let localizer = Localizer::load(Language::English);
    let vm = StartMenuViewModel::from_state(&state, &localizer);

    assert!(vm.save_browser_open);
    assert!(vm.save_slots.is_empty());
    assert_eq!(vm.no_saves_label, "No saves found.");
    assert_eq!(vm.import_save_label, "Import");
}
