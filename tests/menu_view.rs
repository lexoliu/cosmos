//! Integration tests for start-menu and loading-screen view models.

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
    assert_eq!(vm.items[2].label, "ホスト開始");
    assert_eq!(vm.items[3].label, "サーバー参加");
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
fn loading_view_model_maps_remote_loading_phases() {
    let localizer = Localizer::load(Language::English);

    let host = LoadingViewModel::from_state(
        &LoadingState::with_total(LoadingPhase::OpenHost, 1),
        &localizer,
    );
    assert_eq!(host.label, "Opening host server");

    let connect = LoadingViewModel::from_state(
        &LoadingState::with_total(LoadingPhase::ConnectServer, 1),
        &localizer,
    );
    assert_eq!(connect.label, "Connecting to server");

    let sync = LoadingViewModel::from_state(
        &LoadingState::with_total(LoadingPhase::SyncWorld, 1),
        &localizer,
    );
    assert_eq!(sync.label, "Synchronizing world");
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
    assert_eq!(vm.save_slots, Vec::new());
    assert_eq!(vm.no_saves_label, "No saves found.");
    assert_eq!(vm.import_save_label, "Import");
}

#[test]
fn start_menu_view_model_surfaces_network_form_fields() {
    let mut state = StartMenuState::default();
    state.select(StartMenuAction::HostGame);
    state.player_name_buffer_mut().push_str("pilot");
    *state.host_port_buffer_mut() = "45678".into();
    state.set_network_error("bind failed".into());

    let localizer = Localizer::load(Language::English);
    let vm = StartMenuViewModel::from_state(&state, &localizer);

    assert_eq!(vm.player_name_label, "Player Name");
    assert_eq!(vm.host_port_label, "Host Port");
    assert_eq!(vm.start_host_label, "Start Host");
    assert_eq!(vm.player_name_value, "pilot");
    assert_eq!(vm.host_port_value, "45678");
    assert_eq!(vm.network_error.as_deref(), Some("bind failed"));
}

#[test]
fn start_menu_join_server_captures_invitation_code_and_local_time() {
    let mut state = StartMenuState::default();
    state.select(StartMenuAction::JoinServer);
    state
        .invitation_code_buffer_mut()
        .push_str("  INV-7K3M-P2NX  ");
    state.replace_saves(vec![SaveSlotSummary {
        save_dir: PathBuf::from("/tmp/save-1"),
        directory_name: "save-1".into(),
        meta: SaveMeta {
            name: "Save 1".into(),
            created: 1,
            last_played: 1_700_000_000,
            play_time_seconds: 60,
            world_seed: 1,
            game_mode: cosmos::game_mode::GameMode::Survival,
        },
    }]);

    let localizer = Localizer::load(Language::English);
    let vm = StartMenuViewModel::from_state(&state, &localizer);
    assert_eq!(vm.invitation_code_label, "Invitation Code");
    assert_eq!(
        state.normalized_invitation_code().as_deref(),
        Some("INV-7K3M-P2NX")
    );
    assert!(!vm.save_slots[0].last_played.contains("UTC"));
}
