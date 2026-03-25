use cosmos::camera::CameraState;
use cosmos::game_mode::GameMode;
use cosmos::i18n::{Language, Localizer};
use cosmos::ingame::{InGameSession, SurvivalMeter, SurvivalStats};
use cosmos::interaction::{
    AchievementMenuViewModel, Blueprint, BlueprintVoxel, BuildBrush, ChatCommand, ChatState,
    DebugOverlayViewModel, MirrorPlane, SurvivalHudViewModel, WarningOverlayKind,
    WarningOverlayViewModel,
};
use cosmos::settings::GameplaySettings;
use cosmos_compiled_assets as compiled_assets;
use cosmos_core::achievement::{AchievementId, AchievementRegistry, PlayerAchievements};
use cosmos_core::coord::{LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_planet::GameWorld;

#[test]
fn interaction_brush_and_symmetry_work() {
    let positions =
        BuildBrush::line(4).affected_positions(WorldPos { x: 0, y: 0, z: 0 }, Direction::PosZ);
    assert_eq!(positions.last(), Some(&WorldPos { x: 0, y: 0, z: 3 }));
    assert_eq!(
        MirrorPlane::Z(5).mirror(WorldPos { x: 1, y: 2, z: 7 }),
        WorldPos { x: 1, y: 2, z: 3 }
    );
}

#[test]
fn blueprint_and_chat_state_hold_foundation_data() {
    let blueprint = Blueprint::new(
        [1, 1, 1],
        vec![BlueprintVoxel {
            local: LocalPos::new(0, 0, 0),
            material: 2,
        }],
    );
    assert_eq!(blueprint.voxels[0].material, 2);

    let chat = ChatState::new();
    assert_eq!(
        chat.parse_input("/whisper master hello"),
        Some(ChatCommand::Whisper {
            player: "master".into(),
            content: "hello".into(),
        })
    );
    assert_eq!(
        chat.parse_input("/mute noisy"),
        Some(ChatCommand::Mute {
            player: "noisy".into(),
        })
    );
}

#[test]
fn achievement_menu_view_reports_progress() {
    let registry = AchievementRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/assets/achievements.toml"
    )))
    .expect("parse achievements.toml");
    let mut progress = PlayerAchievements::new();
    progress.unlock(AchievementId::new("lumberjack"));
    let _ = progress.apply_event("visit_planet", 4, &registry);
    let model = AchievementMenuViewModel::from_progress(&registry, &progress);
    assert!(
        model
            .entries
            .iter()
            .any(|entry| entry.id == AchievementId::new("lumberjack") && entry.unlocked)
    );
    assert!(model.entries.iter().any(|entry| entry.id
        == AchievementId::new("interstellar_traveler")
        && entry.progress == 4));
    assert!(
        model
            .entries
            .iter()
            .any(|entry| entry.id == AchievementId::new("home_sweet_home") && entry.revealed)
    );
}

#[test]
fn hud_view_model_respects_gameplay_settings() {
    let mut session = session_for_hud();
    let localizer = Localizer::load(Language::English);
    let camera = CameraState::from_spawn(session.player_position());
    let visible = SurvivalHudViewModel::from_session(
        &mut session,
        Some(camera),
        Vec::new(),
        &localizer,
        GameplaySettings {
            hints_enabled: true,
            coordinates_visible: true,
            ..GameplaySettings::default()
        },
    );
    assert!(visible.next_hint.is_some());
    assert!(visible.coordinates.is_some());
    assert_eq!(visible.compass.cardinal, "N");
    assert_eq!(visible.compass.markers.len(), 1);
    assert!(visible.warning_overlay.entries.is_empty());

    let hidden = SurvivalHudViewModel::from_session(
        &mut session,
        Some(camera),
        Vec::new(),
        &localizer,
        GameplaySettings {
            hints_enabled: false,
            coordinates_visible: false,
            ..GameplaySettings::default()
        },
    );
    assert!(hidden.next_hint.is_none());
    assert!(hidden.coordinates.is_none());
}

#[test]
fn debug_overlay_reports_world_snapshot() {
    let mut session = session_for_hud();
    let localizer = Localizer::load(Language::English);

    let debug = DebugOverlayViewModel::from_session(&mut session, 120, &localizer.strings().hud);

    assert_eq!(debug.title, "Debug");
    assert!(
        debug
            .lines
            .iter()
            .any(|line| line.contains("Planet: start"))
    );
    assert!(debug.lines.iter().any(|line| line.contains("FPS: 120")));
}

#[test]
fn warning_overlay_reports_critical_states() {
    let localizer = Localizer::load(Language::English);
    let warnings = WarningOverlayViewModel::from_state(
        SurvivalStats {
            health: SurvivalMeter::new(10),
            hunger: SurvivalMeter::new(100),
            oxygen: SurvivalMeter::new(12),
            body_temperature: SurvivalMeter::new(100),
            radiation: SurvivalMeter::new(75),
        },
        240.0,
        &localizer.strings().hud,
    );

    assert!(warnings.entries.iter().any(|entry| {
        entry.kind == WarningOverlayKind::LowHealth
            && entry.label == "Low Health"
            && entry.strength_percent > 0
    }));
    assert!(warnings.entries.iter().any(|entry| {
        entry.kind == WarningOverlayKind::LowOxygen
            && entry.label == "Low Oxygen"
            && entry.strength_percent > 0
    }));
    assert!(warnings.entries.iter().any(|entry| {
        entry.kind == WarningOverlayKind::Radiation
            && entry.label == "Radiation Alert"
            && entry.strength_percent > 0
    }));
    assert!(warnings.entries.iter().any(|entry| {
        entry.kind == WarningOverlayKind::Freezing
            && entry.label == "Freezing"
            && entry.strength_percent > 0
    }));
    assert!(
        !warnings
            .entries
            .iter()
            .any(|entry| entry.kind == WarningOverlayKind::Overheating)
    );
}

#[test]
fn warning_overlay_detects_overheating() {
    let localizer = Localizer::load(Language::English);
    let warnings = WarningOverlayViewModel::from_state(
        SurvivalStats::default(),
        360.0,
        &localizer.strings().hud,
    );

    assert!(warnings.entries.iter().any(|entry| {
        entry.kind == WarningOverlayKind::Overheating
            && entry.label == "Overheating"
            && entry.strength_percent > 0
    }));
}

fn session_for_hud() -> InGameSession {
    let planets = compiled_assets::planets();
    let biomes = compiled_assets::biomes();
    let vegetation = compiled_assets::vegetation();
    let pois = compiled_assets::pois();
    let items = compiled_assets::items();
    let materials = compiled_assets::materials();
    let machines = compiled_assets::machines();
    let recipes = compiled_assets::recipes();
    let achievements = compiled_assets::achievements();
    let creatures = compiled_assets::creatures();
    let behaviors = compiled_assets::behaviors();
    let active_planet = planets
        .get_by_name("start")
        .expect("missing start planet")
        .clone();
    let mut world = GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
    world.prewarm_spawn_area(&active_planet, 1);
    InGameSession::new(
        world,
        active_planet,
        GameMode::Survival,
        items,
        materials,
        machines,
        recipes,
        achievements,
    )
}
