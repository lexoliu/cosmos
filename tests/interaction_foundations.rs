//! Integration tests for gameplay interaction, HUD view models, and survival feedback.

use cosmos::actors::{BodyPartState, PlayerBodyParts};
use cosmos::camera::CameraState;
use cosmos::game_mode::GameMode;
use cosmos::i18n::{Language, Localizer};
use cosmos::identity::FriendList;
use cosmos::ingame::{
    InGameSession, InteractionProbeResult, InteractionTarget, SurvivalMeter, SurvivalStats,
};
use cosmos::interaction::{
    AchievementMenuViewModel, Blueprint, BlueprintVoxel, BodySilhouetteViewModel, BuildBrush,
    ChatCommand, ChatState, DebugOverlayViewModel, MachinePanelViewModel, MirrorPlane,
    SurvivalHudViewModel, WarningOverlayKind, WarningOverlayViewModel,
};
use cosmos::settings::GameplaySettings;
use cosmos_compiled_assets as compiled_assets;
use cosmos_core::achievement::{AchievementId, AchievementRegistry, PlayerAchievements};
use cosmos_core::coord::{LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::identity::IdentityCode;
use cosmos_net::{PlayerId, PlayerPresence, ServerPacket};
use cosmos_planet::{GameWorld, SpawnArea};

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
        IdentityCode::from_bytes([9; 8]),
        &FriendList::default(),
    );
    assert!(visible.next_hint.is_some());
    assert!(visible.coordinates.is_some());
    assert_eq!(visible.compass.cardinal, "N");
    assert_eq!(visible.compass.markers.len(), 1);
    assert!(!visible.target.visible);
    assert!(visible.target.left_click_hint.is_none());
    assert!(visible.target.right_click_hint.is_none());
    assert_eq!(visible.body_silhouette.head.label, "Head");
    assert_eq!(visible.body_silhouette.torso.health_value, 100);
    assert_eq!(visible.build_tools.brush_value, "Point");
    assert_eq!(visible.build_tools.primary_value, 1);
    assert_eq!(visible.build_tools.secondary_value, None);
    assert_eq!(visible.build_tools.symmetry_value, "Off");
    assert!(
        visible
            .quickbar
            .iter()
            .any(|slot| slot.item_id == "stone_pickaxe"
                && slot.label == "Stone Pickaxe"
                && slot.durability_percent == Some(100))
    );
    assert_eq!(visible.warning_overlay.entries, Vec::new());

    session.set_build_brush(BuildBrush::cylinder(2, 3));
    session.set_build_symmetry(Some(MirrorPlane::X(session.player_position().x)));
    let configured = SurvivalHudViewModel::from_session(
        &mut session,
        Some(camera),
        Vec::new(),
        &localizer,
        GameplaySettings {
            hints_enabled: true,
            coordinates_visible: true,
            ..GameplaySettings::default()
        },
        IdentityCode::from_bytes([9; 8]),
        &FriendList::default(),
    );
    assert_eq!(configured.build_tools.brush_value, "Cylinder");
    assert_eq!(configured.build_tools.primary_value, 2);
    assert_eq!(configured.build_tools.secondary_value, Some(3));
    assert_eq!(
        configured.build_tools.symmetry_value,
        format!("X={}", session.player_position().x)
    );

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
        IdentityCode::from_bytes([9; 8]),
        &FriendList::default(),
    );
    assert!(hidden.next_hint.is_none());
    assert!(hidden.coordinates.is_none());
}

#[test]
fn debug_overlay_reports_world_snapshot() {
    let mut session = session_for_hud();
    let localizer = Localizer::load(Language::English);

    let debug = DebugOverlayViewModel::from_session(&mut session, 120, &localizer);

    assert_eq!(debug.title, "Debug");
    assert!(
        debug
            .lines
            .iter()
            .any(|line| line.contains("Planet: Terra"))
    );
    assert!(
        debug
            .lines
            .iter()
            .any(|line| line.contains("Pressure:") && line.contains("kPa"))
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
        &localizer,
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
    let warnings = WarningOverlayViewModel::from_state(SurvivalStats::default(), 360.0, &localizer);

    assert!(warnings.entries.iter().any(|entry| {
        entry.kind == WarningOverlayKind::Overheating
            && entry.label == "Overheating"
            && entry.strength_percent > 0
    }));
}

#[test]
fn warning_overlay_tracks_physiological_hypothermia_progression() {
    let localizer = Localizer::load(Language::English);

    // Stepping onto a normal snow forest (260 K) while core temperature is still nominal (310.15 K)
    // must not immediately flash a Freezing banner or frost vignette.
    let warm_in_snow = WarningOverlayViewModel::from_si_state(
        SurvivalStats::default(),
        310.15,
        0.0,
        260.0,
        &localizer,
    );
    assert!(
        !warm_in_snow
            .entries
            .iter()
            .any(|entry| entry.kind == WarningOverlayKind::Freezing),
        "healthy 310.15 K core in 260 K snow forest should not instantly trigger Freezing"
    );

    // As core temperature begins chilling below 309.4 K but stays above 308.0 K, subtle corner
    // frost appears without surfacing the top warning banner yet.
    let early_chill = WarningOverlayViewModel::from_si_state(
        SurvivalStats::default(),
        308.6,
        0.0,
        260.0,
        &localizer,
    );
    let early_entry = early_chill
        .entries
        .iter()
        .find(|entry| entry.kind == WarningOverlayKind::Freezing)
        .expect("early chilling must start subtle frost effect");
    assert!(early_entry.strength_percent > 0 && early_entry.strength_percent < 28);
    assert!(!early_entry.show_banner);

    // Dropping below the 308.0 K safe core band activates the hypothermia banner with SI reading.
    let active_hypothermia = WarningOverlayViewModel::from_si_state(
        SurvivalStats::default(),
        306.5,
        0.0,
        260.0,
        &localizer,
    );
    let active_entry = active_hypothermia
        .entries
        .iter()
        .find(|entry| entry.kind == WarningOverlayKind::Freezing)
        .expect("hypothermia below 308.0 K must activate Freezing");
    assert!(active_entry.strength_percent >= 28);
    assert!(active_entry.show_banner);
    assert_eq!(active_entry.detail.as_deref(), Some("306.5 K"));

    // Severe hypothermia (<= 301.0 K) saturates frost severity at 100%.
    let severe = WarningOverlayViewModel::from_si_state(
        SurvivalStats::default(),
        301.0,
        0.0,
        260.0,
        &localizer,
    );
    let severe_entry = severe
        .entries
        .iter()
        .find(|entry| entry.kind == WarningOverlayKind::Freezing)
        .expect("severe hypothermia must report Freezing");
    assert_eq!(severe_entry.strength_percent, 100);
    assert!(severe_entry.show_banner);
}

#[test]
fn body_silhouette_reports_part_health() {
    let localizer = Localizer::load(Language::English);
    let silhouette = BodySilhouetteViewModel::from_parts(
        PlayerBodyParts {
            head: BodyPartState {
                health: 82,
                material: 1,
            },
            torso: BodyPartState {
                health: 91,
                material: 2,
            },
            left_arm: BodyPartState {
                health: 54,
                material: 3,
            },
            right_arm: BodyPartState {
                health: 45,
                material: 4,
            },
            left_leg: BodyPartState {
                health: 33,
                material: 5,
            },
            right_leg: BodyPartState {
                health: 0,
                material: 6,
            },
        },
        &localizer,
    );

    assert_eq!(silhouette.head.label, "Head");
    assert_eq!(silhouette.left_arm.health_value, 54);
    assert_eq!(silhouette.right_leg.health_value, 0);
}

#[test]
fn machine_panel_view_model_reports_live_machine_state() {
    let mut session = session_for_hud();
    let localizer = Localizer::load(Language::English);
    let furnace_material = session
        .materials()
        .id_of("furnace")
        .expect("furnace material");
    let machine_pos = WorldPos {
        x: session.player_position().x,
        y: session.player_position().y + 2,
        z: session.player_position().z,
    };
    let _ = session.world_mut().set_voxel_lazy(
        machine_pos,
        cosmos_core::voxel::Voxel::solid(furnace_material),
    );

    assert!(session.open_machine_panel(machine_pos));
    let machine = session
        .machine_panel_snapshot()
        .expect("machine panel snapshot");
    assert_ne!(machine.recipes, Vec::new());
    assert_eq!(machine.progress_percent, 0);

    let panel =
        MachinePanelViewModel::from_session(&mut session, &localizer).expect("machine panel");
    assert_eq!(panel.recipe_label, "Recipe");
    assert_eq!(panel.status_value, "Idle");
    assert_eq!(panel.input_label, "Input");
    assert_eq!(panel.output_label, "Output");
}

#[test]
fn signal_probe_hud_surfaces_target_machine_diagnostics() {
    let mut session = session_for_hud();
    let localizer = Localizer::load(Language::English);
    let camera = CameraState::from_spawn(session.player_position());
    let furnace_material = session
        .materials()
        .id_of("furnace")
        .expect("furnace material");
    let machine_pos = WorldPos {
        x: session.player_position().x,
        y: session.player_position().y + 2,
        z: session.player_position().z,
    };
    let _ = session.world_mut().set_voxel_lazy(
        machine_pos,
        cosmos_core::voxel::Voxel::solid(furnace_material),
    );
    assert!(session.open_machine_panel(machine_pos));
    session.select_slot(8);
    assert_eq!(session.selected_item_name(), "signal_probe");
    session.apply_probe(InteractionProbeResult {
        hit: Some(InteractionTarget {
            hit: machine_pos,
            place: WorldPos {
                x: machine_pos.x,
                y: machine_pos.y + 1,
                z: machine_pos.z,
            },
            face: Direction::PosY,
            material: furnace_material,
        }),
    });

    let hud = SurvivalHudViewModel::from_session(
        &mut session,
        Some(camera),
        Vec::new(),
        &localizer,
        GameplaySettings::default(),
        IdentityCode::from_bytes([9; 8]),
        &FriendList::default(),
    );

    let diagnostics = hud
        .target_diagnostics
        .expect("signal probe should expose diagnostics");
    assert_eq!(diagnostics.title, "Signal Probe");
    assert!(diagnostics.lines.iter().any(|line| line == "Machine Idle"));
    assert!(diagnostics.lines.iter().any(|line| line == "Progress 0%"));
    assert!(diagnostics.lines.iter().any(|line| line == "Power 100%"));
}

#[test]
fn hud_target_prompt_reports_break_and_place_actions() {
    let mut session = session_for_hud();
    let localizer = Localizer::load(Language::English);
    let camera = CameraState::from_spawn(session.player_position());
    let surface_material = session.active_planet().surface_material;
    let target_pos = WorldPos {
        x: session.player_position().x,
        y: session.player_position().y + 2,
        z: session.player_position().z,
    };
    let place_pos = WorldPos {
        x: target_pos.x,
        y: target_pos.y + 1,
        z: target_pos.z,
    };
    let _ = session.world_mut().set_voxel_lazy(
        target_pos,
        cosmos_core::voxel::Voxel::solid(surface_material),
    );
    session.apply_probe(InteractionProbeResult {
        hit: Some(InteractionTarget {
            hit: target_pos,
            place: place_pos,
            face: Direction::PosY,
            material: surface_material,
        }),
    });

    let hud = SurvivalHudViewModel::from_session(
        &mut session,
        Some(camera),
        Vec::new(),
        &localizer,
        GameplaySettings::default(),
        IdentityCode::from_bytes([9; 8]),
        &FriendList::default(),
    );

    assert!(hud.target.visible);
    assert_eq!(hud.target.subtitle, None);
    assert_eq!(hud.target.left_click_hint.as_deref(), Some("LMB Break"));
    assert_eq!(hud.target.right_click_hint.as_deref(), Some("RMB Place"));
}

#[test]
fn hud_target_prompt_reports_open_for_machine_targets() {
    let mut session = session_for_hud();
    let localizer = Localizer::load(Language::English);
    let camera = CameraState::from_spawn(session.player_position());
    let furnace_material = session
        .materials()
        .id_of("furnace")
        .expect("furnace material");
    let machine_pos = WorldPos {
        x: session.player_position().x,
        y: session.player_position().y + 2,
        z: session.player_position().z,
    };
    let _ = session.world_mut().set_voxel_lazy(
        machine_pos,
        cosmos_core::voxel::Voxel::solid(furnace_material),
    );
    session.apply_probe(InteractionProbeResult {
        hit: Some(InteractionTarget {
            hit: machine_pos,
            place: WorldPos {
                x: machine_pos.x,
                y: machine_pos.y + 1,
                z: machine_pos.z,
            },
            face: Direction::PosY,
            material: furnace_material,
        }),
    });

    let hud = SurvivalHudViewModel::from_session(
        &mut session,
        Some(camera),
        Vec::new(),
        &localizer,
        GameplaySettings::default(),
        IdentityCode::from_bytes([9; 8]),
        &FriendList::default(),
    );

    assert!(hud.target.visible);
    assert_eq!(hud.target.subtitle, None);
    assert_eq!(hud.target.left_click_hint.as_deref(), Some("LMB Break"));
    assert_eq!(hud.target.right_click_hint.as_deref(), Some("RMB Open"));
}

#[test]
fn hud_view_model_marks_self_and_friends_in_player_roster() {
    let mut session = session_for_hud();
    let localizer = Localizer::load(Language::English);
    let local_code = IdentityCode::from_bytes([1; 8]);
    let friend_code = IdentityCode::from_bytes([2; 8]);
    let stranger_code = IdentityCode::from_bytes([3; 8]);
    let mut friends = FriendList::default();
    assert!(friends.insert(friend_code));

    session.apply_server_packet(&ServerPacket::PlayerRoster {
        players: vec![
            PlayerPresence {
                player: PlayerId(2),
                identity_code: friend_code,
                display_name: "ally".into(),
            },
            PlayerPresence {
                player: PlayerId(1),
                identity_code: local_code,
                display_name: "self".into(),
            },
        ],
    });
    session.apply_server_packet(&ServerPacket::PlayerJoined {
        player: PlayerPresence {
            player: PlayerId(3),
            identity_code: stranger_code,
            display_name: "stranger".into(),
        },
    });
    session.apply_server_packet(&ServerPacket::PlayerLeft {
        player: PlayerPresence {
            player: PlayerId(3),
            identity_code: stranger_code,
            display_name: "stranger".into(),
        },
    });
    let camera = CameraState::from_spawn(session.player_position());

    let hud = SurvivalHudViewModel::from_session(
        &mut session,
        Some(camera),
        Vec::new(),
        &localizer,
        GameplaySettings::default(),
        local_code,
        &friends,
    );

    assert_eq!(hud.player_roster.title, "Players");
    assert_eq!(hud.player_roster.players.len(), 2);
    assert_eq!(hud.player_roster.players[0].display_name, "ally");
    assert!(hud.player_roster.players[0].is_friend);
    assert!(!hud.player_roster.players[0].is_self);
    assert_eq!(hud.player_roster.players[1].display_name, "self");
    assert!(hud.player_roster.players[1].is_self);
    assert!(!hud.player_roster.players[1].is_friend);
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
    world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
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
