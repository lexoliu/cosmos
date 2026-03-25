use cosmos::interaction::{
    AchievementMenuViewModel, Blueprint, BlueprintVoxel, BuildBrush, ChatCommand, ChatState,
    MirrorPlane,
};
use cosmos_core::achievement::{AchievementId, AchievementRegistry, PlayerAchievements};
use cosmos_core::coord::{LocalPos, WorldPos};
use cosmos_core::direction::Direction;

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
