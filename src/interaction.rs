use cosmos_core::achievement::{AchievementDef, AchievementId, AchievementRegistry, PlayerAchievements};
use cosmos_core::coord::{LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::voxel::MaterialId;

use crate::i18n::{HudStrings, Localizer};
use crate::ingame::{InGameSession, InteractionTarget, SurvivalStats};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrushShape {
    Point,
    Line,
    Plane,
    Box,
    Sphere,
    Cylinder,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildBrush {
    pub shape: BrushShape,
    pub primary: u8,
    pub secondary: u8,
}

impl BuildBrush {
    #[must_use]
    pub const fn point() -> Self {
        Self {
            shape: BrushShape::Point,
            primary: 1,
            secondary: 1,
        }
    }

    #[must_use]
    pub const fn line(length: u8) -> Self {
        Self {
            shape: BrushShape::Line,
            primary: length,
            secondary: 1,
        }
    }

    #[must_use]
    pub const fn sphere(radius: u8) -> Self {
        Self {
            shape: BrushShape::Sphere,
            primary: radius,
            secondary: radius,
        }
    }

    #[must_use]
    pub const fn cylinder(radius: u8, height: u8) -> Self {
        Self {
            shape: BrushShape::Cylinder,
            primary: radius,
            secondary: height,
        }
    }

    #[must_use]
    pub const fn cuboid(width: u8, height: u8) -> Self {
        Self {
            shape: BrushShape::Box,
            primary: width,
            secondary: height,
        }
    }

    #[must_use]
    pub fn affected_positions(self, origin: WorldPos, facing: Direction) -> Vec<WorldPos> {
        match self.shape {
            BrushShape::Point => vec![origin],
            BrushShape::Line => {
                let (dx, dy, dz) = facing.offset();
                (0..self.primary.max(1))
                    .map(|step| WorldPos {
                        x: origin.x + i64::from(dx) * i64::from(step),
                        y: origin.y + i64::from(dy) * i64::from(step),
                        z: origin.z + i64::from(dz) * i64::from(step),
                    })
                    .collect()
            }
            BrushShape::Plane => {
                let half = i64::from(self.primary.max(1) - 1);
                let mut positions = Vec::new();
                for ay in 0..=half {
                    for ax in 0..=half {
                        positions.push(WorldPos {
                            x: origin.x + ax,
                            y: origin.y,
                            z: origin.z + ay,
                        });
                    }
                }
                positions
            }
            BrushShape::Box => {
                let width = i64::from(self.primary.max(1));
                let height = i64::from(self.secondary.max(1));
                let mut positions = Vec::new();
                for z in 0..width {
                    for y in 0..height {
                        for x in 0..width {
                            positions.push(WorldPos {
                                x: origin.x + x,
                                y: origin.y + y,
                                z: origin.z + z,
                            });
                        }
                    }
                }
                positions
            }
            BrushShape::Sphere => {
                let radius = i64::from(self.primary);
                let mut positions = Vec::new();
                for z in -radius..=radius {
                    for y in -radius..=radius {
                        for x in -radius..=radius {
                            if x * x + y * y + z * z <= radius * radius {
                                positions.push(WorldPos {
                                    x: origin.x + x,
                                    y: origin.y + y,
                                    z: origin.z + z,
                                });
                            }
                        }
                    }
                }
                positions
            }
            BrushShape::Cylinder => {
                let radius = i64::from(self.primary);
                let height = i64::from(self.secondary.max(1));
                let mut positions = Vec::new();
                for y in 0..height {
                    for z in -radius..=radius {
                        for x in -radius..=radius {
                            if x * x + z * z <= radius * radius {
                                positions.push(WorldPos {
                                    x: origin.x + x,
                                    y: origin.y + y,
                                    z: origin.z + z,
                                });
                            }
                        }
                    }
                }
                positions
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirrorPlane {
    X(i64),
    Y(i64),
    Z(i64),
}

impl MirrorPlane {
    #[must_use]
    pub fn mirror(self, pos: WorldPos) -> WorldPos {
        match self {
            Self::X(axis) => WorldPos {
                x: axis - (pos.x - axis),
                ..pos
            },
            Self::Y(axis) => WorldPos {
                y: axis - (pos.y - axis),
                ..pos
            },
            Self::Z(axis) => WorldPos {
                z: axis - (pos.z - axis),
                ..pos
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlueprintVoxel {
    pub local: LocalPos,
    pub material: MaterialId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Blueprint {
    pub size: [u8; 3],
    pub voxels: Vec<BlueprintVoxel>,
}

impl Blueprint {
    #[must_use]
    pub fn new(size: [u8; 3], voxels: Vec<BlueprintVoxel>) -> Self {
        assert!(size.into_iter().all(|extent| extent > 0), "blueprint extents must be positive");
        Self { size, voxels }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatMessageKind {
    Player,
    Whisper { target: String },
    PlayerJoined,
    PlayerLeft,
    Death,
    AchievementUnlock,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatEntry {
    pub sender: String,
    pub content: String,
    pub kind: ChatMessageKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatCommand {
    Say { content: String },
    Whisper { player: String, content: String },
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ChatState {
    open: bool,
    draft: String,
    history: Vec<ChatEntry>,
}

impl ChatState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn open(&mut self) {
        self.open = true;
    }

    pub fn close(&mut self) {
        self.open = false;
    }

    #[must_use]
    pub fn is_open(&self) -> bool {
        self.open
    }

    #[must_use]
    pub fn draft(&self) -> &str {
        &self.draft
    }

    pub fn draft_mut(&mut self) -> &mut String {
        &mut self.draft
    }

    pub fn push_text(&mut self, text: &str) {
        self.draft.push_str(text);
    }

    pub fn backspace(&mut self) {
        let _ = self.draft.pop();
    }

    pub fn clear_draft(&mut self) {
        self.draft.clear();
    }

    pub fn push(&mut self, entry: ChatEntry) {
        self.history.push(entry);
    }

    #[must_use]
    pub fn history(&self) -> &[ChatEntry] {
        &self.history
    }

    pub fn take_submission(&mut self) -> Option<ChatCommand> {
        let command = self.parse_input(&self.draft);
        if command.is_some() {
            self.clear_draft();
        }
        command
    }

    pub fn parse_input(&self, input: &str) -> Option<ChatCommand> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return None;
        }
        if let Some(rest) = trimmed.strip_prefix("/w ").or_else(|| trimmed.strip_prefix("/whisper ")) {
            let mut parts = rest.splitn(2, ' ');
            let player = parts.next()?.trim();
            let content = parts.next()?.trim();
            if player.is_empty() || content.is_empty() {
                return None;
            }
            return Some(ChatCommand::Whisper {
                player: player.to_owned(),
                content: content.to_owned(),
            });
        }
        Some(ChatCommand::Say {
            content: trimmed.to_owned(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AchievementToastViewModel {
    pub title: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuickbarSlotViewModel {
    pub index: usize,
    pub material: MaterialId,
    pub count: u16,
    pub selected: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetViewModel {
    pub title: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurvivalHudViewModel {
    pub health_label: String,
    pub health_value: u16,
    pub hunger_label: String,
    pub hunger_value: u16,
    pub oxygen_label: String,
    pub oxygen_value: u16,
    pub quickbar_label: String,
    pub quickbar: Vec<QuickbarSlotViewModel>,
    pub target: TargetViewModel,
    pub chat_hint: String,
    pub achievement_title: String,
    pub toasts: Vec<AchievementToastViewModel>,
}

impl AchievementToastViewModel {
    #[must_use]
    pub fn from_definition(def: &AchievementDef) -> Self {
        Self {
            title: def.name.clone(),
            description: def.description.clone(),
        }
    }
}

impl TargetViewModel {
    #[must_use]
    pub fn from_target(target: Option<InteractionTarget>, session: &InGameSession, strings: &HudStrings) -> Self {
        let Some(target) = target else {
            return Self {
                title: strings.target.clone(),
                description: strings.no_target.clone(),
            };
        };
        let material_name = session
            .materials()
            .name_of(target.material)
            .unwrap_or("unknown");
        Self {
            title: strings.target.clone(),
            description: format!(
                "{} ({}, {}, {})",
                material_name, target.hit.x, target.hit.y, target.hit.z
            ),
        }
    }
}

impl SurvivalHudViewModel {
    #[must_use]
    pub fn from_session(
        session: &InGameSession,
        toasts: Vec<AchievementToastViewModel>,
        localizer: &Localizer,
    ) -> Self {
        let hud = &localizer.strings().hud;
        let SurvivalStats {
            health,
            hunger,
            oxygen,
        } = session.stats();
        let quickbar = session
            .quickbar()
            .iter()
            .enumerate()
            .map(|(index, &material)| QuickbarSlotViewModel {
                index,
                material,
                count: session.available_count(material),
                selected: index == session.selected_slot(),
            })
            .collect();
        Self {
            health_label: hud.health.clone(),
            health_value: health,
            hunger_label: hud.hunger.clone(),
            hunger_value: hunger,
            oxygen_label: hud.oxygen.clone(),
            oxygen_value: oxygen,
            quickbar_label: hud.quickbar.clone(),
            quickbar,
            target: TargetViewModel::from_target(session.target(), session, hud),
            chat_hint: hud.chat_hint.clone(),
            achievement_title: hud.achievements.clone(),
            toasts,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AchievementTreeEntryViewModel {
    pub id: AchievementId,
    pub name: String,
    pub hidden: bool,
    pub unlocked: bool,
    pub progress: u64,
    pub target: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AchievementMenuViewModel {
    pub entries: Vec<AchievementTreeEntryViewModel>,
}

impl AchievementMenuViewModel {
    #[must_use]
    pub fn from_progress(
        registry: &AchievementRegistry,
        progress: &PlayerAchievements,
    ) -> Self {
        let entries = registry
            .iter()
            .map(|achievement| AchievementTreeEntryViewModel {
                id: achievement.id.clone(),
                name: achievement.name.clone(),
                hidden: achievement.hidden,
                unlocked: progress.is_unlocked(&achievement.id),
                progress: progress.progress_of(&achievement.id, registry),
                target: achievement.criteria.target,
            })
            .collect();
        Self { entries }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AchievementMenuViewModel, Blueprint, BlueprintVoxel, BuildBrush, BrushShape, ChatCommand,
        ChatEntry, ChatMessageKind, ChatState, MirrorPlane,
    };
    use cosmos_core::achievement::{AchievementId, AchievementRegistry, PlayerAchievements};
    use cosmos_core::coord::{LocalPos, WorldPos};
    use cosmos_core::direction::Direction;

    #[test]
    fn line_brush_follows_facing_direction() {
        let positions = BuildBrush::line(3)
            .affected_positions(WorldPos { x: 1, y: 2, z: 3 }, Direction::PosX);
        assert_eq!(positions.len(), 3);
        assert_eq!(positions[2], WorldPos { x: 3, y: 2, z: 3 });
    }

    #[test]
    fn sphere_brush_contains_origin() {
        let positions = BuildBrush::sphere(1)
            .affected_positions(WorldPos { x: 0, y: 0, z: 0 }, Direction::PosY);
        assert!(positions.contains(&WorldPos { x: 0, y: 0, z: 0 }));
        assert!(positions.iter().all(|pos| {
            let dx = pos.x;
            let dy = pos.y;
            let dz = pos.z;
            dx * dx + dy * dy + dz * dz <= 1
        }));
    }

    #[test]
    fn mirror_plane_reflects_across_axis() {
        let mirrored = MirrorPlane::X(4).mirror(WorldPos { x: 6, y: 1, z: 2 });
        assert_eq!(mirrored, WorldPos { x: 2, y: 1, z: 2 });
    }

    #[test]
    fn blueprint_requires_positive_extents() {
        let blueprint = Blueprint::new(
            [2, 2, 2],
            vec![BlueprintVoxel {
                local: LocalPos::new(1, 1, 1),
                material: 7,
            }],
        );
        assert_eq!(blueprint.voxels.len(), 1);
    }

    #[test]
    fn chat_parser_supports_global_and_whisper_commands() {
        let state = ChatState::new();
        assert_eq!(
            state.parse_input("hello"),
            Some(ChatCommand::Say {
                content: "hello".into(),
            })
        );
        assert_eq!(
            state.parse_input("/w lex hi"),
            Some(ChatCommand::Whisper {
                player: "lex".into(),
                content: "hi".into(),
            })
        );
    }

    #[test]
    fn chat_history_tracks_system_messages() {
        let mut state = ChatState::new();
        state.open();
        state.push(ChatEntry {
            sender: "system".into(),
            content: "joined".into(),
            kind: ChatMessageKind::PlayerJoined,
        });
        assert!(state.is_open());
        assert_eq!(state.history().len(), 1);
    }

    #[test]
    fn chat_draft_supports_edit_and_submit() {
        let mut state = ChatState::new();
        state.open();
        state.push_text("hello");
        state.backspace();
        state.push_text("o");
        assert_eq!(state.draft(), "hello");
        assert_eq!(
            state.take_submission(),
            Some(ChatCommand::Say {
                content: "hello".into(),
            })
        );
        assert!(state.draft().is_empty());
    }

    #[test]
    fn achievement_menu_view_tracks_progress_and_unlocks() {
        let registry = AchievementRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/achievements.toml"
        )))
        .expect("parse achievements.toml");
        let mut progress = PlayerAchievements::new();
        let _ = progress.apply_event("visit_planet", 2, &registry);
        progress.unlock(AchievementId::new("lumberjack"));
        let menu = AchievementMenuViewModel::from_progress(&registry, &progress);
        assert!(menu.entries.iter().any(|entry| entry.unlocked));
        assert!(menu.entries.iter().any(|entry| entry.progress == 2));
    }

    #[test]
    fn point_brush_reports_single_position() {
        let positions = BuildBrush {
            shape: BrushShape::Point,
            primary: 1,
            secondary: 1,
        }
        .affected_positions(WorldPos { x: 9, y: 8, z: 7 }, Direction::PosZ);
        assert_eq!(positions, vec![WorldPos { x: 9, y: 8, z: 7 }]);
    }
}
