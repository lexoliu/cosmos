use std::collections::BTreeSet;

use cosmos_core::achievement::{
    AchievementDef, AchievementId, AchievementRegistry, PlayerAchievements,
};
use cosmos_core::coord::{LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::identity::IdentityCode;
use cosmos_core::voxel::MaterialId;
use cosmos_industry::MachineStatus;
use serde::{Deserialize, Serialize};

use crate::actors::PlayerBodyParts;
use crate::camera::CameraState;
use crate::game_mode::GameMode;
use crate::i18n::{HudStrings, Localizer};
use crate::identity::FriendList;
use crate::ingame::{
    BuildToolState, DebugOverlaySnapshot, InGameSession, InteractionTarget, MachinePanelSnapshot,
    SurvivalMeter, SurvivalStats, TargetActionPrompt, TargetActionPromptKind, TargetActionTrigger,
};
use crate::settings::GameplaySettings;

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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlueprintVoxel {
    pub local: LocalPos,
    pub material: MaterialId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Blueprint {
    pub size: [u8; 3],
    pub voxels: Vec<BlueprintVoxel>,
}

impl Blueprint {
    #[must_use]
    pub fn new(size: [u8; 3], voxels: Vec<BlueprintVoxel>) -> Self {
        assert!(
            size.into_iter().all(|extent| extent > 0),
            "blueprint extents must be positive"
        );
        Self { size, voxels }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatMessageKind {
    Player,
    Whisper { target: String },
    System,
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
    Say {
        content: String,
    },
    Whisper {
        player: String,
        content: String,
    },
    Mute {
        player: String,
    },
    Unmute {
        player: String,
    },
    Teleport {
        player: String,
        position: WorldPos,
    },
    Give {
        player: String,
        item_name: String,
        count: u16,
    },
    GameMode {
        player: String,
        mode: GameMode,
    },
    Time {
        ticks: u64,
    },
    Invalid {
        message: String,
    },
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ChatState {
    open: bool,
    draft: String,
    history: Vec<ChatEntry>,
    muted_players: BTreeSet<String>,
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

    pub fn begin_whisper(&mut self, player: &str) {
        let player = player.trim();
        assert!(!player.is_empty(), "whisper target cannot be empty");
        self.open();
        self.draft.clear();
        self.draft.push_str("/w ");
        self.draft.push_str(player);
        self.draft.push(' ');
    }

    pub fn push(&mut self, entry: ChatEntry) {
        if self.is_message_muted(&entry) {
            return;
        }
        self.history.push(entry);
    }

    pub fn push_system_message(&mut self, content: impl Into<String>) {
        self.push(ChatEntry {
            sender: "system".to_owned(),
            content: content.into(),
            kind: ChatMessageKind::System,
        });
    }

    #[must_use]
    pub fn history(&self) -> &[ChatEntry] {
        &self.history
    }

    #[must_use]
    pub fn is_muted(&self, player: &str) -> bool {
        self.muted_players.contains(player)
    }

    pub fn mute(&mut self, player: impl Into<String>) -> bool {
        self.muted_players.insert(player.into())
    }

    pub fn unmute(&mut self, player: &str) -> bool {
        self.muted_players.remove(player)
    }

    pub fn toggle_mute_with_feedback(&mut self, player: &str) -> bool {
        let player = player.trim();
        assert!(!player.is_empty(), "mute target cannot be empty");
        if self.unmute(player) {
            self.push_system_message(format!("Unmuted {player}"));
            return false;
        }
        assert!(
            self.mute(player.to_owned()),
            "mute toggle should insert player"
        );
        self.push_system_message(format!("Muted {player}"));
        true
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
        if trimmed.starts_with('/') {
            return Some(match Self::parse_slash_command(trimmed) {
                Ok(command) => command,
                Err(message) => ChatCommand::Invalid { message },
            });
        }
        Some(ChatCommand::Say {
            content: trimmed.to_owned(),
        })
    }

    fn parse_slash_command(input: &str) -> Result<ChatCommand, String> {
        if let Some(rest) = input
            .strip_prefix("/w ")
            .or_else(|| input.strip_prefix("/whisper "))
        {
            let mut parts = rest.splitn(2, ' ');
            let player = parts
                .next()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| "usage: /whisper <player> <message>".to_owned())?;
            let content = parts
                .next()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| "usage: /whisper <player> <message>".to_owned())?;
            return Ok(ChatCommand::Whisper {
                player: player.to_owned(),
                content: content.to_owned(),
            });
        }

        let command = input
            .strip_prefix('/')
            .ok_or_else(|| "command must start with /".to_owned())?;
        let parts = command.split_whitespace().collect::<Vec<_>>();
        let Some(name) = parts.first().copied() else {
            return Err("command must not be blank".to_owned());
        };
        match name {
            "mute" => Ok(ChatCommand::Mute {
                player: parse_chat_single_arg(&parts, "/mute <player>")?.to_owned(),
            }),
            "unmute" => Ok(ChatCommand::Unmute {
                player: parse_chat_single_arg(&parts, "/unmute <player>")?.to_owned(),
            }),
            "tp" => Ok(ChatCommand::Teleport {
                player: parse_chat_exact_args(&parts, 5, "/tp <player> <x> <y> <z>")?[1].to_owned(),
                position: WorldPos {
                    x: parts[2]
                        .parse()
                        .map_err(|_| "invalid /tp x coordinate".to_owned())?,
                    y: parts[3]
                        .parse()
                        .map_err(|_| "invalid /tp y coordinate".to_owned())?,
                    z: parts[4]
                        .parse()
                        .map_err(|_| "invalid /tp z coordinate".to_owned())?,
                },
            }),
            "give" => Ok(ChatCommand::Give {
                player: parse_chat_exact_args(&parts, 4, "/give <player> <item> <count>")?[1]
                    .to_owned(),
                item_name: parts[2].to_owned(),
                count: parts[3]
                    .parse()
                    .map_err(|_| "invalid /give count".to_owned())?,
            }),
            "gamemode" => Ok(ChatCommand::GameMode {
                player: parse_chat_exact_args(&parts, 3, "/gamemode <player> <mode>")?[1]
                    .to_owned(),
                mode: parts[2].parse()?,
            }),
            "time" => Ok(ChatCommand::Time {
                ticks: parse_chat_single_arg(&parts, "/time <ticks>")?
                    .parse()
                    .map_err(|_| "invalid /time ticks".to_owned())?,
            }),
            "weather" | "kick" | "ban" | "unban" | "invite" | "backup" | "whitelist" => {
                Err(format!("singleplayer does not support /{name}"))
            }
            other => Err(format!("unknown command /{other}")),
        }
    }

    fn is_message_muted(&self, entry: &ChatEntry) -> bool {
        matches!(
            entry.kind,
            ChatMessageKind::Player | ChatMessageKind::Whisper { .. }
        ) && self.is_muted(&entry.sender)
    }
}

fn parse_chat_single_arg<'a>(parts: &'a [&str], usage: &str) -> Result<&'a str, String> {
    Ok(parse_chat_exact_args(parts, 2, usage)?[1])
}

fn parse_chat_exact_args<'a>(
    parts: &'a [&str],
    expected: usize,
    usage: &str,
) -> Result<&'a [&'a str], String> {
    if parts.len() != expected {
        return Err(format!("usage: {usage}"));
    }
    Ok(parts)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AchievementToastViewModel {
    pub title: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuickbarSlotViewModel {
    pub index: usize,
    pub label: String,
    pub count: u16,
    pub durability_percent: Option<u8>,
    pub selected: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetViewModel {
    pub title: String,
    pub subtitle: Option<String>,
    pub left_click_hint: Option<String>,
    pub right_click_hint: Option<String>,
    pub visible: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompassMarkerViewModel {
    pub label: String,
    pub distance_voxels: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompassViewModel {
    pub title: String,
    pub cardinal: String,
    pub heading_degrees: u16,
    pub markers: Vec<CompassMarkerViewModel>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugOverlayViewModel {
    pub title: String,
    pub lines: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarningOverlayKind {
    LowHealth,
    Freezing,
    Overheating,
    LowOxygen,
    Radiation,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarningOverlayEntryViewModel {
    pub kind: WarningOverlayKind,
    pub label: String,
    pub strength_percent: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WarningOverlayViewModel {
    pub entries: Vec<WarningOverlayEntryViewModel>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BodyPartViewModel {
    pub label: String,
    pub health_value: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BodySilhouetteViewModel {
    pub head: BodyPartViewModel,
    pub torso: BodyPartViewModel,
    pub left_arm: BodyPartViewModel,
    pub right_arm: BodyPartViewModel,
    pub left_leg: BodyPartViewModel,
    pub right_leg: BodyPartViewModel,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineRecipeOptionViewModel {
    pub id: u16,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineBufferEntryViewModel {
    pub name: String,
    pub count: u16,
    pub durability_percent: Option<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachinePanelViewModel {
    pub title: String,
    pub recipe_label: String,
    pub no_recipe_label: String,
    pub selected_recipe_id: Option<u16>,
    pub selected_recipe_name: String,
    pub recipes: Vec<MachineRecipeOptionViewModel>,
    pub status_label: String,
    pub status_value: String,
    pub progress_label: String,
    pub progress_percent: u8,
    pub power_label: String,
    pub power_percent: u8,
    pub temperature_label: String,
    pub temperature_kelvin: u16,
    pub input_label: String,
    pub output_label: String,
    pub empty_label: String,
    pub input_buffer: Vec<MachineBufferEntryViewModel>,
    pub output_buffer: Vec<MachineBufferEntryViewModel>,
    pub insert_selected_label: String,
    pub extract_output_label: String,
    pub selected_item_name: String,
    pub can_insert_selected: bool,
    pub can_extract_output: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetDiagnosticsViewModel {
    pub title: String,
    pub lines: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildToolViewModel {
    pub title: String,
    pub brush_label: String,
    pub brush_value: String,
    pub point_label: String,
    pub line_label: String,
    pub plane_label: String,
    pub box_label: String,
    pub sphere_label: String,
    pub cylinder_label: String,
    pub primary_label: String,
    pub primary_value: u8,
    pub secondary_label: String,
    pub secondary_value: Option<u8>,
    pub symmetry_label: String,
    pub symmetry_off_label: String,
    pub symmetry_value: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurvivalHudViewModel {
    pub compass: CompassViewModel,
    pub body_silhouette: BodySilhouetteViewModel,
    pub health_label: String,
    pub health_value: u16,
    pub hunger_label: String,
    pub hunger_value: u16,
    pub oxygen_label: String,
    pub oxygen_value: u16,
    pub body_temperature_label: String,
    pub body_temperature_value: u16,
    pub radiation_label: String,
    pub radiation_value: u16,
    pub quickbar_label: String,
    pub selected_label: String,
    pub selected_item_name: String,
    pub quickbar: Vec<QuickbarSlotViewModel>,
    pub build_tools: BuildToolViewModel,
    pub target: TargetViewModel,
    pub target_diagnostics: Option<TargetDiagnosticsViewModel>,
    pub next_hint_label: String,
    pub next_hint: Option<String>,
    pub coordinates: Option<String>,
    pub player_roster: PlayerRosterViewModel,
    pub chat_hint: String,
    pub chat_action_whisper: String,
    pub chat_action_mute: String,
    pub chat_action_unmute: String,
    pub achievement_title: String,
    pub toasts: Vec<AchievementToastViewModel>,
    pub warning_overlay: WarningOverlayViewModel,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlayerRosterViewModel {
    pub title: String,
    pub players: Vec<PlayerRosterEntryViewModel>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlayerRosterEntryViewModel {
    pub player_id: u64,
    pub display_name: String,
    pub is_self: bool,
    pub is_friend: bool,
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
    pub fn from_target(
        target: Option<InteractionTarget>,
        session: &InGameSession,
        strings: &HudStrings,
    ) -> Self {
        let Some(target) = target else {
            return Self {
                title: strings.target.clone(),
                subtitle: None,
                left_click_hint: None,
                right_click_hint: None,
                visible: false,
            };
        };
        let material_name = session
            .materials()
            .name_of(target.material)
            .unwrap_or("unknown");
        let prompts = session.target_action_prompts(target);
        Self {
            title: material_name.to_owned(),
            subtitle: None,
            left_click_hint: prompt_text(&prompts, TargetActionTrigger::LeftMouse, strings),
            right_click_hint: prompt_text(&prompts, TargetActionTrigger::RightMouse, strings),
            visible: true,
        }
    }
}

fn prompt_text(
    prompts: &[TargetActionPrompt],
    trigger: TargetActionTrigger,
    strings: &HudStrings,
) -> Option<String> {
    prompts
        .iter()
        .find(|prompt| prompt.trigger == trigger)
        .map(|prompt| {
            format!(
                "{} {}",
                prompt_trigger_label(prompt.trigger, strings),
                prompt_kind_label(prompt.kind, strings)
            )
        })
}

fn prompt_trigger_label(trigger: TargetActionTrigger, strings: &HudStrings) -> &str {
    match trigger {
        TargetActionTrigger::LeftMouse => &strings.mouse_left,
        TargetActionTrigger::RightMouse => &strings.mouse_right,
    }
}

fn prompt_kind_label(kind: TargetActionPromptKind, strings: &HudStrings) -> &str {
    match kind {
        TargetActionPromptKind::Break => &strings.action_break,
        TargetActionPromptKind::Harvest => &strings.action_harvest,
        TargetActionPromptKind::Place => &strings.action_place,
        TargetActionPromptKind::Open => &strings.action_open,
        TargetActionPromptKind::Program => &strings.action_program,
        TargetActionPromptKind::InstallChip => &strings.action_install_chip,
        TargetActionPromptKind::ToggleMode => &strings.action_toggle_mode,
    }
}

impl CompassViewModel {
    #[must_use]
    pub fn from_session(
        session: &InGameSession,
        camera: CameraState,
        strings: &HudStrings,
    ) -> Self {
        let cardinal = match camera.facing_direction() {
            Direction::NegZ => strings.north.clone(),
            Direction::PosX => strings.east.clone(),
            Direction::PosZ => strings.south.clone(),
            Direction::NegX => strings.west.clone(),
            direction => panic!("unexpected non-cardinal camera direction {direction:?}"),
        };
        let markers = session
            .active_planet()
            .spawn_point
            .map(|spawn| CompassMarkerViewModel {
                label: strings.spawn.clone(),
                distance_voxels: distance_between(session.player_position(), spawn),
            })
            .into_iter()
            .collect();
        Self {
            title: strings.compass.clone(),
            cardinal,
            heading_degrees: camera.heading_degrees(),
            markers,
        }
    }
}

impl DebugOverlayViewModel {
    #[must_use]
    pub fn from_session(session: &mut InGameSession, fps: u16, strings: &HudStrings) -> Self {
        let DebugOverlaySnapshot {
            player_position,
            biome_name,
            light_level,
            temperature_kelvin,
            entity_count,
        } = session.debug_overlay_snapshot();
        let (chunk, local) = player_position.to_chunk_and_local();
        Self {
            title: strings.debug.clone(),
            lines: vec![
                format!("{}: {}", strings.planet, session.active_planet().name),
                format!(
                    "World ({}, {}, {})  Chunk ({}, {}, {})  Local ({}, {}, {})",
                    player_position.x,
                    player_position.y,
                    player_position.z,
                    chunk.x,
                    chunk.y,
                    chunk.z,
                    local.x,
                    local.y,
                    local.z
                ),
                format!("{}: {}", strings.biome, biome_name),
                format!("{}: {:.0}%", strings.light, light_level * 100.0),
                format!("{}: {:.0}K", strings.temperature, temperature_kelvin),
                format!("{}: {}", strings.fps, fps),
                format!("{}: {}", strings.entities, entity_count),
            ],
        }
    }
}

impl WarningOverlayViewModel {
    #[must_use]
    pub fn from_state(
        stats: SurvivalStats,
        environment_temperature_kelvin: f32,
        strings: &HudStrings,
    ) -> Self {
        let mut entries = Vec::new();
        push_warning(
            &mut entries,
            WarningOverlayKind::LowHealth,
            strings.warning_low_health.clone(),
            remaining_meter_strength(stats.health.value(), 25),
        );
        push_warning(
            &mut entries,
            WarningOverlayKind::LowOxygen,
            strings.warning_low_oxygen.clone(),
            remaining_meter_strength(stats.oxygen.value(), 25),
        );
        push_warning(
            &mut entries,
            WarningOverlayKind::Radiation,
            strings.warning_radiation.clone(),
            accumulated_meter_strength(stats.radiation.value(), 50),
        );
        push_warning(
            &mut entries,
            WarningOverlayKind::Freezing,
            strings.warning_freezing.clone(),
            cold_warning_strength(environment_temperature_kelvin),
        );
        push_warning(
            &mut entries,
            WarningOverlayKind::Overheating,
            strings.warning_overheating.clone(),
            heat_warning_strength(environment_temperature_kelvin),
        );
        Self { entries }
    }
}

impl BodySilhouetteViewModel {
    #[must_use]
    pub fn from_parts(parts: PlayerBodyParts, strings: &HudStrings) -> Self {
        Self {
            head: body_part_view_model(parts.head.health, &strings.head),
            torso: body_part_view_model(parts.torso.health, &strings.torso),
            left_arm: body_part_view_model(parts.left_arm.health, &strings.left_arm),
            right_arm: body_part_view_model(parts.right_arm.health, &strings.right_arm),
            left_leg: body_part_view_model(parts.left_leg.health, &strings.left_leg),
            right_leg: body_part_view_model(parts.right_leg.health, &strings.right_leg),
        }
    }
}

impl MachinePanelViewModel {
    #[must_use]
    pub fn from_session(session: &mut InGameSession, strings: &HudStrings) -> Option<Self> {
        let MachinePanelSnapshot {
            pos,
            machine_name,
            status,
            recipe,
            recipes,
            progress_percent,
            power_percent,
            temperature_kelvin,
            input_buffer,
            output_buffer,
            selected_item_name,
            can_insert_selected,
            can_extract_output,
        } = session.machine_panel_snapshot()?;
        let selected_recipe_name = recipe
            .and_then(|selected_id| {
                recipes
                    .iter()
                    .find(|entry| entry.id == selected_id)
                    .map(|entry| entry.name.clone())
            })
            .unwrap_or_else(|| strings.machine_no_recipe.clone());
        Some(Self {
            title: format!("{} ({}, {}, {})", machine_name, pos.x, pos.y, pos.z),
            recipe_label: strings.machine_recipe.clone(),
            no_recipe_label: strings.machine_no_recipe.clone(),
            selected_recipe_id: recipe,
            selected_recipe_name,
            recipes: recipes
                .into_iter()
                .map(|entry| MachineRecipeOptionViewModel {
                    id: entry.id,
                    name: entry.name,
                })
                .collect(),
            status_label: strings.machine_status.clone(),
            status_value: machine_status_label(status, strings).to_owned(),
            progress_label: strings.machine_progress.clone(),
            progress_percent,
            power_label: strings.machine_power.clone(),
            power_percent,
            temperature_label: strings.machine_temperature.clone(),
            temperature_kelvin,
            input_label: strings.machine_input.clone(),
            output_label: strings.machine_output.clone(),
            empty_label: strings.machine_empty.clone(),
            input_buffer: input_buffer
                .into_iter()
                .map(machine_buffer_entry_view_model)
                .collect(),
            output_buffer: output_buffer
                .into_iter()
                .map(machine_buffer_entry_view_model)
                .collect(),
            insert_selected_label: strings.machine_insert_selected.clone(),
            extract_output_label: strings.machine_extract_output.clone(),
            selected_item_name,
            can_insert_selected,
            can_extract_output,
        })
    }
}

impl TargetDiagnosticsViewModel {
    #[must_use]
    pub fn from_session(session: &InGameSession, strings: &HudStrings) -> Option<Self> {
        let snapshot = session.target_diagnostics_snapshot()?;
        let mut lines = Vec::new();
        if let Some(signal) = snapshot.signal {
            lines.push(format!("{} {}", strings.probe_channel, signal.channel));
            lines.push(format!("{} {}/15", strings.probe_signal, signal.strength));
        }
        if let Some(machine) = snapshot.machine {
            lines.push(format!(
                "{} {}",
                strings.probe_machine,
                machine_status_label(machine.status, strings),
            ));
            lines.push(format!(
                "{} {}%",
                strings.machine_progress, machine.progress_percent
            ));
            lines.push(format!(
                "{} {}%",
                strings.machine_power, machine.power_percent
            ));
            lines.push(format!(
                "{} {}/{} mW",
                strings.machine_power,
                machine.power_supply_milliwatts,
                machine.power_demand_milliwatts,
            ));
            lines.push(format!(
                "{} {}",
                strings.machine_recipe,
                if machine.recipe_name.is_empty() {
                    strings.machine_no_recipe.as_str()
                } else {
                    machine.recipe_name.as_str()
                },
            ));
            lines.push(format!(
                "{} {}K",
                strings.machine_temperature, machine.temperature_kelvin
            ));
        }
        if let Some(logistics) = snapshot.logistics {
            lines.push(format!(
                "{} {}",
                strings.probe_logistics,
                logistics_kind_label(&logistics, strings),
            ));
            lines.push(format!(
                "{} {}",
                strings.probe_powered,
                bool_label(logistics.powered, &strings.probe_on, &strings.probe_off),
            ));
            if let Some(direction) = logistics.direction {
                lines.push(format!(
                    "{} {}",
                    strings.probe_direction,
                    direction_label(direction),
                ));
            }
            if let Some(speed_tenths) = logistics.speed_tenths {
                lines.push(format!(
                    "{} {}.{}",
                    strings.probe_speed,
                    speed_tenths / 10,
                    speed_tenths % 10,
                ));
            }
            if let Some(filter_name) = logistics.filter_name {
                lines.push(format!("{} {}", strings.probe_filter, filter_name));
            }
            if let Some(capacity) = logistics.capacity {
                let stored = logistics.stored_items.unwrap_or(0);
                lines.push(format!(
                    "{} {}/{}",
                    strings.probe_capacity, stored, capacity
                ));
            } else if let Some(stored) = logistics.stored_items {
                lines.push(format!("{} {}", strings.probe_stored, stored));
            }
            if let Some(fluid_only) = logistics.fluid_only {
                lines.push(format!(
                    "{} {}",
                    strings.probe_fluid_only,
                    bool_label(fluid_only, &strings.probe_yes, &strings.probe_no),
                ));
            }
            if let Some(rate_tenths) = logistics.rate_tenths {
                lines.push(format!(
                    "{} {}.{}",
                    strings.probe_speed,
                    rate_tenths / 10,
                    rate_tenths % 10,
                ));
            }
        }
        Some(Self {
            title: strings.probe_title.clone(),
            lines,
        })
    }
}

impl BuildToolViewModel {
    #[must_use]
    pub fn from_state(state: BuildToolState, strings: &HudStrings) -> Self {
        Self {
            title: strings.build_tools.clone(),
            brush_label: strings.build_brush.clone(),
            brush_value: brush_shape_label(state.brush.shape, strings).to_owned(),
            point_label: strings.build_brush_point.clone(),
            line_label: strings.build_brush_line.clone(),
            plane_label: strings.build_brush_plane.clone(),
            box_label: strings.build_brush_box.clone(),
            sphere_label: strings.build_brush_sphere.clone(),
            cylinder_label: strings.build_brush_cylinder.clone(),
            primary_label: strings.build_size.clone(),
            primary_value: state.brush.primary,
            secondary_label: strings.build_secondary.clone(),
            secondary_value: secondary_build_dimension(state.brush),
            symmetry_label: strings.build_symmetry.clone(),
            symmetry_off_label: strings.build_symmetry_off.clone(),
            symmetry_value: build_symmetry_label(state.symmetry, strings),
        }
    }
}

impl SurvivalHudViewModel {
    #[must_use]
    pub fn from_session(
        session: &mut InGameSession,
        camera: Option<CameraState>,
        toasts: Vec<AchievementToastViewModel>,
        localizer: &Localizer,
        gameplay: GameplaySettings,
        local_identity_code: IdentityCode,
        friends: &FriendList,
    ) -> Self {
        let hud = &localizer.strings().hud;
        let camera = camera.unwrap_or_else(|| CameraState::from_spawn(session.player_position()));
        let environment_temperature_kelvin = session.environment_temperature_kelvin();
        let SurvivalStats {
            health,
            hunger,
            oxygen,
            body_temperature,
            radiation,
        } = session.stats();
        let quickbar = session
            .quickbar()
            .iter()
            .enumerate()
            .map(|(index, &slot_index)| {
                let stack = session
                    .inventory()
                    .slots()
                    .get(slot_index)
                    .and_then(|slot| slot.stack);
                let label = stack
                    .and_then(|stack| session.items().name_of(stack.item))
                    .unwrap_or("empty")
                    .to_owned();
                QuickbarSlotViewModel {
                    index,
                    label,
                    count: stack.map(|stack| stack.count).unwrap_or(0),
                    durability_percent: stack.and_then(|stack| {
                        stack.durability.map(|durability| {
                            let max_durability = session.items()[stack.item]
                                .default_durability()
                                .unwrap_or_else(|| {
                                    panic!(
                                        "durable quickbar item {} is missing a max value",
                                        stack.item
                                    )
                                });
                            ((durability.min(max_durability) * 100) / max_durability.max(1)) as u8
                        })
                    }),
                    selected: index == session.selected_slot(),
                }
            })
            .collect();
        let selected_item_name = session.selected_item_name().to_owned();
        let coordinates = gameplay
            .coordinates_visible
            .then(|| format_coordinates(session.player_position()));
        Self {
            compass: CompassViewModel::from_session(session, camera, hud),
            body_silhouette: BodySilhouetteViewModel::from_parts(session.player_body_parts(), hud),
            health_label: hud.health.clone(),
            health_value: health.value(),
            hunger_label: hud.hunger.clone(),
            hunger_value: hunger.value(),
            oxygen_label: hud.oxygen.clone(),
            oxygen_value: oxygen.value(),
            body_temperature_label: hud.body_temperature.clone(),
            body_temperature_value: body_temperature.value(),
            radiation_label: hud.radiation.clone(),
            radiation_value: radiation.value(),
            quickbar_label: hud.quickbar.clone(),
            selected_label: hud.selected.clone(),
            selected_item_name,
            quickbar,
            build_tools: BuildToolViewModel::from_state(session.build_tool_state(), hud),
            target: TargetViewModel::from_target(session.target(), session, hud),
            target_diagnostics: TargetDiagnosticsViewModel::from_session(session, hud),
            next_hint_label: hud.next_hint.clone(),
            next_hint: next_hint_for_session(session, localizer, gameplay),
            coordinates,
            player_roster: PlayerRosterViewModel::from_session(
                session,
                hud,
                local_identity_code,
                friends,
            ),
            chat_hint: hud.chat_hint.clone(),
            chat_action_whisper: hud.chat_action_whisper.clone(),
            chat_action_mute: hud.chat_action_mute.clone(),
            chat_action_unmute: hud.chat_action_unmute.clone(),
            achievement_title: hud.achievements.clone(),
            toasts,
            warning_overlay: WarningOverlayViewModel::from_state(
                SurvivalStats {
                    health,
                    hunger,
                    oxygen,
                    body_temperature,
                    radiation,
                },
                environment_temperature_kelvin,
                hud,
            ),
        }
    }
}

impl PlayerRosterViewModel {
    #[must_use]
    pub fn from_session(
        session: &InGameSession,
        hud: &HudStrings,
        local_identity_code: IdentityCode,
        friends: &FriendList,
    ) -> Self {
        let mut players = session.player_roster();
        players.sort_by(|left, right| {
            left.display_name
                .cmp(&right.display_name)
                .then_with(|| left.player.0.cmp(&right.player.0))
        });
        Self {
            title: hud.players.clone(),
            players: players
                .into_iter()
                .map(|player| PlayerRosterEntryViewModel {
                    player_id: player.player.0,
                    is_self: player.identity_code == local_identity_code,
                    is_friend: friends.contains(&player.identity_code),
                    display_name: player.display_name,
                })
                .collect(),
        }
    }
}

fn distance_between(a: WorldPos, b: WorldPos) -> u32 {
    let dx = (a.x - b.x) as f64;
    let dy = (a.y - b.y) as f64;
    let dz = (a.z - b.z) as f64;
    (dx.mul_add(dx, dy.mul_add(dy, dz * dz)).sqrt().round()) as u32
}

fn push_warning(
    entries: &mut Vec<WarningOverlayEntryViewModel>,
    kind: WarningOverlayKind,
    label: String,
    strength_percent: u8,
) {
    if strength_percent == 0 {
        return;
    }
    entries.push(WarningOverlayEntryViewModel {
        kind,
        label,
        strength_percent,
    });
}

fn body_part_view_model(health_value: u16, label: &str) -> BodyPartViewModel {
    BodyPartViewModel {
        label: label.to_owned(),
        health_value,
    }
}

fn brush_shape_label<'a>(shape: BrushShape, strings: &'a HudStrings) -> &'a str {
    match shape {
        BrushShape::Point => &strings.build_brush_point,
        BrushShape::Line => &strings.build_brush_line,
        BrushShape::Plane => &strings.build_brush_plane,
        BrushShape::Box => &strings.build_brush_box,
        BrushShape::Sphere => &strings.build_brush_sphere,
        BrushShape::Cylinder => &strings.build_brush_cylinder,
    }
}

fn secondary_build_dimension(brush: BuildBrush) -> Option<u8> {
    match brush.shape {
        BrushShape::Point | BrushShape::Line | BrushShape::Plane | BrushShape::Sphere => None,
        BrushShape::Box | BrushShape::Cylinder => Some(brush.secondary),
    }
}

fn build_symmetry_label(symmetry: Option<MirrorPlane>, strings: &HudStrings) -> String {
    match symmetry {
        Some(MirrorPlane::X(axis)) => format!("X={axis}"),
        Some(MirrorPlane::Y(axis)) => format!("Y={axis}"),
        Some(MirrorPlane::Z(axis)) => format!("Z={axis}"),
        None => strings.build_symmetry_off.clone(),
    }
}

fn machine_status_label<'a>(status: MachineStatus, strings: &'a HudStrings) -> &'a str {
    match status {
        MachineStatus::Idle => &strings.machine_status_idle,
        MachineStatus::Working => &strings.machine_status_working,
        MachineStatus::Blocked => &strings.machine_status_blocked,
        MachineStatus::Unpowered => &strings.machine_status_unpowered,
    }
}

fn machine_buffer_entry_view_model(
    entry: crate::ingame::MachinePanelBufferEntrySnapshot,
) -> MachineBufferEntryViewModel {
    MachineBufferEntryViewModel {
        name: entry.name,
        count: entry.count,
        durability_percent: entry.durability_percent,
    }
}

fn logistics_kind_label<'a>(
    logistics: &crate::ingame::TargetLogisticsDiagnosticsSnapshot,
    strings: &'a HudStrings,
) -> &'a str {
    match logistics.kind_name {
        "belt" => &strings.probe_belt,
        "sorter" => &strings.probe_sorter,
        "container" => &strings.probe_container,
        "pipe" => &strings.probe_pipe,
        "pump" => &strings.probe_pump,
        "hopper" => &strings.probe_hopper,
        unexpected => panic!("unexpected logistics kind {unexpected}"),
    }
}

fn bool_label<'a>(value: bool, enabled: &'a str, disabled: &'a str) -> &'a str {
    if value { enabled } else { disabled }
}

fn direction_label(direction: Direction) -> &'static str {
    match direction {
        Direction::PosX => "+X",
        Direction::NegX => "-X",
        Direction::PosY => "+Y",
        Direction::NegY => "-Y",
        Direction::PosZ => "+Z",
        Direction::NegZ => "-Z",
    }
}

fn remaining_meter_strength(value: u16, threshold: u16) -> u8 {
    if value >= threshold {
        return 0;
    }
    (((threshold - value) * 100).div_ceil(threshold)) as u8
}

fn accumulated_meter_strength(value: u16, threshold: u16) -> u8 {
    if value < threshold {
        return 0;
    }
    (((value - threshold) * 100) / (SurvivalMeter::MAX - threshold).max(1)) as u8
}

fn cold_warning_strength(environment_temperature_kelvin: f32) -> u8 {
    const FREEZING_POINT_KELVIN: f32 = 273.15;
    const MAX_COLD_DELTA: f32 = 60.0;
    proportional_temperature_strength(
        FREEZING_POINT_KELVIN - environment_temperature_kelvin,
        MAX_COLD_DELTA,
    )
}

fn heat_warning_strength(environment_temperature_kelvin: f32) -> u8 {
    const HEAT_WARNING_KELVIN: f32 = 320.0;
    const MAX_HEAT_DELTA: f32 = 80.0;
    proportional_temperature_strength(
        environment_temperature_kelvin - HEAT_WARNING_KELVIN,
        MAX_HEAT_DELTA,
    )
}

fn proportional_temperature_strength(delta_kelvin: f32, max_delta: f32) -> u8 {
    if delta_kelvin <= 0.0 {
        return 0;
    }
    ((delta_kelvin.min(max_delta) / max_delta) * 100.0).ceil() as u8
}

fn next_hint_for_session(
    session: &InGameSession,
    localizer: &Localizer,
    gameplay: GameplaySettings,
) -> Option<String> {
    if !gameplay.hints_enabled {
        return None;
    }
    let hints = &localizer.strings().hints;
    match session.next_hint()?.as_str() {
        "lumberjack" => Some(hints.find_trees.clone()),
        "home_sweet_home" => Some(hints.build_shelter.clone()),
        "alchemist" => Some(hints.smelt_ingot.clone()),
        "automation_pioneer" => Some(hints.automate_line.clone()),
        "liftoff" => Some(hints.launch_ship.clone()),
        unexpected => panic!("missing hint mapping for achievement {unexpected}"),
    }
}

fn format_coordinates(position: WorldPos) -> String {
    let (chunk, local) = position.to_chunk_and_local();
    format!(
        "World ({}, {}, {})  Chunk ({}, {}, {})  Local ({}, {}, {})",
        position.x, position.y, position.z, chunk.x, chunk.y, chunk.z, local.x, local.y, local.z
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AchievementTreeEntryViewModel {
    pub id: AchievementId,
    pub name: String,
    pub description: String,
    pub depth: usize,
    pub hidden: bool,
    pub revealed: bool,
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
    pub fn from_progress(registry: &AchievementRegistry, progress: &PlayerAchievements) -> Self {
        let entries = registry
            .iter()
            .map(|achievement| AchievementTreeEntryViewModel {
                id: achievement.id.clone(),
                name: achievement_label(achievement, progress).to_owned(),
                description: achievement_description(achievement, progress).to_owned(),
                depth: achievement_depth(achievement, registry),
                hidden: achievement.hidden && !achievement_revealed(achievement, progress),
                revealed: achievement_revealed(achievement, progress),
                unlocked: progress.is_unlocked(&achievement.id),
                progress: progress.progress_of(&achievement.id, registry),
                target: achievement.criteria.target,
            })
            .collect();
        Self { entries }
    }
}

fn achievement_depth(achievement: &AchievementDef, registry: &AchievementRegistry) -> usize {
    let mut depth = 0;
    let mut current = achievement.parent.as_ref();
    while let Some(parent) = current {
        let parent_def = registry
            .get(parent)
            .expect("achievement parent missing from registry");
        depth += 1;
        current = parent_def.parent.as_ref();
    }
    depth
}

fn achievement_revealed(achievement: &AchievementDef, progress: &PlayerAchievements) -> bool {
    if !achievement.hidden || progress.is_unlocked(&achievement.id) {
        return true;
    }
    match &achievement.parent {
        Some(parent) => progress.is_unlocked(parent),
        None => true,
    }
}

fn achievement_label<'a>(
    achievement: &'a AchievementDef,
    progress: &PlayerAchievements,
) -> &'a str {
    if achievement_revealed(achievement, progress) {
        &achievement.name
    } else {
        "???"
    }
}

fn achievement_description<'a>(
    achievement: &'a AchievementDef,
    progress: &PlayerAchievements,
) -> &'a str {
    if achievement_revealed(achievement, progress) {
        &achievement.description
    } else {
        "???"
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AchievementMenuViewModel, Blueprint, BlueprintVoxel, BrushShape, BuildBrush, ChatCommand,
        ChatEntry, ChatMessageKind, ChatState, CompassViewModel, DebugOverlayViewModel,
        MirrorPlane,
    };
    use cosmos_compiled_assets as compiled_assets;
    use cosmos_core::achievement::{AchievementId, AchievementRegistry, PlayerAchievements};
    use cosmos_core::coord::{LocalPos, WorldPos};
    use cosmos_core::direction::Direction;

    use crate::camera::CameraState;
    use crate::game_mode::GameMode;
    use crate::i18n::{Language, Localizer};
    use crate::ingame::InGameSession;
    use cosmos_planet::{GameWorld, SpawnArea};

    #[test]
    fn line_brush_follows_facing_direction() {
        let positions =
            BuildBrush::line(3).affected_positions(WorldPos { x: 1, y: 2, z: 3 }, Direction::PosX);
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
        assert_eq!(
            state.parse_input("/mute lex"),
            Some(ChatCommand::Mute {
                player: "lex".into(),
            })
        );
        assert_eq!(
            state.parse_input("/unmute lex"),
            Some(ChatCommand::Unmute {
                player: "lex".into(),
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
    fn muted_players_are_filtered_from_chat_history() {
        let mut state = ChatState::new();
        assert!(state.mute("lex"));
        state.push(ChatEntry {
            sender: "lex".into(),
            content: "secret".into(),
            kind: ChatMessageKind::Player,
        });
        state.push(ChatEntry {
            sender: "system".into(),
            content: "joined".into(),
            kind: ChatMessageKind::PlayerJoined,
        });
        assert_eq!(state.history().len(), 1);
        assert_eq!(state.history()[0].sender, "system");
        assert!(state.unmute("lex"));
        assert!(!state.is_muted("lex"));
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
    fn chat_shortcuts_prime_whisper_and_toggle_mute_feedback() {
        let mut state = ChatState::new();

        state.begin_whisper("lex");
        assert!(state.is_open());
        assert_eq!(state.draft(), "/w lex ");

        assert!(state.toggle_mute_with_feedback("lex"));
        assert!(state.is_muted("lex"));
        assert_eq!(
            state.history().last().expect("mute feedback").content,
            "Muted lex"
        );

        assert!(!state.toggle_mute_with_feedback("lex"));
        assert!(!state.is_muted("lex"));
        assert_eq!(
            state.history().last().expect("unmute feedback").content,
            "Unmuted lex"
        );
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
        assert!(menu.entries.iter().any(|entry| {
            entry.id == AchievementId::new("home_sweet_home") && entry.revealed && entry.depth == 1
        }));
        assert!(menu.entries.iter().any(|entry| {
            entry.id == AchievementId::new("iron_age") && !entry.revealed && entry.name == "???"
        }));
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

    #[test]
    fn compass_view_tracks_heading_and_spawn_marker() {
        let session = session_for_hud();
        let localizer = Localizer::load(Language::English);
        let mut camera = CameraState::from_spawn(session.player_position());
        camera.turn(450.0, 0.0);

        let compass = CompassViewModel::from_session(&session, camera, &localizer.strings().hud);

        assert_eq!(compass.title, "Compass");
        assert_eq!(compass.cardinal, "E");
        assert_eq!(compass.heading_degrees, 90);
        assert_eq!(compass.markers.len(), 1);
        assert_eq!(compass.markers[0].label, "Spawn");
        assert_eq!(compass.markers[0].distance_voxels, 0);
    }

    #[test]
    fn debug_overlay_reports_runtime_snapshot() {
        let mut session = session_for_hud();
        let localizer = Localizer::load(Language::English);

        let debug =
            DebugOverlayViewModel::from_session(&mut session, 144, &localizer.strings().hud);

        assert_eq!(debug.title, "Debug");
        assert!(
            debug
                .lines
                .iter()
                .any(|line| line.contains("Planet: start"))
        );
        assert!(debug.lines.iter().any(|line| line.contains("Biome:")));
        assert!(debug.lines.iter().any(|line| line.contains("Light:")));
        assert!(debug.lines.iter().any(|line| line.contains("Temperature:")));
        assert!(debug.lines.iter().any(|line| line.contains("FPS: 144")));
        assert!(debug.lines.iter().any(|line| line.contains("Entities:")));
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
}
