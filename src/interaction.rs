use std::collections::BTreeSet;

use cosmos_core::achievement::{
    AchievementDef, AchievementId, AchievementRegistry, PlayerAchievements,
};
use cosmos_core::coord::{LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::identity::IdentityCode;
use cosmos_core::voxel::MaterialId;
use cosmos_engine::player_sim::{
    CORE_TEMP_SAFE_MAX_K, CORE_TEMP_SAFE_MIN_K, LETHAL_HYPERTHERMIA_K,
    RADIATION_LETHAL_THRESHOLD_SV, RADIATION_SICKNESS_THRESHOLD_SV, SEVERE_HYPOTHERMIA_K,
};
use cosmos_industry::MachineStatus;
use serde::{Deserialize, Serialize};

use crate::actors::PlayerBodyParts;
use crate::camera::CameraState;
use crate::game_mode::GameMode;
use crate::i18n::Localizer;
use crate::identity::FriendList;
use crate::ingame::{
    BuildToolState, DebugOverlaySnapshot, InGameSession, InteractionTarget, MachinePanelSnapshot,
    SurvivalStats, TargetActionPrompt, TargetActionPromptKind, TargetActionTrigger,
};
use crate::settings::GameplaySettings;

const BODY_TEMP_MIN_KELVIN: f32 = 304.15;
const BODY_TEMP_SPAN_KELVIN: f32 = 6.0;
const SEA_LEVEL_PRESSURE_PA: f32 = 101_325.0;

/// Hazard color band for survival HUD bars.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurvivalHazardBand {
    /// Nominal range (green).
    Safe,
    /// Moderate hazard (yellow).
    Warning,
    /// Critical hazard (red).
    Critical,
}

/// Converts a `0..=100` body-temperature meter into SI kelvins (`100 -> 310.15 K`).
#[must_use]
pub fn body_temperature_kelvin_from_meter(value: u16) -> f32 {
    (f32::from(value.min(100)) / 100.0).mul_add(BODY_TEMP_SPAN_KELVIN, BODY_TEMP_MIN_KELVIN)
}

/// Classifies body temperature in SI kelvins into green/yellow/red hazard bands
/// aligned with `specs/02-gameplay-and-progression.md` (`308.0..=312.0 K` safe core band).
#[must_use]
pub fn body_temperature_hazard_band(kelvin: f32) -> SurvivalHazardBand {
    if (CORE_TEMP_SAFE_MIN_K..=CORE_TEMP_SAFE_MAX_K).contains(&kelvin) {
        SurvivalHazardBand::Safe
    } else if (306.0..=314.0).contains(&kelvin) {
        SurvivalHazardBand::Warning
    } else {
        SurvivalHazardBand::Critical
    }
}

/// Formats body temperature with SI unit `K`.
#[must_use]
pub fn format_body_temperature_kelvin(kelvin: f32) -> String {
    format!("{kelvin:.1} K")
}

/// Converts a `0..=100` radiation meter into SI sieverts (`0..=1.00 Sv`).
#[must_use]
pub fn radiation_sieverts_from_meter(value: u16) -> f32 {
    f32::from(value.min(100)) / 100.0
}

/// Classifies accumulated radiation dose (Sv) into green/yellow/red hazard bands
/// (0 Sv is safe green; `>= 0.50 Sv` is critical red per spec 02).
#[must_use]
pub fn radiation_hazard_band(sieverts: f32) -> SurvivalHazardBand {
    if sieverts < 0.25 {
        SurvivalHazardBand::Safe
    } else if sieverts < 0.50 {
        SurvivalHazardBand::Warning
    } else {
        SurvivalHazardBand::Critical
    }
}

/// Formats accumulated radiation dose with SI unit `Sv`.
#[must_use]
pub fn format_radiation_sieverts(sieverts: f32) -> String {
    format!("{sieverts:.2} Sv")
}

/// Classifies standard remaining resource meters (`HP`, `Hunger`, `Oxygen`) using
/// the `50%` yellow / `25%` red thresholds from spec 09.
#[must_use]
pub const fn remaining_hazard_band(value: u16) -> SurvivalHazardBand {
    match value {
        0..=25 => SurvivalHazardBand::Critical,
        26..=50 => SurvivalHazardBand::Warning,
        _ => SurvivalHazardBand::Safe,
    }
}

/// Brush shapes for batch voxel placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrushShape {
    /// Single voxel.
    Point,
    /// Linear ray along facing direction.
    Line,
    /// Horizontal plane.
    Plane,
    /// Rectangular cuboid.
    Box,
    /// Filled sphere.
    Sphere,
    /// Vertical cylinder.
    Cylinder,
}

/// Active build-tool brush configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildBrush {
    /// Brush geometry kind.
    pub shape: BrushShape,
    /// Primary extent or radius.
    pub primary: u8,
    /// Secondary extent (depth/height for box/cylinder).
    pub secondary: u8,
}

impl BuildBrush {
    /// Single-voxel brush.
    #[must_use]
    pub const fn point() -> Self {
        Self {
            shape: BrushShape::Point,
            primary: 1,
            secondary: 1,
        }
    }

    /// Line brush of `length` voxels.
    #[must_use]
    pub const fn line(length: u8) -> Self {
        Self {
            shape: BrushShape::Line,
            primary: length,
            secondary: 1,
        }
    }

    /// Sphere brush of `radius` voxels.
    #[must_use]
    pub const fn sphere(radius: u8) -> Self {
        Self {
            shape: BrushShape::Sphere,
            primary: radius,
            secondary: radius,
        }
    }

    /// Cylinder brush of `radius` and `height`.
    #[must_use]
    pub const fn cylinder(radius: u8, height: u8) -> Self {
        Self {
            shape: BrushShape::Cylinder,
            primary: radius,
            secondary: height,
        }
    }

    /// Cuboid brush of `width` and `height`.
    #[must_use]
    pub const fn cuboid(width: u8, height: u8) -> Self {
        Self {
            shape: BrushShape::Box,
            primary: width,
            secondary: height,
        }
    }

    /// Expands this brush around `origin` facing `facing`.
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

/// Symmetry reflection plane for building tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirrorPlane {
    /// Mirror across `x = axis`.
    X(i64),
    /// Mirror across `y = axis`.
    Y(i64),
    /// Mirror across `z = axis`.
    Z(i64),
}

impl MirrorPlane {
    /// Mirrors `pos` across this plane.
    #[must_use]
    pub const fn mirror(self, pos: WorldPos) -> WorldPos {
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

/// Single voxel entry in a compact in-memory blueprint capture.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlueprintVoxel {
    /// Local coordinate inside the blueprint bounding box.
    pub local: LocalPos,
    /// World material ID.
    pub material: MaterialId,
}

/// In-memory captured blueprint region.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Blueprint {
    /// Bounding box dimensions `[x, y, z]`.
    pub size: [u8; 3],
    /// Non-vacuum captured voxels.
    pub voxels: Vec<BlueprintVoxel>,
}

impl Blueprint {
    /// Creates a new blueprint with positive extents.
    ///
    /// # Panics
    ///
    /// Panics if any extent in `size` is `0`.
    #[must_use]
    pub fn new(size: [u8; 3], voxels: Vec<BlueprintVoxel>) -> Self {
        assert!(
            size.into_iter().all(|extent| extent > 0),
            "blueprint extents must be positive"
        );
        Self { size, voxels }
    }
}

/// Chat entry category controlling styling and muting behavior.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatMessageKind {
    /// Standard player message.
    Player,
    /// Private whisper to `target`.
    Whisper {
        /// Recipient display name.
        target: String,
    },
    /// Local or server system message.
    System,
    /// Player join broadcast.
    PlayerJoined,
    /// Player leave broadcast.
    PlayerLeft,
    /// Player death notice.
    Death,
    /// Achievement unlock broadcast.
    AchievementUnlock,
}

/// Single line in the HUD chat log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatEntry {
    /// Sender display name or `"system"`.
    pub sender: String,
    /// Message text.
    pub content: String,
    /// Message category.
    pub kind: ChatMessageKind,
}

/// Parsed chat input command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatCommand {
    /// Broadcast global chat line.
    Say {
        /// Message body.
        content: String,
    },
    /// Send private whisper.
    Whisper {
        /// Target player name.
        player: String,
        /// Message body.
        content: String,
    },
    /// Client-side mute.
    Mute {
        /// Player name to mute.
        player: String,
    },
    /// Client-side unmute.
    Unmute {
        /// Player name to unmute.
        player: String,
    },
    /// Teleport command.
    Teleport {
        /// Target player.
        player: String,
        /// Destination world coordinates.
        position: WorldPos,
    },
    /// Give items command.
    Give {
        /// Recipient player.
        player: String,
        /// Item identifier.
        item_name: String,
        /// Stack quantity.
        count: u16,
    },
    /// Change game mode command.
    GameMode {
        /// Target player.
        player: String,
        /// New game mode.
        mode: GameMode,
    },
    /// Set world tick command.
    Time {
        /// World tick value.
        ticks: u64,
    },
    /// Malformed or unsupported command error.
    Invalid {
        /// Error explanation.
        message: String,
    },
}

/// Interactive chat input and message history buffer.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ChatState {
    open: bool,
    draft: String,
    history: Vec<ChatEntry>,
    muted_players: BTreeSet<String>,
}

impl ChatState {
    /// Creates an empty closed chat state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Opens the chat input box.
    pub const fn open(&mut self) {
        self.open = true;
    }

    /// Closes the chat input box.
    pub const fn close(&mut self) {
        self.open = false;
    }

    /// Returns `true` when the chat input box is focused/open.
    #[must_use]
    pub const fn is_open(&self) -> bool {
        self.open
    }

    /// Current unsent draft message.
    #[must_use]
    pub fn draft(&self) -> &str {
        &self.draft
    }

    /// Mutable access to the unsent draft message.
    pub const fn draft_mut(&mut self) -> &mut String {
        &mut self.draft
    }

    /// Appends text to the chat draft.
    pub fn push_text(&mut self, text: &str) {
        self.draft.push_str(text);
    }

    /// Removes the last character from the chat draft.
    pub fn backspace(&mut self) {
        let _ = self.draft.pop();
    }

    /// Clears the chat draft.
    pub fn clear_draft(&mut self) {
        self.draft.clear();
    }

    /// Opens chat pre-filled with `/w <player> `.
    ///
    /// # Panics
    ///
    /// Panics if `player` is empty after trimming whitespace.
    pub fn begin_whisper(&mut self, player: &str) {
        let player = player.trim();
        assert!(!player.is_empty(), "whisper target cannot be empty");
        self.open();
        self.draft.clear();
        self.draft.push_str("/w ");
        self.draft.push_str(player);
        self.draft.push(' ');
    }

    /// Appends `entry` unless its sender is muted.
    pub fn push(&mut self, entry: ChatEntry) {
        if self.is_message_muted(&entry) {
            return;
        }
        self.history.push(entry);
    }

    /// Appends a system notification line.
    pub fn push_system_message(&mut self, content: impl Into<String>) {
        self.push(ChatEntry {
            sender: "system".to_owned(),
            content: content.into(),
            kind: ChatMessageKind::System,
        });
    }

    /// Returns all visible chat entries.
    #[must_use]
    pub fn history(&self) -> &[ChatEntry] {
        &self.history
    }

    /// Returns `true` if `player` is muted locally.
    #[must_use]
    pub fn is_muted(&self, player: &str) -> bool {
        self.muted_players.contains(player)
    }

    /// Mutes `player` locally.
    pub fn mute(&mut self, player: impl Into<String>) -> bool {
        self.muted_players.insert(player.into())
    }

    /// Unmutes `player` locally.
    pub fn unmute(&mut self, player: &str) -> bool {
        self.muted_players.remove(player)
    }

    /// Toggles mute status for `player` and logs English fallback feedback.
    pub fn toggle_mute_with_feedback(&mut self, player: &str) -> bool {
        self.toggle_mute_with_localized_feedback(
            player,
            &Localizer::load(crate::i18n::Language::English),
        )
    }

    /// Toggles mute status for `player` and pushes a localized system notice.
    ///
    /// # Panics
    ///
    /// Panics if `player` is empty after trimming whitespace.
    pub fn toggle_mute_with_localized_feedback(
        &mut self,
        player: &str,
        localizer: &Localizer,
    ) -> bool {
        let player = player.trim();
        assert!(!player.is_empty(), "mute target cannot be empty");
        if self.unmute(player) {
            self.push_system_message(localizer.format("hud.unmuted_player", &[("player", player)]));
            return false;
        }
        assert!(
            self.mute(player.to_owned()),
            "mute toggle should insert player"
        );
        self.push_system_message(localizer.format("hud.muted_player", &[("player", player)]));
        true
    }

    /// Parses and clears the current draft if non-empty.
    pub fn take_submission(&mut self) -> Option<ChatCommand> {
        let command = self.parse_input(&self.draft);
        if command.is_some() {
            self.clear_draft();
        }
        command
    }

    /// Parses chat text or slash command into a [`ChatCommand`].
    #[must_use]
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

/// View model for an achievement unlock toast popup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AchievementToastViewModel {
    /// Achievement title.
    pub title: String,
    /// Achievement description.
    pub description: String,
}

/// View model for one quickbar slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuickbarSlotViewModel {
    /// 0-based slot index.
    pub index: usize,
    /// Internal item key (`"stone_pickaxe"`, `"empty"`, etc.).
    pub item_id: String,
    /// Localized item display label.
    pub label: String,
    /// Stack count.
    pub count: u16,
    /// Remaining tool durability percentage, if durable.
    pub durability_percent: Option<u8>,
    /// Whether this slot is currently selected.
    pub selected: bool,
}

/// View model for the targeted block/machine interaction prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetViewModel {
    /// Localized targeted material/entity title.
    pub title: String,
    /// Optional subtitle.
    pub subtitle: Option<String>,
    /// Left-click action prompt.
    pub left_click_hint: Option<String>,
    /// Right-click action prompt.
    pub right_click_hint: Option<String>,
    /// Whether the target reticle hit a valid voxel.
    pub visible: bool,
}

/// Category of marker rendered along the top compass strip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompassMarkerKind {
    /// World spawn location.
    Spawn,
    /// Player bed / respawn point.
    Bed,
    /// Temporary last death marker.
    Death,
    /// User-defined custom waypoint.
    Custom,
    /// Distant planet visible along the gaze direction.
    Planet,
}

/// Waypoint definition consumed by [`CompassViewModel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompassWaypoint {
    /// Waypoint category.
    pub kind: CompassMarkerKind,
    /// Display label.
    pub label: String,
    /// World coordinates.
    pub position: WorldPos,
}

/// Single rendered marker in the top compass strip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompassMarkerViewModel {
    /// Marker category.
    pub kind: CompassMarkerKind,
    /// Localized marker label.
    pub label: String,
    /// Euclidean distance from the player in metres/voxels.
    pub distance_voxels: u32,
    /// Optional azimuth bearing in degrees (`0..360`).
    pub bearing_degrees: Option<u16>,
}

/// Top compass strip view model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompassViewModel {
    /// Compass heading title.
    pub title: String,
    /// Localized cardinal direction (`N`/`E`/`S`/`W`).
    pub cardinal: String,
    /// Heading angle in degrees (`0..360`).
    pub heading_degrees: u16,
    /// Planet name when looking at a planet in space/sky.
    pub looking_at_planet: Option<String>,
    /// Visible waypoint/planet markers.
    pub markers: Vec<CompassMarkerViewModel>,
}

/// F3 debug overlay view model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugOverlayViewModel {
    /// Localized overlay heading.
    pub title: String,
    /// Formatted telemetry lines (position, biome, light, temperature, pressure, FPS, entities).
    pub lines: Vec<String>,
}

/// Screen-edge vignette warning category.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarningOverlayKind {
    /// Low health pulse.
    LowHealth,
    /// Hypothermia freeze vignette.
    Freezing,
    /// Hyperthermia heat vignette.
    Overheating,
    /// Low oxygen darkening vignette.
    LowOxygen,
    /// Radiation alert green haze.
    Radiation,
}

/// Single active critical state warning entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarningOverlayEntryViewModel {
    /// Warning kind.
    pub kind: WarningOverlayKind,
    /// Localized warning text.
    pub label: String,
    /// Optional formatted SI telemetry reading displayed alongside the banner label (e.g. `307.4 K`).
    pub detail: Option<String>,
    /// Severity in `1..=100`.
    pub strength_percent: u8,
    /// Whether this warning is severe enough to surface a top-center status pill in addition to
    /// the screen-edge visual effect.
    pub show_banner: bool,
}

/// Combined critical survival state vignettes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WarningOverlayViewModel {
    /// Active warnings.
    pub entries: Vec<WarningOverlayEntryViewModel>,
}

/// Single limb/region health entry for the body silhouette.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BodyPartViewModel {
    /// Localized body part name.
    pub label: String,
    /// Remaining health `0..=100`.
    pub health_value: u16,
}

/// Six-part player body health silhouette.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BodySilhouetteViewModel {
    /// Head.
    pub head: BodyPartViewModel,
    /// Torso.
    pub torso: BodyPartViewModel,
    /// Left arm.
    pub left_arm: BodyPartViewModel,
    /// Right arm.
    pub right_arm: BodyPartViewModel,
    /// Left leg.
    pub left_leg: BodyPartViewModel,
    /// Right leg.
    pub right_leg: BodyPartViewModel,
}

/// Machine recipe option entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineRecipeOptionViewModel {
    /// Recipe ID.
    pub id: u16,
    /// Localized recipe name.
    pub name: String,
}

/// Machine inventory buffer slot view model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineBufferEntryViewModel {
    /// Item name.
    pub name: String,
    /// Item count.
    pub count: u16,
    /// Optional durability percentage.
    pub durability_percent: Option<u8>,
}

/// Interactive machine GUI view model.
#[derive(Debug, Clone, PartialEq)]
pub struct MachinePanelViewModel {
    /// Panel title with coordinates.
    pub title: String,
    /// Recipe label.
    pub recipe_label: String,
    /// No-recipe label.
    pub no_recipe_label: String,
    /// Active recipe ID.
    pub selected_recipe_id: Option<u16>,
    /// Active recipe display name.
    pub selected_recipe_name: String,
    /// Available recipes.
    pub recipes: Vec<MachineRecipeOptionViewModel>,
    /// Status field label.
    pub status_label: String,
    /// Localized status value.
    pub status_value: String,
    /// Progress field label.
    pub progress_label: String,
    /// Progress percentage.
    pub progress_percent: u8,
    /// Power field label.
    pub power_label: String,
    /// Power satisfaction percentage.
    pub power_percent: u8,
    /// Connected power grid supply in SI watts (`W`).
    pub grid_supply_watts: f32,
    /// Connected power grid demand in SI watts (`W`).
    pub grid_demand_watts: f32,
    /// Connected power grid satisfaction fraction (`0.0..=1.0`).
    pub grid_satisfaction: f32,
    /// Temperature field label.
    pub temperature_label: String,
    /// Machine temperature in kelvins.
    pub temperature_kelvin: u16,
    /// Input buffer heading.
    pub input_label: String,
    /// Output buffer heading.
    pub output_label: String,
    /// Empty buffer label.
    pub empty_label: String,
    /// Input buffer items.
    pub input_buffer: Vec<MachineBufferEntryViewModel>,
    /// Output buffer items.
    pub output_buffer: Vec<MachineBufferEntryViewModel>,
    /// Insert-selected button label.
    pub insert_selected_label: String,
    /// Extract-output button label.
    pub extract_output_label: String,
    /// Currently selected hotbar item label.
    pub selected_item_name: String,
    /// Whether inserting selected item is enabled.
    pub can_insert_selected: bool,
    /// Whether extracting output is enabled.
    pub can_extract_output: bool,
}

/// Signal probe diagnostics view model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetDiagnosticsViewModel {
    /// Probe heading.
    pub title: String,
    /// Diagnostic chips.
    pub lines: Vec<String>,
}

/// World-space signal strength badge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignalOverlayEntry {
    /// Signal voxel position.
    pub pos: WorldPos,
    /// Signal channel `0..=15`.
    pub channel: u8,
    /// Signal strength `0..=15`.
    pub strength: u8,
}

/// World-space power supply/demand badge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PowerOverlayEntry {
    /// Machine/wire voxel position.
    pub pos: WorldPos,
    /// Supplied power in milliwatts.
    pub supply_mw: u32,
    /// Demanded power in milliwatts.
    pub demand_mw: u32,
    /// Whether demand is satisfied.
    pub powered: bool,
}

/// World-space logistics flow indicator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogisticsOverlayEntry {
    /// Belt/pipe/sorter position.
    pub pos: WorldPos,
    /// Flow direction, if directional.
    pub direction: Option<Direction>,
    /// Localized kind label.
    pub kind_label: String,
}

/// Combined world-space diagnostic overlays projected onto the HUD.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WorldOverlaysViewModel {
    /// Whether signal/power/logistics world overlays are enabled (probe held).
    pub show_overlays: bool,
    /// Signal-strength overlay badges.
    pub signal_nodes: Vec<SignalOverlayEntry>,
    /// Power-network overlay badges.
    pub power_nodes: Vec<PowerOverlayEntry>,
    /// Logistics flow arrows.
    pub logistics_nodes: Vec<LogisticsOverlayEntry>,
}

/// Build-tools panel view model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildToolViewModel {
    /// Panel title.
    pub title: String,
    /// Brush label.
    pub brush_label: String,
    /// Active brush label.
    pub brush_value: String,
    /// Point option label.
    pub point_label: String,
    /// Line option label.
    pub line_label: String,
    /// Plane option label.
    pub plane_label: String,
    /// Box option label.
    pub box_label: String,
    /// Sphere option label.
    pub sphere_label: String,
    /// Cylinder option label.
    pub cylinder_label: String,
    /// Primary dimension label.
    pub primary_label: String,
    /// Primary dimension value.
    pub primary_value: u8,
    /// Secondary dimension label.
    pub secondary_label: String,
    /// Secondary dimension value.
    pub secondary_value: Option<u8>,
    /// Symmetry label.
    pub symmetry_label: String,
    /// Symmetry off button label.
    pub symmetry_off_label: String,
    /// Symmetry display value.
    pub symmetry_value: String,
}

/// Full survival HUD view model.
#[derive(Debug, Clone, PartialEq)]
pub struct SurvivalHudViewModel {
    /// Active session game mode (Creative hides survival vitals and hazards).
    pub game_mode: GameMode,
    /// Top compass strip.
    pub compass: CompassViewModel,
    /// Body part health silhouette.
    pub body_silhouette: BodySilhouetteViewModel,
    /// Health label.
    pub health_label: String,
    /// Health value (`0..=100`).
    pub health_value: u16,
    /// Health display string.
    pub health_display: String,
    /// Health hazard band.
    pub health_band: SurvivalHazardBand,
    /// Hunger label.
    pub hunger_label: String,
    /// Hunger value (`0..=100`).
    pub hunger_value: u16,
    /// Hunger display string.
    pub hunger_display: String,
    /// Hunger hazard band.
    pub hunger_band: SurvivalHazardBand,
    /// Oxygen label.
    pub oxygen_label: String,
    /// Oxygen value (`0..=100`).
    pub oxygen_value: u16,
    /// Oxygen display string.
    pub oxygen_display: String,
    /// Oxygen hazard band.
    pub oxygen_band: SurvivalHazardBand,
    /// Body temperature label.
    pub body_temperature_label: String,
    /// Body temperature raw meter value (`0..=100`).
    pub body_temperature_value: u16,
    /// Body temperature in SI kelvins.
    pub body_temperature_kelvin: f32,
    /// Body temperature formatted with `K`.
    pub body_temperature_display: String,
    /// Body temperature hazard band.
    pub body_temperature_band: SurvivalHazardBand,
    /// Radiation label.
    pub radiation_label: String,
    /// Radiation raw meter value (`0..=100`).
    pub radiation_value: u16,
    /// Accumulated radiation dose in SI sieverts.
    pub radiation_sieverts: f32,
    /// Radiation formatted with `Sv`.
    pub radiation_display: String,
    /// Radiation hazard band (low is safe green; high is critical red).
    pub radiation_band: SurvivalHazardBand,
    /// Quickbar heading.
    pub quickbar_label: String,
    /// Selected label.
    pub selected_label: String,
    /// Localized selected item name.
    pub selected_item_name: String,
    /// Nine quickbar slots.
    pub quickbar: Vec<QuickbarSlotViewModel>,
    /// Build tool view model.
    pub build_tools: BuildToolViewModel,
    /// Crosshair target view model.
    pub target: TargetViewModel,
    /// Signal probe diagnostics view model.
    pub target_diagnostics: Option<TargetDiagnosticsViewModel>,
    /// World-space signal/power/logistics diagnostic overlays.
    pub world_overlays: WorldOverlaysViewModel,
    /// Hint badge prefix.
    pub next_hint_label: String,
    /// Active contextual hint text.
    pub next_hint: Option<String>,
    /// Formatted coordinates line.
    pub coordinates: Option<String>,
    /// Multiplayer roster.
    pub player_roster: PlayerRosterViewModel,
    /// Chat shortcut hint.
    pub chat_hint: String,
    /// Whisper menu action label.
    pub chat_action_whisper: String,
    /// Mute menu action label.
    pub chat_action_mute: String,
    /// Unmute menu action label.
    pub chat_action_unmute: String,
    /// Achievements panel heading.
    pub achievement_title: String,
    /// Active achievement toasts.
    pub toasts: Vec<AchievementToastViewModel>,
    /// Edge warning vignettes.
    pub warning_overlay: WarningOverlayViewModel,
}

/// Multiplayer roster view model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlayerRosterViewModel {
    /// Localized roster heading.
    pub title: String,
    /// Sorted player entries.
    pub players: Vec<PlayerRosterEntryViewModel>,
}

/// Single entry in the multiplayer roster.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlayerRosterEntryViewModel {
    /// Numeric player ID.
    pub player_id: u64,
    /// Player display name.
    pub display_name: String,
    /// Whether this entry is the local client.
    pub is_self: bool,
    /// Whether this entry matches a saved friend code.
    pub is_friend: bool,
}

impl AchievementToastViewModel {
    /// Builds a toast using English fallback definition strings.
    #[must_use]
    pub fn from_definition(def: &AchievementDef) -> Self {
        Self {
            title: def.name.clone(),
            description: def.description.clone(),
        }
    }

    /// Builds a localized achievement toast using `achievement.<id>.{name,description}`.
    #[must_use]
    pub fn from_localized_definition(def: &AchievementDef, localizer: &Localizer) -> Self {
        let name_key = format!("achievement.{}.name", def.id.as_str());
        let desc_key = format!("achievement.{}.description", def.id.as_str());
        let title = localizer
            .get_optional(&name_key)
            .unwrap_or(&def.name)
            .to_owned();
        let description = localizer
            .get_optional(&desc_key)
            .unwrap_or(&def.description)
            .to_owned();
        Self { title, description }
    }
}

impl TargetViewModel {
    /// Builds the target interaction prompt view model.
    #[must_use]
    pub fn from_target(
        target: Option<InteractionTarget>,
        session: &InGameSession,
        localizer: &Localizer,
    ) -> Self {
        let Some(target) = target.filter(|target| target.material != 0) else {
            return Self {
                title: localizer.get("hud.target").to_owned(),
                subtitle: None,
                left_click_hint: None,
                right_click_hint: None,
                visible: false,
            };
        };
        let raw_name = session
            .materials()
            .name_of(target.material)
            .unwrap_or("unknown");
        let material_key = format!("material.{raw_name}");
        let material_name = localizer.get_optional(&material_key).unwrap_or(raw_name);
        let prompts = session.target_action_prompts(target);
        Self {
            title: material_name.to_owned(),
            subtitle: None,
            left_click_hint: prompt_text(&prompts, TargetActionTrigger::LeftMouse, localizer),
            right_click_hint: prompt_text(&prompts, TargetActionTrigger::RightMouse, localizer),
            visible: true,
        }
    }
}

fn prompt_text(
    prompts: &[TargetActionPrompt],
    trigger: TargetActionTrigger,
    localizer: &Localizer,
) -> Option<String> {
    prompts
        .iter()
        .find(|prompt| prompt.trigger == trigger)
        .map(|prompt| prompt_kind_label(prompt.kind, localizer).to_owned())
}

fn prompt_kind_label(kind: TargetActionPromptKind, localizer: &Localizer) -> &str {
    match kind {
        TargetActionPromptKind::Break => localizer.get("hud.action_break"),
        TargetActionPromptKind::HoldToMine => localizer.get("hud.action_hold_to_mine"),
        TargetActionPromptKind::StrongerTool => localizer.get("hud.action_stronger_tool"),
        TargetActionPromptKind::Harvest => localizer.get("hud.action_harvest"),
        TargetActionPromptKind::Place => localizer.get("hud.action_place"),
        TargetActionPromptKind::Open => localizer.get("hud.action_open"),
        TargetActionPromptKind::Program => localizer.get("hud.action_program"),
        TargetActionPromptKind::InstallChip => localizer.get("hud.action_install_chip"),
        TargetActionPromptKind::ToggleMode => localizer.get("hud.action_toggle_mode"),
        TargetActionPromptKind::Craft => localizer
            .get_optional("hud.action_craft")
            .unwrap_or("Craft"),
        TargetActionPromptKind::Board => localizer
            .get_optional("hud.action_board")
            .unwrap_or("Board"),
        TargetActionPromptKind::Eat => localizer.get_optional("hud.action_eat").unwrap_or("Eat"),
        TargetActionPromptKind::Use => localizer.get_optional("hud.action_use").unwrap_or("Use"),
    }
}

impl CompassViewModel {
    /// Builds the default compass view model from `session` (including the
    /// spawn waypoint and any planet in the player's look cone).
    #[must_use]
    pub fn from_session(
        session: &InGameSession,
        camera: CameraState,
        localizer: &Localizer,
    ) -> Self {
        let mut waypoints = Vec::new();
        if let Some(spawn) = session.active_planet().spawn_point {
            waypoints.push(CompassWaypoint {
                kind: CompassMarkerKind::Spawn,
                label: localizer.get("hud.waypoint_spawn").to_owned(),
                position: spawn,
            });
        }
        let looking_at_planet = find_looked_at_planet(session, camera, localizer);
        Self::with_waypoints(session, camera, &waypoints, looking_at_planet, localizer)
    }

    /// Builds a [`CompassViewModel`] with explicit `waypoints` (spawn, bed,
    /// death, custom) and optional looked-at `planet` indicator.
    ///
    /// # Panics
    ///
    /// Panics if `camera.facing_direction()` returns a vertical direction.
    #[must_use]
    pub fn with_waypoints(
        session: &InGameSession,
        camera: CameraState,
        waypoints: &[CompassWaypoint],
        looking_at_planet: Option<String>,
        localizer: &Localizer,
    ) -> Self {
        let cardinal = match camera.facing_direction() {
            Direction::NegZ => localizer.get("hud.north").to_owned(),
            Direction::PosX => localizer.get("hud.east").to_owned(),
            Direction::PosZ => localizer.get("hud.south").to_owned(),
            Direction::NegX => localizer.get("hud.west").to_owned(),
            direction => panic!("unexpected non-cardinal camera direction {direction:?}"),
        };
        let player_pos = session.player_position();
        let markers = waypoints
            .iter()
            .map(|wp| CompassMarkerViewModel {
                kind: wp.kind,
                label: wp.label.clone(),
                distance_voxels: distance_between(player_pos, wp.position),
                bearing_degrees: horizontal_bearing_degrees(camera, wp.position),
            })
            .collect();
        Self {
            title: localizer.get("hud.compass").to_owned(),
            cardinal,
            heading_degrees: camera.heading_degrees(),
            looking_at_planet,
            markers,
        }
    }
}

#[expect(clippy::cast_precision_loss)]
const fn i64_to_f32(value: i64) -> f32 {
    value as f32
}

fn find_looked_at_planet(
    session: &InGameSession,
    camera: CameraState,
    localizer: &Localizer,
) -> Option<String> {
    if session.target().is_some() {
        return None;
    }
    let active_name = &session.active_planet().name;
    let (_, _, look_dir) = camera.view_axes();
    if look_dir.dot(camera.frame * glam::Vec3::Y) < -0.05 {
        return None;
    }
    let mut best: Option<(f32, &str)> = None;
    for planet in session.planets().iter() {
        if &planet.name == active_name {
            continue;
        }
        let to_planet = camera.relative_to_eye(planet.center, glam::Vec3::ZERO);
        let dist = to_planet.length();
        if dist < 1.0 {
            continue;
        }
        let cos_angle = look_dir.dot(to_planet / dist);
        // Angular cone covering the planet's apparent angular radius (plus 6 deg tolerance).
        let min_cos = ((i64_to_f32(planet.radius) / dist).atan() + 6.0_f32.to_radians()).cos();
        if cos_angle >= min_cos && best.is_none_or(|(best_cos, _)| cos_angle > best_cos) {
            best = Some((cos_angle, &planet.name));
        }
    }

    best.map(|(_, name)| {
        let key = format!("planet.{name}");
        let planet_label = localizer.get_optional(&key).unwrap_or(name);
        localizer.format("hud.planet_looking_at", &[("planet", planet_label)])
    })
}

fn horizontal_bearing_degrees(camera: CameraState, to: WorldPos) -> Option<u16> {
    let offset =
        cosmos_engine::player_sim::relative_position_m(to, glam::Vec3::ZERO, camera.position);
    let tangent = camera.frame.conjugate() * offset.as_vec3();
    let (dx, dz) = (tangent.x, tangent.z);
    if dx.abs() < 0.5 && dz.abs() < 0.5 {
        return None;
    }
    // Heading 0° = -Z (North), 90° = +X (East).
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let angle = dx.atan2(-dz).to_degrees().rem_euclid(360.0).round() as u16;
    Some(angle % 360)
}

impl DebugOverlayViewModel {
    /// Builds the F3 debug overlay view model, estimating barometric surface
    /// pressure from the active planet's atmosphere.
    #[must_use]
    pub fn from_session(session: &mut InGameSession, fps: u16, localizer: &Localizer) -> Self {
        let pressure_pa = estimate_atmospheric_pressure_pa(session);
        Self::from_session_with_pressure(session, fps, pressure_pa, localizer)
    }

    /// Builds the F3 debug overlay view model with an explicit SI pressure in pascals.
    #[must_use]
    pub fn from_session_with_pressure(
        session: &mut InGameSession,
        fps: u16,
        pressure_pa: f32,
        localizer: &Localizer,
    ) -> Self {
        let DebugOverlaySnapshot {
            player_position,
            biome_name,
            light_level,
            temperature_kelvin,
            entity_count,
        } = session.debug_overlay_snapshot();
        let (chunk, local) = player_position.to_chunk_and_local();
        let planet_name = &session.active_planet().name;
        let planet_key = format!("planet.{planet_name}");
        let planet_label = localizer.get_optional(&planet_key).unwrap_or(planet_name);
        let biome_key = format!("biome.{biome_name}");
        let biome_label = localizer.get_optional(&biome_key).unwrap_or(&biome_name);
        let kilopascals = pressure_pa / 1000.0;
        Self {
            title: localizer.get("hud.debug").to_owned(),
            lines: vec![
                format!("{}: {}", localizer.get("hud.planet"), planet_label),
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
                format!("{}: {}", localizer.get("hud.biome"), biome_label),
                format!(
                    "{}: {:.0}%",
                    localizer.get("hud.light"),
                    light_level * 100.0
                ),
                format!(
                    "{}: {:.1} {}",
                    localizer.get("hud.temperature"),
                    temperature_kelvin,
                    localizer.get("hud.kelvin_unit")
                ),
                format!(
                    "{}: {:.1} {}",
                    localizer.get("hud.pressure"),
                    kilopascals,
                    localizer.get("hud.kilopascal_unit")
                ),
                format!("{}: {}", localizer.get("hud.fps"), fps),
                format!("{}: {}", localizer.get("hud.entities"), entity_count),
            ],
        }
    }
}

fn estimate_atmospheric_pressure_pa(session: &InGameSession) -> f32 {
    let planet = session.active_planet();
    if !planet.has_atmosphere {
        return 0.0;
    }
    let pos = session.player_position();
    let dx = i64_to_f32(pos.x - planet.center.x);
    let dy = i64_to_f32(pos.y - planet.center.y);
    let dz = i64_to_f32(pos.z - planet.center.z);
    let radial = dz.mul_add(dz, dy.mul_add(dy, dx * dx)).sqrt();
    let altitude = (radial - i64_to_f32(planet.radius)).max(0.0);
    let scale_height = (i64_to_f32(planet.atmosphere_height) * 0.1).max(800.0);
    SEA_LEVEL_PRESSURE_PA * (-altitude / scale_height).exp()
}

impl WarningOverlayViewModel {
    /// Evaluates screen-edge critical state vignettes from survival meters and ambient temperature.
    #[must_use]
    pub fn from_state(
        stats: SurvivalStats,
        environment_temperature_kelvin: f32,
        localizer: &Localizer,
    ) -> Self {
        Self::from_si_state(
            stats,
            body_temperature_kelvin_from_meter(stats.body_temperature.value()),
            radiation_sieverts_from_meter(stats.radiation.value()),
            environment_temperature_kelvin,
            localizer,
        )
    }

    /// Evaluates screen-edge critical state vignettes using exact SI core body temperature (`K`),
    /// radiation dose (`Sv`), and local ambient temperature (`K`).
    #[must_use]
    pub fn from_si_state(
        stats: SurvivalStats,
        body_temperature_kelvin: f32,
        radiation_sieverts: f32,
        environment_temperature_kelvin: f32,
        localizer: &Localizer,
    ) -> Self {
        let mut entries = Vec::new();
        push_warning(
            &mut entries,
            WarningOverlayKind::LowHealth,
            localizer.get("hud.warning_low_health").to_owned(),
            None,
            remaining_meter_strength(stats.health.value(), 25),
            true,
        );
        push_warning(
            &mut entries,
            WarningOverlayKind::LowOxygen,
            localizer.get("hud.warning_low_oxygen").to_owned(),
            None,
            remaining_meter_strength(stats.oxygen.value(), 25),
            true,
        );
        push_warning(
            &mut entries,
            WarningOverlayKind::Radiation,
            localizer.get("hud.warning_radiation").to_owned(),
            Some(format_radiation_sieverts(radiation_sieverts)),
            radiation_warning_strength(radiation_sieverts),
            true,
        );
        let cold_strength =
            cold_warning_strength(body_temperature_kelvin, environment_temperature_kelvin);
        push_warning(
            &mut entries,
            WarningOverlayKind::Freezing,
            localizer.get("hud.warning_freezing").to_owned(),
            Some(format_body_temperature_kelvin(body_temperature_kelvin)),
            cold_strength,
            body_temperature_kelvin < CORE_TEMP_SAFE_MIN_K,
        );
        let heat_strength =
            heat_warning_strength(body_temperature_kelvin, environment_temperature_kelvin);
        push_warning(
            &mut entries,
            WarningOverlayKind::Overheating,
            localizer.get("hud.warning_overheating").to_owned(),
            Some(format_body_temperature_kelvin(body_temperature_kelvin)),
            heat_strength,
            body_temperature_kelvin > CORE_TEMP_SAFE_MAX_K,
        );
        Self { entries }
    }
}

impl BodySilhouetteViewModel {
    /// Builds the 6-region body health silhouette view model.
    #[must_use]
    pub fn from_parts(parts: PlayerBodyParts, localizer: &Localizer) -> Self {
        Self {
            head: body_part_view_model(parts.head.health, localizer.get("hud.head")),
            torso: body_part_view_model(parts.torso.health, localizer.get("hud.torso")),
            left_arm: body_part_view_model(parts.left_arm.health, localizer.get("hud.left_arm")),
            right_arm: body_part_view_model(parts.right_arm.health, localizer.get("hud.right_arm")),
            left_leg: body_part_view_model(parts.left_leg.health, localizer.get("hud.left_leg")),
            right_leg: body_part_view_model(parts.right_leg.health, localizer.get("hud.right_leg")),
        }
    }
}

impl MachinePanelViewModel {
    /// Builds the machine popup panel view model when a machine panel is open.
    #[must_use]
    pub fn from_session(session: &mut InGameSession, localizer: &Localizer) -> Option<Self> {
        let MachinePanelSnapshot {
            pos,
            machine_name,
            status,
            recipe,
            recipes,
            progress_percent,
            power_percent,
            grid_supply_watts,
            grid_demand_watts,
            grid_satisfaction,
            temperature_kelvin,
            input_buffer,
            output_buffer,
            selected_item_name,
            can_insert_selected,
            can_extract_output,
        } = session.machine_panel_snapshot()?;
        let localized_machine = localizer
            .get_optional(&format!("machine.{machine_name}"))
            .unwrap_or(&machine_name);
        let localized_selected = localizer
            .get_optional(&format!("item.{selected_item_name}"))
            .unwrap_or(&selected_item_name)
            .to_owned();
        let no_recipe_label = localizer.get("hud.machine_no_recipe").to_owned();
        let localized_recipes = recipes
            .into_iter()
            .map(|entry| MachineRecipeOptionViewModel {
                id: entry.id,
                name: localizer
                    .get_optional(&format!("recipe.{}", entry.name))
                    .unwrap_or(&entry.name)
                    .to_owned(),
            })
            .collect::<Vec<_>>();
        let selected_recipe_name = recipe
            .and_then(|selected_id| {
                localized_recipes
                    .iter()
                    .find(|entry| entry.id == selected_id)
                    .map(|entry| entry.name.clone())
            })
            .unwrap_or_else(|| no_recipe_label.clone());
        Some(Self {
            title: format!("{localized_machine} ({}, {}, {})", pos.x, pos.y, pos.z),
            recipe_label: localizer.get("hud.machine_recipe").to_owned(),
            no_recipe_label,
            selected_recipe_id: recipe,
            selected_recipe_name,
            recipes: localized_recipes,
            status_label: localizer.get("hud.machine_status").to_owned(),
            status_value: machine_status_label(status, localizer).to_owned(),
            progress_label: localizer.get("hud.machine_progress").to_owned(),
            progress_percent,
            power_label: localizer.get("hud.machine_power").to_owned(),
            power_percent,
            grid_supply_watts,
            grid_demand_watts,
            grid_satisfaction,
            temperature_label: localizer.get("hud.machine_temperature").to_owned(),
            temperature_kelvin,
            input_label: localizer.get("hud.machine_input").to_owned(),
            output_label: localizer.get("hud.machine_output").to_owned(),
            empty_label: localizer.get("hud.machine_empty").to_owned(),
            input_buffer: input_buffer
                .into_iter()
                .map(|entry| machine_buffer_entry_view_model(entry, localizer))
                .collect(),
            output_buffer: output_buffer
                .into_iter()
                .map(|entry| machine_buffer_entry_view_model(entry, localizer))
                .collect(),
            insert_selected_label: localizer.get("hud.machine_insert_selected").to_owned(),
            extract_output_label: localizer.get("hud.machine_extract_output").to_owned(),
            selected_item_name: localized_selected,
            can_insert_selected,
            can_extract_output,
        })
    }
}

impl TargetDiagnosticsViewModel {
    /// Builds target diagnostics when the signal probe is held.
    #[must_use]
    pub fn from_session(session: &InGameSession, localizer: &Localizer) -> Option<Self> {
        let snapshot = session.target_diagnostics_snapshot()?;
        let mut lines = Vec::new();
        if let Some(signal) = snapshot.signal {
            lines.push(format!(
                "{} {}",
                localizer.get("hud.probe_channel"),
                signal.channel
            ));
            lines.push(format!(
                "{} {}/15",
                localizer.get("hud.probe_signal"),
                signal.strength
            ));
        }
        if let Some(machine) = snapshot.machine {
            push_machine_diagnostics(&mut lines, &machine, localizer);
        }
        if let Some(logistics) = snapshot.logistics {
            push_logistics_diagnostics(&mut lines, &logistics, localizer);
        }
        Some(Self {
            title: localizer.get("hud.probe_title").to_owned(),
            lines,
        })
    }
}

fn push_machine_diagnostics(
    lines: &mut Vec<String>,
    machine: &crate::ingame::TargetMachineDiagnosticsSnapshot,
    localizer: &Localizer,
) {
    lines.push(format!(
        "{} {}",
        localizer.get("hud.probe_machine"),
        machine_status_label(machine.status, localizer),
    ));
    lines.push(format!(
        "{} {}%",
        localizer.get("hud.machine_progress"),
        machine.progress_percent
    ));
    lines.push(format!(
        "{} {}%",
        localizer.get("hud.machine_power"),
        machine.power_percent
    ));
    lines.push(format!(
        "{} {}/{} mW",
        localizer.get("hud.machine_power"),
        machine.power_supply_milliwatts,
        machine.power_demand_milliwatts,
    ));
    let recipe_display = if machine.recipe_name.is_empty() {
        localizer.get("hud.machine_no_recipe")
    } else {
        localizer
            .get_optional(&format!("recipe.{}", machine.recipe_name))
            .unwrap_or(&machine.recipe_name)
    };
    lines.push(format!(
        "{} {}",
        localizer.get("hud.machine_recipe"),
        recipe_display,
    ));
    lines.push(format!(
        "{} {}K",
        localizer.get("hud.machine_temperature"),
        machine.temperature_kelvin
    ));
}

fn push_logistics_diagnostics(
    lines: &mut Vec<String>,
    logistics: &crate::ingame::TargetLogisticsDiagnosticsSnapshot,
    localizer: &Localizer,
) {
    lines.push(format!(
        "{} {}",
        localizer.get("hud.probe_logistics"),
        logistics_kind_label(logistics, localizer),
    ));
    lines.push(format!(
        "{} {}",
        localizer.get("hud.probe_powered"),
        bool_label(
            logistics.powered,
            localizer.get("hud.probe_on"),
            localizer.get("hud.probe_off")
        ),
    ));
    if let Some(direction) = logistics.direction {
        lines.push(format!(
            "{} {}",
            localizer.get("hud.probe_direction"),
            direction_label(direction),
        ));
    }
    if let Some(speed_tenths) = logistics.speed_tenths {
        lines.push(format!(
            "{} {}.{}",
            localizer.get("hud.probe_speed"),
            speed_tenths / 10,
            speed_tenths % 10,
        ));
    }
    if let Some(filter_name) = &logistics.filter_name {
        let localized_filter = localizer
            .get_optional(&format!("material.{filter_name}"))
            .unwrap_or(filter_name);
        lines.push(format!(
            "{} {}",
            localizer.get("hud.probe_filter"),
            localized_filter
        ));
    }
    if let Some(capacity) = logistics.capacity {
        let stored = logistics.stored_items.unwrap_or(0);
        lines.push(format!(
            "{} {}/{}",
            localizer.get("hud.probe_capacity"),
            stored,
            capacity
        ));
    } else if let Some(stored) = logistics.stored_items {
        lines.push(format!("{} {}", localizer.get("hud.probe_stored"), stored));
    }
    if let Some(fluid_only) = logistics.fluid_only {
        lines.push(format!(
            "{} {}",
            localizer.get("hud.probe_fluid_only"),
            bool_label(
                fluid_only,
                localizer.get("hud.probe_yes"),
                localizer.get("hud.probe_no")
            ),
        ));
    }
    if let Some(rate_tenths) = logistics.rate_tenths {
        lines.push(format!(
            "{} {}.{}",
            localizer.get("hud.probe_speed"),
            rate_tenths / 10,
            rate_tenths % 10,
        ));
    }
}

impl WorldOverlaysViewModel {
    /// Collects active signal/power/logistics world diagnostic overlays from
    /// `session`.
    #[must_use]
    pub fn from_session(session: &InGameSession, localizer: &Localizer) -> Self {
        let show_overlays = session.selected_item_name() == "signal_probe";
        let mut signal_nodes = Vec::new();
        let mut power_nodes = Vec::new();
        let mut logistics_nodes = Vec::new();

        if show_overlays && let Some(diag) = session.target_diagnostics_snapshot() {
            if let Some(signal) = diag.signal {
                signal_nodes.push(SignalOverlayEntry {
                    pos: diag.pos,
                    channel: signal.channel,
                    strength: signal.strength,
                });
            }
            if let Some(machine) = diag.machine {
                power_nodes.push(PowerOverlayEntry {
                    pos: diag.pos,
                    supply_mw: machine.power_supply_milliwatts,
                    demand_mw: machine.power_demand_milliwatts,
                    powered: machine.power_percent > 0,
                });
            }
            if let Some(logistics) = diag.logistics {
                logistics_nodes.push(LogisticsOverlayEntry {
                    pos: diag.pos,
                    direction: logistics.direction,
                    kind_label: logistics_kind_label(&logistics, localizer).to_owned(),
                });
            }
        }

        Self {
            show_overlays,
            signal_nodes,
            power_nodes,
            logistics_nodes,
        }
    }
}

impl BuildToolViewModel {
    /// Builds the build-tools view model.
    #[must_use]
    pub fn from_state(state: BuildToolState, localizer: &Localizer) -> Self {
        Self {
            title: localizer.get("hud.build_tools").to_owned(),
            brush_label: localizer.get("hud.build_brush").to_owned(),
            brush_value: brush_shape_label(state.brush.shape, localizer).to_owned(),
            point_label: localizer.get("hud.build_brush_point").to_owned(),
            line_label: localizer.get("hud.build_brush_line").to_owned(),
            plane_label: localizer.get("hud.build_brush_plane").to_owned(),
            box_label: localizer.get("hud.build_brush_box").to_owned(),
            sphere_label: localizer.get("hud.build_brush_sphere").to_owned(),
            cylinder_label: localizer.get("hud.build_brush_cylinder").to_owned(),
            primary_label: localizer.get("hud.build_size").to_owned(),
            primary_value: state.brush.primary,
            secondary_label: localizer.get("hud.build_secondary").to_owned(),
            secondary_value: secondary_build_dimension(state.brush),
            symmetry_label: localizer.get("hud.build_symmetry").to_owned(),
            symmetry_off_label: localizer.get("hud.build_symmetry_off").to_owned(),
            symmetry_value: build_symmetry_label(state.symmetry, localizer),
        }
    }
}

impl SurvivalHudViewModel {
    /// Returns whether survival vitals (health, hunger, oxygen, temperature, radiation)
    /// should be rendered on the HUD. Creative mode hides all survival meters.
    #[must_use]
    pub const fn show_survival_vitals(&self) -> bool {
        !matches!(self.game_mode, GameMode::Creative)
    }

    /// Builds the complete HUD view model from live session state.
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
        let body_temp_k = session.body_temperature_kelvin();
        let radiation_sv = session.radiation_sieverts();
        Self::from_si_readings(
            session,
            camera,
            toasts,
            localizer,
            gameplay,
            local_identity_code,
            friends,
            body_temp_k,
            radiation_sv,
        )
    }

    /// Builds the complete HUD view model with explicit SI body temperature (K)
    /// and radiation dose (Sv) readings.
    ///
    /// # Panics
    ///
    /// Panics if a durable quickbar item is missing a default durability in the item registry.
    #[expect(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_si_readings(
        session: &mut InGameSession,
        camera: Option<CameraState>,
        toasts: Vec<AchievementToastViewModel>,
        localizer: &Localizer,
        gameplay: GameplaySettings,
        local_identity_code: IdentityCode,
        friends: &FriendList,
        body_temperature_kelvin: f32,
        radiation_sieverts: f32,
    ) -> Self {
        let camera = camera.unwrap_or_else(|| CameraState::from_spawn(session.player_position()));
        let environment_temperature_kelvin = session.environment_temperature_kelvin();
        let SurvivalStats {
            health,
            hunger,
            oxygen,
            body_temperature,
            radiation,
        } = session.stats();
        let quickbar = build_quickbar_view_models(session, localizer);
        let raw_selected = session.selected_item_name();
        let selected_item_name = localizer
            .get_optional(&format!("item.{raw_selected}"))
            .unwrap_or(raw_selected)
            .to_owned();
        let coordinates = gameplay
            .coordinates_visible
            .then(|| format_coordinates(session.player_position()));
        let health_val = health.value();
        let hunger_val = hunger.value();
        let oxygen_val = oxygen.value();

        Self {
            game_mode: session.game_mode(),
            compass: CompassViewModel::from_session(session, camera, localizer),
            body_silhouette: BodySilhouetteViewModel::from_parts(
                session.player_body_parts(),
                localizer,
            ),
            health_label: localizer.get("hud.health").to_owned(),
            health_value: health_val,
            health_display: format!("{health_val}%"),
            health_band: remaining_hazard_band(health_val),
            hunger_label: localizer.get("hud.hunger").to_owned(),
            hunger_value: hunger_val,
            hunger_display: format!("{hunger_val}%"),
            hunger_band: remaining_hazard_band(hunger_val),
            oxygen_label: localizer.get("hud.oxygen").to_owned(),
            oxygen_value: oxygen_val,
            oxygen_display: format!("{oxygen_val}%"),
            oxygen_band: remaining_hazard_band(oxygen_val),
            body_temperature_label: localizer.get("hud.body_temperature").to_owned(),
            body_temperature_value: body_temperature.value(),
            body_temperature_kelvin,
            body_temperature_display: format_body_temperature_kelvin(body_temperature_kelvin),
            body_temperature_band: body_temperature_hazard_band(body_temperature_kelvin),
            radiation_label: localizer.get("hud.radiation").to_owned(),
            radiation_value: radiation.value(),
            radiation_sieverts,
            radiation_display: format_radiation_sieverts(radiation_sieverts),
            radiation_band: radiation_hazard_band(radiation_sieverts),
            quickbar_label: localizer.get("hud.quickbar").to_owned(),
            selected_label: localizer.get("hud.selected").to_owned(),
            selected_item_name,
            quickbar,
            build_tools: BuildToolViewModel::from_state(session.build_tool_state(), localizer),
            target: TargetViewModel::from_target(session.target(), session, localizer),
            target_diagnostics: TargetDiagnosticsViewModel::from_session(session, localizer),
            world_overlays: WorldOverlaysViewModel::from_session(session, localizer),
            next_hint_label: localizer.get("hud.next_hint").to_owned(),
            next_hint: next_hint_for_session(session, localizer, gameplay),
            coordinates,
            player_roster: PlayerRosterViewModel::from_session(
                session,
                localizer,
                local_identity_code,
                friends,
            ),
            chat_hint: localizer.get("hud.chat_hint").to_owned(),
            chat_action_whisper: localizer.get("hud.chat_action_whisper").to_owned(),
            chat_action_mute: localizer.get("hud.chat_action_mute").to_owned(),
            chat_action_unmute: localizer.get("hud.chat_action_unmute").to_owned(),
            achievement_title: localizer.get("hud.achievements").to_owned(),
            toasts,
            warning_overlay: if session.game_mode() == GameMode::Creative {
                WarningOverlayViewModel::default()
            } else {
                WarningOverlayViewModel::from_si_state(
                    SurvivalStats {
                        health,
                        hunger,
                        oxygen,
                        body_temperature,
                        radiation,
                    },
                    body_temperature_kelvin,
                    radiation_sieverts,
                    environment_temperature_kelvin,
                    localizer,
                )
            },
        }
    }
}

fn build_quickbar_view_models(
    session: &InGameSession,
    localizer: &Localizer,
) -> Vec<QuickbarSlotViewModel> {
    session
        .quickbar()
        .iter()
        .enumerate()
        .map(|(index, &slot_index)| {
            let stack = session
                .inventory()
                .slots()
                .get(slot_index)
                .and_then(|slot| slot.stack);
            let item_id = stack
                .and_then(|stack| session.items().name_of(stack.item))
                .unwrap_or("empty")
                .to_owned();
            let label = localizer
                .get_optional(&format!("item.{item_id}"))
                .unwrap_or(&item_id)
                .to_owned();
            QuickbarSlotViewModel {
                index,
                item_id,
                label,
                count: stack.map_or(0, |stack| stack.count),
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
                        u8::try_from((durability.min(max_durability) * 100) / max_durability.max(1))
                            .expect("durability percentage fits in u8")
                    })
                }),
                selected: index == session.selected_slot(),
            }
        })
        .collect()
}

impl PlayerRosterViewModel {
    /// Builds the sorted multiplayer roster view model.
    #[must_use]
    pub fn from_session(
        session: &InGameSession,
        localizer: &Localizer,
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
            title: localizer.get("hud.players").to_owned(),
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

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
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
    detail: Option<String>,
    strength_percent: u8,
    show_banner: bool,
) {
    if strength_percent == 0 {
        return;
    }
    entries.push(WarningOverlayEntryViewModel {
        kind,
        label,
        detail,
        strength_percent,
        show_banner,
    });
}

fn body_part_view_model(health_value: u16, label: &str) -> BodyPartViewModel {
    BodyPartViewModel {
        label: label.to_owned(),
        health_value,
    }
}

fn brush_shape_label(shape: BrushShape, localizer: &Localizer) -> &str {
    match shape {
        BrushShape::Point => localizer.get("hud.build_brush_point"),
        BrushShape::Line => localizer.get("hud.build_brush_line"),
        BrushShape::Plane => localizer.get("hud.build_brush_plane"),
        BrushShape::Box => localizer.get("hud.build_brush_box"),
        BrushShape::Sphere => localizer.get("hud.build_brush_sphere"),
        BrushShape::Cylinder => localizer.get("hud.build_brush_cylinder"),
    }
}

const fn secondary_build_dimension(brush: BuildBrush) -> Option<u8> {
    match brush.shape {
        BrushShape::Point | BrushShape::Line | BrushShape::Plane | BrushShape::Sphere => None,
        BrushShape::Box | BrushShape::Cylinder => Some(brush.secondary),
    }
}

fn build_symmetry_label(symmetry: Option<MirrorPlane>, localizer: &Localizer) -> String {
    match symmetry {
        Some(MirrorPlane::X(axis)) => format!("X={axis}"),
        Some(MirrorPlane::Y(axis)) => format!("Y={axis}"),
        Some(MirrorPlane::Z(axis)) => format!("Z={axis}"),
        None => localizer.get("hud.build_symmetry_off").to_owned(),
    }
}

fn machine_status_label(status: MachineStatus, localizer: &Localizer) -> &str {
    match status {
        MachineStatus::Idle => localizer.get("hud.machine_status_idle"),
        MachineStatus::Working => localizer.get("hud.machine_status_working"),
        MachineStatus::Blocked => localizer.get("hud.machine_status_blocked"),
        MachineStatus::Unpowered => localizer.get("hud.machine_status_unpowered"),
    }
}

fn machine_buffer_entry_view_model(
    entry: crate::ingame::MachinePanelBufferEntrySnapshot,
    localizer: &Localizer,
) -> MachineBufferEntryViewModel {
    let item_name = localizer
        .get_optional(&format!("item.{}", entry.name))
        .map_or(entry.name, str::to_owned);
    MachineBufferEntryViewModel {
        name: item_name,
        count: entry.count,
        durability_percent: entry.durability_percent,
    }
}

fn logistics_kind_label<'a>(
    logistics: &crate::ingame::TargetLogisticsDiagnosticsSnapshot,
    localizer: &'a Localizer,
) -> &'a str {
    match logistics.kind_name {
        "belt" => localizer.get("hud.probe_belt"),
        "sorter" => localizer.get("hud.probe_sorter"),
        "container" => localizer.get("hud.probe_container"),
        "pipe" => localizer.get("hud.probe_pipe"),
        "pump" => localizer.get("hud.probe_pump"),
        "hopper" => localizer.get("hud.probe_hopper"),
        unexpected => panic!("unexpected logistics kind {unexpected}"),
    }
}

const fn bool_label<'a>(value: bool, enabled: &'a str, disabled: &'a str) -> &'a str {
    if value { enabled } else { disabled }
}

const fn direction_label(direction: Direction) -> &'static str {
    match direction {
        Direction::PosX => "+X",
        Direction::NegX => "-X",
        Direction::PosY => "+Y",
        Direction::NegY => "-Y",
        Direction::PosZ => "+Z",
        Direction::NegZ => "-Z",
    }
}

#[expect(clippy::cast_possible_truncation)]
const fn remaining_meter_strength(value: u16, threshold: u16) -> u8 {
    if value >= threshold {
        return 0;
    }
    (((threshold - value) * 100).div_ceil(threshold)) as u8
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn radiation_warning_strength(radiation_sieverts: f32) -> u8 {
    if radiation_sieverts < RADIATION_SICKNESS_THRESHOLD_SV {
        return 0;
    }
    let span = (RADIATION_LETHAL_THRESHOLD_SV - RADIATION_SICKNESS_THRESHOLD_SV).max(0.01);
    (((radiation_sieverts - RADIATION_SICKNESS_THRESHOLD_SV) / span).clamp(0.0, 1.0) * 100.0)
        .ceil()
        .max(1.0) as u8
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn cold_warning_strength(body_temperature_kelvin: f32, environment_temperature_kelvin: f32) -> u8 {
    // Early physiological chilling starts below `309.4 K` (gentle corner frost cue),
    // crosses active hypothermia damage at `CORE_TEMP_SAFE_MIN_K` (`308.0 K` -> 28%),
    // and saturates at `SEVERE_HYPOTHERMIA_K` (`301.0 K` -> 100%).
    const CHILL_ONSET_K: f32 = 309.4;
    const HYPOTHERMIA_ONSET_PERCENT: f32 = 28.0;
    // Extreme cryogenic exposure (below normal snow-forest temperatures, e.g. deep space or
    // ice desert) provides a subtle immediate edge shimmer while core temperature drops.
    const EXTREME_CRYO_AMBIENT_K: f32 = 245.0;

    let core_pct = if body_temperature_kelvin < CORE_TEMP_SAFE_MIN_K {
        let t = ((CORE_TEMP_SAFE_MIN_K - body_temperature_kelvin)
            / (CORE_TEMP_SAFE_MIN_K - SEVERE_HYPOTHERMIA_K))
            .clamp(0.0, 1.0);
        t.mul_add(100.0 - HYPOTHERMIA_ONSET_PERCENT, HYPOTHERMIA_ONSET_PERCENT)
    } else if body_temperature_kelvin < CHILL_ONSET_K {
        let t = ((CHILL_ONSET_K - body_temperature_kelvin)
            / (CHILL_ONSET_K - CORE_TEMP_SAFE_MIN_K))
            .clamp(0.0, 1.0);
        t * HYPOTHERMIA_ONSET_PERCENT
    } else {
        0.0
    };

    let ambient_floor_pct = if environment_temperature_kelvin < EXTREME_CRYO_AMBIENT_K {
        (((EXTREME_CRYO_AMBIENT_K - environment_temperature_kelvin) / 100.0) * 18.0)
            .clamp(1.0, 18.0)
    } else {
        0.0
    };

    core_pct.max(ambient_floor_pct).ceil().min(100.0) as u8
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn heat_warning_strength(body_temperature_kelvin: f32, environment_temperature_kelvin: f32) -> u8 {
    // Symmetric physiological hyperthermia curve: early warmth cue above `310.9 K`,
    // active hyperthermia at `CORE_TEMP_SAFE_MAX_K` (`312.0 K` -> 28%), saturating at
    // `LETHAL_HYPERTHERMIA_K` (`317.0 K` -> 100%).
    const HEAT_ONSET_K: f32 = 310.9;
    const HYPERTHERMIA_ONSET_PERCENT: f32 = 28.0;
    const EXTREME_HEAT_AMBIENT_K: f32 = 340.0;

    let core_pct = if body_temperature_kelvin > CORE_TEMP_SAFE_MAX_K {
        let t = ((body_temperature_kelvin - CORE_TEMP_SAFE_MAX_K)
            / (LETHAL_HYPERTHERMIA_K - CORE_TEMP_SAFE_MAX_K))
            .clamp(0.0, 1.0);
        t.mul_add(
            100.0 - HYPERTHERMIA_ONSET_PERCENT,
            HYPERTHERMIA_ONSET_PERCENT,
        )
    } else if body_temperature_kelvin > HEAT_ONSET_K {
        let t = ((body_temperature_kelvin - HEAT_ONSET_K) / (CORE_TEMP_SAFE_MAX_K - HEAT_ONSET_K))
            .clamp(0.0, 1.0);
        t * HYPERTHERMIA_ONSET_PERCENT
    } else {
        0.0
    };

    let ambient_floor_pct = if environment_temperature_kelvin > EXTREME_HEAT_AMBIENT_K {
        (((environment_temperature_kelvin - EXTREME_HEAT_AMBIENT_K) / 120.0) * 18.0)
            .clamp(1.0, 18.0)
    } else {
        0.0
    };

    core_pct.max(ambient_floor_pct).ceil().min(100.0) as u8
}

fn next_hint_for_session(
    session: &InGameSession,
    localizer: &Localizer,
    gameplay: GameplaySettings,
) -> Option<String> {
    if !gameplay.hints_enabled || session.game_mode() == GameMode::Creative {
        return None;
    }
    match session.next_hint()?.as_str() {
        "lumberjack" => Some(localizer.get("hints.find_trees").to_owned()),
        "home_sweet_home" => Some(localizer.get("hints.build_shelter").to_owned()),
        "alchemist" => Some(localizer.get("hints.smelt_ingot").to_owned()),
        "automation_pioneer" => Some(localizer.get("hints.automate_line").to_owned()),
        "liftoff" => Some(localizer.get("hints.launch_ship").to_owned()),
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

/// Achievement tree row view model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AchievementTreeEntryViewModel {
    /// Achievement identifier.
    pub id: AchievementId,
    /// Localized achievement name (or `"???"` when hidden).
    pub name: String,
    /// Localized achievement description (or `"???"` when hidden).
    pub description: String,
    /// Tree nesting depth.
    pub depth: usize,
    /// Whether this entry is currently hidden.
    pub hidden: bool,
    /// Whether this entry is revealed.
    pub revealed: bool,
    /// Whether unlocked.
    pub unlocked: bool,
    /// Current progress counter.
    pub progress: u64,
    /// Target completion count.
    pub target: u64,
}

/// Achievement tree menu view model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AchievementMenuViewModel {
    /// Ordered achievement rows.
    pub entries: Vec<AchievementTreeEntryViewModel>,
}

impl AchievementMenuViewModel {
    /// Builds the achievement tree view model using English definition strings.
    #[must_use]
    pub fn from_progress(registry: &AchievementRegistry, progress: &PlayerAchievements) -> Self {
        Self::from_localized_progress(
            registry,
            progress,
            &Localizer::load(crate::i18n::Language::English),
        )
    }

    /// Builds a localized achievement tree view model via `localizer`.
    #[must_use]
    pub fn from_localized_progress(
        registry: &AchievementRegistry,
        progress: &PlayerAchievements,
        localizer: &Localizer,
    ) -> Self {
        let entries = registry
            .iter()
            .map(|achievement| AchievementTreeEntryViewModel {
                id: achievement.id.clone(),
                name: achievement_label(achievement, progress, localizer).to_owned(),
                description: achievement_description(achievement, progress, localizer).to_owned(),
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
    achievement
        .parent
        .as_ref()
        .is_none_or(|parent| progress.is_unlocked(parent))
}

fn achievement_label<'a>(
    achievement: &'a AchievementDef,
    progress: &PlayerAchievements,
    localizer: &'a Localizer,
) -> &'a str {
    if achievement_revealed(achievement, progress) {
        localizer
            .get_optional(&format!("achievement.{}.name", achievement.id.as_str()))
            .unwrap_or(&achievement.name)
    } else {
        "???"
    }
}

fn achievement_description<'a>(
    achievement: &'a AchievementDef,
    progress: &PlayerAchievements,
    localizer: &'a Localizer,
) -> &'a str {
    if achievement_revealed(achievement, progress) {
        localizer
            .get_optional(&format!(
                "achievement.{}.description",
                achievement.id.as_str()
            ))
            .unwrap_or(&achievement.description)
    } else {
        "???"
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AchievementMenuViewModel, Blueprint, BlueprintVoxel, BrushShape, BuildBrush, ChatCommand,
        ChatEntry, ChatMessageKind, ChatState, CompassMarkerKind, CompassViewModel,
        CompassWaypoint, DebugOverlayViewModel, MirrorPlane, SurvivalHazardBand,
        body_temperature_hazard_band, format_body_temperature_kelvin, format_radiation_sieverts,
        radiation_hazard_band,
    };
    const NORMAL_BODY_TEMP_KELVIN: f32 = 310.15;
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
    fn radiation_and_body_temperature_hazard_bands_use_si_thresholds() {
        assert_eq!(radiation_hazard_band(0.0), SurvivalHazardBand::Safe);
        assert_eq!(radiation_hazard_band(0.30), SurvivalHazardBand::Warning);
        assert_eq!(radiation_hazard_band(0.55), SurvivalHazardBand::Critical);
        assert_eq!(format_radiation_sieverts(0.55), "0.55 Sv");

        assert_eq!(
            body_temperature_hazard_band(NORMAL_BODY_TEMP_KELVIN),
            SurvivalHazardBand::Safe
        );
        assert_eq!(
            body_temperature_hazard_band(307.0),
            SurvivalHazardBand::Warning
        );
        assert_eq!(
            body_temperature_hazard_band(305.0),
            SurvivalHazardBand::Critical
        );
        assert_eq!(
            format_body_temperature_kelvin(NORMAL_BODY_TEMP_KELVIN),
            "310.1 K"
        );
    }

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
        assert_eq!(state.draft(), "");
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
    fn compass_bearings_follow_the_tangent_frame() {
        let here = WorldPos {
            x: 5000,
            y: 0,
            z: 0,
        };
        let mut camera = CameraState::from_spawn(here);
        camera.frame = glam::Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2);
        assert_eq!(
            super::horizontal_bearing_degrees(camera, WorldPos { y: 7, ..here }),
            Some(270)
        );
        assert_eq!(
            super::horizontal_bearing_degrees(camera, WorldPos { x: 5002, ..here }),
            None
        );
    }

    #[test]
    fn compass_view_tracks_heading_waypoints_and_looked_at_planet() {
        let session = session_for_hud();
        let localizer = Localizer::load(Language::English);
        let mut camera = CameraState::from_spawn(session.player_position());
        camera.turn(450.0, 0.0);

        let compass = CompassViewModel::from_session(&session, camera, &localizer);

        assert_eq!(compass.title, "Compass");
        assert_eq!(compass.cardinal, "E");
        assert_eq!(compass.heading_degrees, 90);
        assert_eq!(compass.markers.len(), 1);
        assert_eq!(compass.markers[0].kind, CompassMarkerKind::Spawn);
        assert_eq!(compass.markers[0].label, "Spawn");
        assert_eq!(compass.markers[0].distance_voxels, 0);

        let custom = CompassViewModel::with_waypoints(
            &session,
            camera,
            &[CompassWaypoint {
                kind: CompassMarkerKind::Bed,
                label: "Bed".into(),
                position: WorldPos {
                    x: session.player_position().x + 10,
                    y: session.player_position().y,
                    z: session.player_position().z,
                },
            }],
            Some("Looking at Aridia".into()),
            &localizer,
        );
        assert_eq!(custom.markers[0].kind, CompassMarkerKind::Bed);
        assert_eq!(custom.markers[0].bearing_degrees, Some(90));
        assert_eq!(
            custom.looking_at_planet.as_deref(),
            Some("Looking at Aridia")
        );
    }

    #[test]
    fn debug_overlay_reports_runtime_snapshot_with_pressure() {
        let mut session = session_for_hud();
        let localizer = Localizer::load(Language::English);

        let debug = DebugOverlayViewModel::from_session(&mut session, 144, &localizer);

        assert_eq!(debug.title, "Debug");
        assert!(
            debug
                .lines
                .iter()
                .any(|line| line.contains("Planet: Terra"))
        );
        assert!(debug.lines.iter().any(|line| line.contains("Biome:")));
        assert!(debug.lines.iter().any(|line| line.contains("Light:")));
        assert!(debug.lines.iter().any(|line| line.contains("Temperature:")));
        assert!(
            debug
                .lines
                .iter()
                .any(|line| line.contains("Pressure:") && line.contains("kPa"))
        );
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
