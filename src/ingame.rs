use std::collections::VecDeque;

use cosmos_core::achievement::AchievementId;
use cosmos_core::achievement::{AchievementRegistry, PlayerAchievements};
use cosmos_core::actor::{ActorPose, MoveOutcome, WorldActor, can_interact_with, can_see_target};
use cosmos_core::behavior::BehaviorNode;
use cosmos_core::behavior::behavior_tree_can_attack;
use cosmos_core::coord::{CHUNK_SIZE, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::creature::{
    CreatureDef, LocomotionType, creature_display_material_runtime,
    spawn_allows_planet_type_runtime,
};
use cosmos_core::crop::CropRegistry;
use cosmos_core::direction::Direction;
use cosmos_core::identity::IdentityCode;
use cosmos_core::item::{
    ConsumableEffect, HOTBAR_SIZE, Inventory, ItemId, ItemKind, ItemRegistry, ItemStack,
};
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::recipe::{HAND_CRAFT_MACHINE_MATERIAL, RecipeId, RecipeRegistry};
use cosmos_core::script::{ComputeChip, ScriptLanguage};
use cosmos_core::voxel::MaterialId;
use cosmos_engine::player_sim::{
    CORE_TEMP_NORM_K, CORE_TEMP_SAFE_MAX_K, CORE_TEMP_SAFE_MIN_K, EquipmentLoadout, EquippedPiece,
    MineOutcome, MiningSession, PlayerStats, SuitEquipStats, SurvivalEnvironment,
    SurvivalTickOutcome, compute_mine_time_seconds, required_tier_for_hardness,
};
use cosmos_engine::power_net::{
    PowerBlockRole, PowerGridSnapshot, PowerMaterialBindings, attach_voxel_to_power_grid,
};
use cosmos_engine::{AuthoritativeSimulation, ServerModeKind, SimulationConfig, TICK_DT_SECONDS};
use cosmos_industry::agriculture::{fertilize_crop, harvest_crop, plant_crop};
use cosmos_industry::mechanical::{set_motor_angular_velocity, set_piston_target};
use cosmos_industry::{
    AgricultureConfig, ChunkAgriData, GeneratorKind, LogisticsKind, LogisticsState,
    MachineRegistry, MachineState, MachineStatus, MechanicalKind, MechanicalState,
    SignalNetworkState, SignalVoxelState, machine_power_demand_milliwatts,
    power_satisfaction_milli,
};
use cosmos_net::{
    ClientPacket, PlayerId, PlayerPresence, PredictedInput, PredictedState, PredictionHistory,
    ScriptId, ServerPacket, Tick,
};
use cosmos_physics::{
    AnchorCriteria, AtmosphereField, BoardingState, DEFAULT_ASSEMBLED_THRUSTER_ISP_S,
    FlightControlInput, FlightError, FuelTank, GRAVITATIONAL_CONSTANT, GravityField, GravitySource,
    InputFocus, PilotHudViewModel, PlanetaryAtmosphere, PlayerAttachment, STANDARD_GRAVITY_M_S2,
    ShipAssembly, ShipMaterialConfig, ThrusterBlock, ThrusterKind, VoxelBody, anchor_ship_to_world,
    assemble_ship_from_world, can_anchor_to_world,
};
use cosmos_planet::{
    GameWorld, PlanetDef, PlanetRegistry, extract_stack, gather_event_for_material, insert_stack,
    place_voxel_for_player, remove_voxel_for_player, remove_voxel_or_liquid_for_player,
    starter_inventory, starter_quickbar,
};
use cosmos_script::{
    CellOffset, ContainerItemSample, CreatureSensorSample, GlobalScriptBudget,
    MachineStatus as ScriptMachineStatus, MechanicalSample, MechanicalSampleKind,
    OrbitContextSample, SCRIPT_ACTION_RANGE, SCRIPT_SENSOR_RANGE, ScriptEffect, ScriptRuntime,
    ScriptTickContext, ScriptTickResult, ScriptValidator, SignalSampleKey, ThrusterSample,
    sensor_distance_ahead,
};
use cosmos_storage::{
    ChatRecord, CreatureNeedsRecord, CreatureRecord, MachineRecord, PlayerAchievementRecord,
    PlayerBodyPartRecord, PlayerBodyRecord, PlayerEquipmentRecord, PlayerRecord, PlayerStatsRecord,
    ScriptDiskPageRecord, ScriptRecord,
};
use glam::DVec3;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::actors::{
    ActorId, BodyPartState, CreatureActorState, MachineActorState, PlayerActorState,
    PlayerBodyParts, RobotActorState, RobotMode, step_actor_towards,
};
use crate::falling_blocks::{FallingBlockSnapshot, FallingBlockSystem, FallingStepStats};
use crate::game_mode::GameMode;
use crate::interaction::{
    AchievementToastViewModel, Blueprint, BlueprintVoxel, BrushShape, BuildBrush, ChatCommand,
    ChatEntry, ChatMessageKind, ChatState, MirrorPlane,
};
use crate::scripting::{
    ScriptEditorState, ScriptMessageKind, ScriptProcessorState, compile_wasm_program,
};

/// Number of slots in the player's quickbar.
pub const QUICKBAR_SIZE: usize = HOTBAR_SIZE;
/// Default starting and maximum value for survival meters.
pub const DEFAULT_SURVIVAL_VALUE: u16 = 100;
const FAUNA_TICK_RATE: std::num::NonZeroU32 =
    std::num::NonZeroU32::new(cosmos_engine::TICK_RATE_HZ).expect("positive simulation rate");
const MAX_BUILD_BRUSH_DIMENSION: u8 = 8;
const MAX_BLUEPRINT_DIMENSION: u16 = {
    assert!(CHUNK_SIZE <= u16::MAX as usize);
    #[allow(clippy::cast_possible_truncation)]
    {
        CHUNK_SIZE as u16
    }
};

/// Voxel target currently under the player's interaction cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InteractionTarget {
    /// Coordinates of the targeted solid or actor voxel.
    pub hit: WorldPos,
    /// Adjacent empty voxel where placement actions land.
    pub place: WorldPos,
    /// Face normal of `hit` oriented toward the player.
    pub face: Direction,
    /// Material identifier sampled at `hit`.
    pub material: MaterialId,
}

/// Mouse button that invokes a contextual target action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetActionTrigger {
    /// Primary (left) mouse button action.
    LeftMouse,
    /// Secondary (right) mouse button action.
    RightMouse,
}

/// Contextual interaction verb shown for the current target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetActionPromptKind {
    /// Break or mine the targeted voxel.
    Break,
    /// Hold the primary control to mine a solid in Survival.
    HoldToMine,
    /// The held tool cannot mine this material.
    StrongerTool,
    /// Harvest drops from a targeted creature.
    Harvest,
    /// Place the currently selected voxel or robot.
    Place,
    /// Open a machine's control panel.
    Open,
    /// Open a processor block's script editor.
    Program,
    /// Install the held compute chip into a processor block.
    InstallChip,
    /// Toggle an autonomous service robot's operating mode.
    ToggleMode,
    /// Open a crafting station modal (workbench, assembler, or 3D printer).
    Craft,
    /// Assemble or board a spacecraft control seat.
    Board,
    /// Eat the currently selected consumable item.
    Eat,
    /// Use an interactive block such as a campfire or bed.
    Use,
}

/// HUD prompt pairing a mouse trigger with a contextual target action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetActionPrompt {
    /// Input trigger bound to this action.
    pub trigger: TargetActionTrigger,
    /// Action performed when `trigger` is activated.
    pub kind: TargetActionPromptKind,
}

/// Bounded survival statistic clamped to `0..=SurvivalMeter::MAX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurvivalMeter(u16);

impl SurvivalMeter {
    /// Maximum representable survival meter value.
    pub const MAX: u16 = DEFAULT_SURVIVAL_VALUE;

    /// Creates a survival meter validated against [`Self::MAX`].
    ///
    /// # Panics
    ///
    /// Panics if `value` exceeds [`Self::MAX`].
    #[must_use]
    pub const fn new(value: u16) -> Self {
        assert!(value <= Self::MAX, "survival meter exceeded maximum");
        Self(value)
    }

    /// Returns a meter initialized to [`Self::MAX`].
    #[must_use]
    pub const fn full() -> Self {
        Self(Self::MAX)
    }

    /// Returns a meter initialized to `0`.
    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Returns the raw meter value.
    #[must_use]
    pub const fn value(self) -> u16 {
        self.0
    }
}

/// Physiological cause of player death in survival mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeathCause {
    /// Core body temperature dropped into lethal hypothermia.
    Hypothermia,
    /// Core body temperature rose into lethal hyperthermia.
    Hyperthermia,
    /// Oxygen reserve reached zero.
    Suffocation,
    /// Caloric reserve reached zero.
    Starvation,
    /// Equivalent ionizing radiation dose reached toxic/lethal levels.
    Radiation,
    /// Physical trauma or other fatal injury.
    Injury,
}

/// Active player death transition state driving collapse animation and respawn UI.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeathState {
    /// Primary cause of death.
    pub cause: DeathCause,
    /// Seconds elapsed since entering the death sequence.
    pub elapsed_seconds: f32,
    /// Cumulative number of deaths in this session.
    pub death_count: u32,
}

/// Lightweight snapshot of an active creature for GPU dynamic-body rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreatureRenderSnapshot {
    /// Stable creature actor identifier.
    pub id: ActorId,
    /// Species identifier matching `assets/creatures.toml`.
    pub species_name: String,
    /// Current authoritative world voxel coordinate.
    pub position: WorldPos,
    /// Current horizontal facing direction.
    pub facing: Direction,
}

/// Player survival state across all five physiological axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurvivalStats {
    /// Player health meter.
    pub health: SurvivalMeter,
    /// Player satiety/hunger meter.
    pub hunger: SurvivalMeter,
    /// Player oxygen reserve meter.
    pub oxygen: SurvivalMeter,
    /// Player body temperature meter.
    pub body_temperature: SurvivalMeter,
    /// Player accumulated radiation meter.
    pub radiation: SurvivalMeter,
}

impl Default for SurvivalStats {
    fn default() -> Self {
        Self {
            health: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
            hunger: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
            oxygen: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
            body_temperature: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
            radiation: SurvivalMeter::new(0),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct MachineBlockState {
    actor: MachineActorState,
    state: MachineState,
}

#[derive(Debug, Clone, PartialEq)]
struct ProcessorBlockState {
    machine: MachineBlockState,
    processor: ScriptProcessorState,
    target_creature: Option<ActorId>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct CreatureNeeds {
    hunger: f32,
    thirst: f32,
    fear: f32,
    fatigue: f32,
}

impl Default for CreatureNeeds {
    fn default() -> Self {
        Self {
            hunger: 0.15,
            thirst: 0.1,
            fear: 0.0,
            fatigue: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct CreatureState {
    actor: CreatureActorState,
    species_name: String,
    home: WorldPos,
    health: f32,
    needs: CreatureNeeds,
    patrol_index: usize,
}

#[derive(Debug, Clone, PartialEq)]
enum BehaviorEval {
    Success,
    Failure,
    Action(BehaviorNode),
}

fn resolve_clear_spawn_stand(world: &GameWorld, spawn: WorldPos) -> WorldPos {
    let is_clear_ground = |pos: WorldPos| {
        let voxels = world.voxels();
        let below = voxels.get_voxel(WorldPos {
            x: pos.x,
            y: pos.y - 1,
            z: pos.z,
        });
        let feet = voxels.get_voxel(pos);
        let head = voxels.get_voxel(WorldPos {
            x: pos.x,
            y: pos.y + 1,
            z: pos.z,
        });
        let sky = voxels.get_voxel(WorldPos {
            x: pos.x,
            y: pos.y + 2,
            z: pos.z,
        });
        below.material != 0 && feet.material == 0 && head.material == 0 && sky.material == 0
    };
    if is_clear_ground(spawn) {
        return spawn;
    }
    for radius in 1_i64..=12 {
        for (dx, dz) in spiral_ring(radius) {
            for dy in -4_i64..=8 {
                let candidate = WorldPos {
                    x: spawn.x + dx,
                    y: spawn.y + dy,
                    z: spawn.z + dz,
                };
                if is_clear_ground(candidate) {
                    return candidate;
                }
            }
        }
    }
    spawn
}

fn move_materialized_actor<A: WorldActor>(
    actor: &mut A,
    world: &mut GameWorld,
    pending_packets: &mut Vec<ServerPacket>,
    material: MaterialId,
    target: WorldPos,
    player_pos: WorldPos,
) -> Option<WorldPos> {
    let origin = actor.pose().position;
    let saved_pose = actor.pose();
    match step_actor_towards(actor, world, target) {
        MoveOutcome::Moved(next) => {
            if next.x == player_pos.x
                && next.z == player_pos.z
                && (next.y == player_pos.y || next.y == player_pos.y + 1)
            {
                actor.set_pose(saved_pose);
                return None;
            }
            let _ = world.set_voxel_lazy(origin, cosmos_core::voxel::Voxel::VACUUM);
            let _ = world.set_voxel_lazy(next, cosmos_core::voxel::Voxel::solid(material));
            pending_packets.push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                pos: origin,
                material: 0,
            }));
            pending_packets.push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                pos: next,
                material,
            }));
            Some(next)
        }
        MoveOutcome::Blocked(_) | MoveOutcome::Immobile => None,
    }
}

#[derive(Debug, Default)]
struct RemoteSwim {
    velocity: f64,
    travel_m: f64,
}

/// Authoritative or client-predicted in-game session state.
#[derive(Debug)]
pub struct InGameSession {
    world: GameWorld,
    simulation: AuthoritativeSimulation,
    sim_config: SimulationConfig,
    active_planet: PlanetDef,
    planets: PlanetRegistry,
    game_mode: GameMode,
    items: ItemRegistry,
    materials: MaterialRegistry,
    machines: MachineRegistry,
    recipes: RecipeRegistry,
    crops: CropRegistry,
    player: PlayerActorState,
    // Eye relative to the current feet cell, including sub-voxel movement.
    player_eye: Option<glam::Vec3>,
    next_actor_id: ActorId,
    machine_blocks: FxHashMap<WorldPos, MachineBlockState>,
    mechanical_blocks: FxHashMap<WorldPos, MechanicalState>,
    processor_thrusters: FxHashMap<WorldPos, ThrusterSample>,
    processor_orbits: FxHashMap<WorldPos, OrbitContextSample>,
    processor_radios: FxHashMap<WorldPos, FxHashMap<u8, VecDeque<Vec<u8>>>>,
    processor_disks: FxHashMap<WorldPos, FxHashMap<u32, Vec<u8>>>,
    logistics_blocks: FxHashMap<WorldPos, LogisticsState>,
    processor_blocks: FxHashMap<WorldPos, ProcessorBlockState>,
    signal_state: SignalNetworkState,
    agriculture: FxHashMap<ChunkCoord, ChunkAgriData>,
    creatures: FxHashMap<ActorId, CreatureState>,
    robots: FxHashMap<ActorId, RobotActorState>,
    script_runtime: ScriptRuntime,
    script_validator: ScriptValidator,
    script_editor: Option<ScriptEditorState>,
    next_script_id: u64,
    achievements: AchievementRegistry,
    progress: PlayerAchievements,
    placed_voxels: FxHashSet<WorldPos>,
    quickbar: [usize; QUICKBAR_SIZE],
    quickbar_index: usize,
    inventory: Inventory,
    target: Option<InteractionTarget>,
    build_tool: BuildToolState,
    blueprint_selection: Option<BlueprintSelection>,
    active_blueprint: Option<Blueprint>,
    blueprint_name: String,
    chat: ChatState,
    player_roster: FxHashMap<PlayerId, PlayerPresence>,
    remote_identity_code: Option<IdentityCode>,
    remote_player_id: Option<PlayerId>,
    toasts: VecDeque<AchievementToastViewModel>,
    pending_packets: Vec<ServerPacket>,
    pending_break_faces: VecDeque<(WorldPos, Direction)>,
    break_effects: Vec<cosmos_render::ParticleEmitterRequest>,
    pending_client_packets: Vec<ClientPacket>,
    server_mode: ServerModeKind,
    stats: SurvivalStats,
    player_stats: PlayerStats,
    equipment: EquipmentLoadout,
    death_state: Option<DeathState>,
    death_count: u32,
    respawn_fade_seconds: f32,
    pending_respawn: Option<WorldPos>,
    scent_trail: VecDeque<WorldPos>,
    machine_panel: Option<MachinePanelState>,
    crafting_station: Option<CraftingStationState>,
    mining: MiningSession,
    falling_blocks: FallingBlockSystem,
    power_bindings: PowerMaterialBindings,
    machine_work_accums: FxHashMap<WorldPos, f32>,
    ships: Vec<LiveShip>,
    next_ship_body_id: u64,
    boarding: BoardingState,
    bed_respawn_point: Option<WorldPos>,
    starter_planet_name: String,
    last_space_pos: Option<DVec3>,
    space_travel_distance_accum_m: f64,
    has_left_atmosphere: bool,
    visited_planets: FxHashSet<String>,
    world_tick: u64,
    remote_input_tick: u64,
    remote_prediction: PredictionHistory,
    remote_swim: RemoteSwim,
    pending_remote_authoritative_ticks: VecDeque<Tick>,
}

/// Active crafting station modal coordinates and block material.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CraftingStationState {
    /// World coordinates of the opened crafting station block.
    pub pos: WorldPos,
    /// Station material ID (`38` = workbench, `44` = assembler, `45` = 3D printer).
    pub station_material: MaterialId,
}

/// Headless recipe entry snapshot exposed to the Inventory and Crafting Modal HUDs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CraftingRecipeSnapshot {
    /// Stable recipe identifier.
    pub recipe_id: RecipeId,
    /// Recipe key from `assets/recipes.toml`.
    pub name: String,
    /// Progression category (`"Tools"`, `"Base"`, `"Industry"`, `"Space"`).
    pub category: &'static str,
    /// Required ingredients `(item_or_material_key, have, need)`.
    pub inputs: Vec<(String, u32, u32)>,
    /// Output item or material key.
    pub output_key: String,
    /// Output stack count produced per craft.
    pub output_count: u16,
    /// Whether the player can currently craft one batch (ingredients + power).
    pub craftable: bool,
    /// Whether the station currently satisfies its power requirement.
    pub station_powered: bool,
    /// Machine material ID (`0` = hand-craft, `38` = workbench, `44` = assembler, `45` = 3D printer).
    pub station_material: MaterialId,
}

/// Live assembled dynamic voxel spacecraft simulated in 6-DoF flight.
#[derive(Debug, Clone)]
pub struct LiveShip {
    /// Rigid-body voxel hull and kinematics.
    pub body: VoxelBody,
    /// Thrusters, fuel tanks, wings, control seats, and SAS controller.
    pub assembly: ShipAssembly,
}

/// Complete Pilot Flight HUD snapshot derived from the active boarded spacecraft.
#[derive(Debug, Clone, PartialEq)]
pub struct PilotHudBundle {
    /// Underlying `cosmos-physics` pilot HUD view-model.
    pub view_model: PilotHudViewModel,
    /// Dominant planet / SOI name.
    pub planet_name: String,
    /// Nearest destination planet name and surface distance in kilometres.
    pub target_planet: Option<(String, f64)>,
    /// Radial climb/descent speed in `m/s`.
    pub vertical_speed_m_s: f64,
    /// Ratio of orbital speed to circular orbital speed at the current radius.
    pub orbital_velocity_ratio: Option<f64>,
}

/// Result of a GPU or CPU interaction ray-probe query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InteractionProbeResult {
    /// Target voxel struck by the probe, if within range.
    pub hit: Option<InteractionTarget>,
}

/// Coordinates of the currently open machine control panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MachinePanelState {
    /// World coordinates of the inspected machine voxel.
    pub pos: WorldPos,
}

/// Active voxel building brush and mirror symmetry settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildToolState {
    /// Shape and dimensions of the voxel brush.
    pub brush: BuildBrush,
    /// Optional mirror plane applied around placement/break targets.
    pub symmetry: Option<MirrorPlane>,
}

/// Inclusive two-corner world-space bounds for blueprint capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlueprintSelection {
    /// First corner selected by the player.
    pub start: WorldPos,
    /// Opposite corner selected by the player.
    pub end: WorldPos,
}

/// UI snapshot of the current blueprint selection bounds and validity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlueprintSelectionSnapshot {
    /// First corner selected by the player.
    pub start: WorldPos,
    /// Opposite corner selected by the player.
    pub end: WorldPos,
    /// Axis-aligned extents `[x, y, z]` in voxels.
    pub size: [u16; 3],
    /// Whether the selection fits within the maximum blueprint dimensions.
    pub capturable: bool,
}

impl Default for BuildToolState {
    fn default() -> Self {
        Self {
            brush: BuildBrush::point(),
            symmetry: None,
        }
    }
}

impl BuildToolState {
    fn validate_brush(brush: BuildBrush) {
        assert!(
            (1..=MAX_BUILD_BRUSH_DIMENSION).contains(&brush.primary),
            "build brush primary dimension {} exceeds supported range 1..={MAX_BUILD_BRUSH_DIMENSION}",
            brush.primary
        );
        assert!(
            (1..=MAX_BUILD_BRUSH_DIMENSION).contains(&brush.secondary),
            "build brush secondary dimension {} exceeds supported range 1..={MAX_BUILD_BRUSH_DIMENSION}",
            brush.secondary
        );
    }

    fn set_brush(&mut self, brush: BuildBrush) {
        Self::validate_brush(brush);
        self.brush = match brush.shape {
            BrushShape::Point => BuildBrush::point(),
            BrushShape::Line => BuildBrush::line(brush.primary),
            BrushShape::Plane => BuildBrush {
                shape: BrushShape::Plane,
                primary: brush.primary,
                secondary: 1,
            },
            BrushShape::Box => BuildBrush::cuboid(brush.primary, brush.secondary),
            BrushShape::Sphere => BuildBrush::sphere(brush.primary),
            BrushShape::Cylinder => BuildBrush::cylinder(brush.primary, brush.secondary),
        };
    }
}

fn blueprint_bounds(selection: BlueprintSelection) -> (WorldPos, WorldPos) {
    (
        WorldPos {
            x: selection.start.x.min(selection.end.x),
            y: selection.start.y.min(selection.end.y),
            z: selection.start.z.min(selection.end.z),
        },
        WorldPos {
            x: selection.start.x.max(selection.end.x),
            y: selection.start.y.max(selection.end.y),
            z: selection.start.z.max(selection.end.z),
        },
    )
}

fn blueprint_selection_size(selection: BlueprintSelection) -> [u16; 3] {
    let (min, max) = blueprint_bounds(selection);
    [
        u16::try_from(max.x - min.x + 1).expect("blueprint width overflowed u16"),
        u16::try_from(max.y - min.y + 1).expect("blueprint height overflowed u16"),
        u16::try_from(max.z - min.z + 1).expect("blueprint depth overflowed u16"),
    ]
}

fn chat_targets_local_player(requested_player: &str, sender: &str) -> bool {
    requested_player == sender || requested_player.eq_ignore_ascii_case("self")
}

/// Recipe entry displayed inside the machine panel UI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachinePanelRecipeSnapshot {
    /// Numeric recipe identifier.
    pub id: RecipeId,
    /// Localization/display name of the recipe.
    pub name: String,
}

/// Item stack summary shown in a machine panel buffer slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachinePanelBufferEntrySnapshot {
    /// Item name key.
    pub name: String,
    /// Stack quantity.
    pub count: u16,
    /// Remaining durability percentage (`0..=100`) if the item is durable.
    pub durability_percent: Option<u8>,
}

/// Complete view model for the currently open machine control panel.
#[derive(Debug, Clone, PartialEq)]
pub struct MachinePanelSnapshot {
    /// World position of the open machine.
    pub pos: WorldPos,
    /// Material name key of the machine.
    pub machine_name: String,
    /// Current machine operational status.
    pub status: MachineStatus,
    /// Currently selected recipe, if any.
    pub recipe: Option<RecipeId>,
    /// All recipes compatible with this machine.
    pub recipes: Vec<MachinePanelRecipeSnapshot>,
    /// Current recipe progress percentage (`0..=100`).
    pub progress_percent: u8,
    /// Available power satisfaction percentage (`0..=100`).
    pub power_percent: u8,
    /// Connected power grid supply in watts (`W`).
    pub grid_supply_watts: f32,
    /// Connected power grid demand in watts (`W`).
    pub grid_demand_watts: f32,
    /// Connected power grid satisfaction fraction (`0.0..=1.0`).
    pub grid_satisfaction: f32,
    /// Internal machine temperature in kelvin.
    pub temperature_kelvin: u16,
    /// Items queued in the machine's input buffer.
    pub input_buffer: Vec<MachinePanelBufferEntrySnapshot>,
    /// Items produced into the machine's output buffer.
    pub output_buffer: Vec<MachinePanelBufferEntrySnapshot>,
    /// Name key of the item currently held in the player's selected slot.
    pub selected_item_name: String,
    /// Whether the currently selected item can be inserted into this machine.
    pub can_insert_selected: bool,
    /// Whether at least one output item can be extracted from this machine.
    pub can_extract_output: bool,
}

/// Signal channel and strength sampled by the signal probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetSignalSnapshot {
    /// Signal channel index.
    pub channel: u8,
    /// Signal strength value.
    pub strength: u8,
}

/// Machine telemetry sampled by the signal probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetMachineDiagnosticsSnapshot {
    /// Operational status of the targeted machine.
    pub status: MachineStatus,
    /// Active recipe name, or empty when no recipe is selected.
    pub recipe_name: String,
    /// Current recipe progress percentage (`0..=100`).
    pub progress_percent: u8,
    /// Power satisfaction percentage (`0..=100`).
    pub power_percent: u8,
    /// Effective power delivered in milliwatts.
    pub power_supply_milliwatts: u32,
    /// Nominal power demand in milliwatts.
    pub power_demand_milliwatts: u32,
    /// Machine temperature in kelvin.
    pub temperature_kelvin: u16,
}

/// Logistics node telemetry sampled by the signal probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetLogisticsDiagnosticsSnapshot {
    /// Logistics block kind (`belt`, `sorter`, `container`, `pipe`, `pump`, `hopper`).
    pub kind_name: &'static str,
    /// Transport direction for directional logistics blocks such as belts.
    pub direction: Option<Direction>,
    /// Belt speed quantized in tenths of voxels per second.
    pub speed_tenths: Option<u16>,
    /// Filtered material name for sorters, if configured.
    pub filter_name: Option<String>,
    /// Total slot/item capacity for containers.
    pub capacity: Option<u16>,
    /// Total item count stored in containers.
    pub stored_items: Option<u16>,
    /// Whether the logistics block currently has power.
    pub powered: bool,
    /// Whether a pipe restricts transport to fluids only.
    pub fluid_only: Option<bool>,
    /// Pump transfer rate quantized in tenths of units per second.
    pub rate_tenths: Option<u16>,
}

/// Combined diagnostics overlay produced when probing a target with a signal probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetDiagnosticsSnapshot {
    /// Probed world voxel position.
    pub pos: WorldPos,
    /// Signal state at `pos`, if present.
    pub signal: Option<TargetSignalSnapshot>,
    /// Machine diagnostics at `pos`, if present.
    pub machine: Option<TargetMachineDiagnosticsSnapshot>,
    /// Logistics diagnostics at `pos`, if present.
    pub logistics: Option<TargetLogisticsDiagnosticsSnapshot>,
}

/// Telemetry snapshot displayed in the client debug overlay.
#[derive(Debug, Clone, PartialEq)]
pub struct DebugOverlaySnapshot {
    /// Player voxel coordinates.
    pub player_position: WorldPos,
    /// Name key of the biome under the player.
    pub biome_name: String,
    /// Estimated ambient light level (`0.0..=1.0`).
    pub light_level: f32,
    /// Approximate ambient temperature in kelvin.
    pub temperature_kelvin: f32,
    /// Total active entities and stateful block actors tracked by the session.
    pub entity_count: usize,
}

impl InGameSession {
    /// Creates a new local singleplayer or host session on `active_planet`.
    ///
    /// # Panics
    ///
    /// Panics if `active_planet.spawn_point` is `None`, if the script runtime or
    /// authoritative simulation fails to initialize, or if no starting fauna can
    /// be spawned on the planet.
    #[must_use]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn new(
        world: GameWorld,
        mut active_planet: PlanetDef,
        game_mode: GameMode,
        items: ItemRegistry,
        materials: MaterialRegistry,
        machines: MachineRegistry,
        recipes: RecipeRegistry,
        achievements: AchievementRegistry,
    ) -> Self {
        let quickbar = starter_quickbar();
        let mut inventory = starter_inventory(&items, &materials, &active_planet);
        // Deduplicate duplicate water_block stacks inserted when `active_planet.sea_material`
        // equals `water`, replacing the duplicate hotbar slot with starter `berry_ration`.
        if let Some(water_item) = materials
            .id_of("water")
            .and_then(|mat| items.item_for_material(mat))
        {
            let mut seen_water = false;
            for slot_index in 0..HOTBAR_SIZE {
                if inventory
                    .slots()
                    .get(slot_index)
                    .and_then(|s| s.stack)
                    .is_some_and(|st| st.item == water_item)
                {
                    if seen_water {
                        let replacement =
                            items
                                .get_by_name("berry_ration")
                                .map(|(item, def)| ItemStack {
                                    item,
                                    count: 4,
                                    durability: def.default_durability(),
                                });
                        inventory.set_slot(slot_index, replacement);
                    } else {
                        seen_water = true;
                    }
                }
            }
        }
        if let Some((item, def)) = items.get_by_name("service_robot_unit") {
            insert_stack(
                &mut inventory,
                &items,
                ItemStack {
                    item,
                    count: 1,
                    durability: def.default_durability(),
                },
            );
        }
        let spawn = active_planet
            .spawn_point
            .expect("in-game sessions require a planet spawn point");
        let spawn = resolve_clear_spawn_stand(&world, spawn);
        active_planet.spawn_point = Some(spawn);
        let starter_planet_name = active_planet.name.clone();
        let mut visited_planets = FxHashSet::default();
        visited_planets.insert(starter_planet_name.clone());
        let crops = cosmos_compiled_assets::crops();
        let script_validator = ScriptValidator::new().expect("create local script validator");
        let script_runtime = ScriptRuntime::new(script_validator.engine().clone());
        let simulation =
            AuthoritativeSimulation::new(&materials).expect("init authoritative simulation");
        let power_bindings = Self::default_power_bindings(&materials);
        let equipment = Self::starter_equipment_loadout(&items);
        let mut session = Self {
            world,
            simulation,
            sim_config: SimulationConfig::default(),
            active_planet,
            planets: cosmos_compiled_assets::planets(),
            game_mode,
            items,
            materials,
            machines,
            recipes,
            crops,
            player: PlayerActorState::new(spawn),
            player_eye: None,
            next_actor_id: 1,
            machine_blocks: FxHashMap::default(),
            mechanical_blocks: FxHashMap::default(),
            processor_thrusters: FxHashMap::default(),
            processor_orbits: FxHashMap::default(),
            processor_radios: FxHashMap::default(),
            processor_disks: FxHashMap::default(),
            logistics_blocks: FxHashMap::default(),
            processor_blocks: FxHashMap::default(),
            signal_state: SignalNetworkState::default(),
            agriculture: FxHashMap::default(),
            creatures: FxHashMap::default(),
            robots: FxHashMap::default(),
            script_runtime,
            script_validator,
            script_editor: None,
            next_script_id: 1,
            achievements,
            progress: PlayerAchievements::new(),
            placed_voxels: FxHashSet::default(),
            quickbar,
            quickbar_index: 0,
            inventory,
            target: None,
            build_tool: BuildToolState::default(),
            blueprint_selection: None,
            active_blueprint: None,
            blueprint_name: "blueprint".to_owned(),
            chat: ChatState::new(),
            player_roster: FxHashMap::default(),
            remote_identity_code: None,
            remote_player_id: None,
            toasts: VecDeque::new(),
            pending_packets: Vec::new(),
            pending_break_faces: VecDeque::new(),
            break_effects: Vec::new(),
            pending_client_packets: Vec::new(),
            server_mode: ServerModeKind::Singleplayer,
            stats: Self::initial_stats(game_mode),
            player_stats: PlayerStats::default(),
            equipment,
            death_state: None,
            death_count: 0,
            respawn_fade_seconds: 0.0,
            pending_respawn: None,
            scent_trail: VecDeque::new(),
            machine_panel: None,
            crafting_station: None,
            mining: MiningSession::default(),
            falling_blocks: FallingBlockSystem::new(),
            power_bindings,
            machine_work_accums: FxHashMap::default(),
            ships: Vec::new(),
            next_ship_body_id: 1,
            boarding: BoardingState::OnFoot,
            bed_respawn_point: None,
            starter_planet_name,
            last_space_pos: None,
            space_travel_distance_accum_m: 0.0,
            has_left_atmosphere: false,
            visited_planets,
            world_tick: crate::world_time::NEW_WORLD_TICK,
            remote_input_tick: 0,
            remote_prediction: PredictionHistory::new(),
            remote_swim: RemoteSwim::default(),
            pending_remote_authoritative_ticks: VecDeque::new(),
        };
        session.record_player_scent(spawn);
        session.populate_habitat(true);
        session
    }

    #[must_use]
    fn initial_stats(game_mode: GameMode) -> SurvivalStats {
        match game_mode {
            GameMode::Survival | GameMode::Educational | GameMode::Adventure => {
                SurvivalStats::default()
            }
            GameMode::Creative => SurvivalStats {
                health: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
                hunger: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
                oxygen: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
                body_temperature: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
                radiation: SurvivalMeter::new(0),
            },
        }
    }

    #[must_use]
    fn starter_equipment_loadout(items: &ItemRegistry) -> EquipmentLoadout {
        let suit = items.get_by_name("explorer_suit").map(|(id, _)| {
            EquippedPiece::new(
                ItemStack {
                    item: id,
                    count: 1,
                    durability: Some(250),
                },
                SuitEquipStats {
                    armor: 2.0,
                    insulation_k: 10.0,
                    radiation_shielding: 0.05,
                    ..SuitEquipStats::default()
                },
                250,
            )
        });
        let boots = items.get_by_name("explorer_boots").map(|(id, _)| {
            EquippedPiece::new(
                ItemStack {
                    item: id,
                    count: 1,
                    durability: Some(250),
                },
                SuitEquipStats {
                    armor: 1.0,
                    insulation_k: 4.0,
                    fall_mitigation: 0.1,
                    ..SuitEquipStats::default()
                },
                250,
            )
        });
        EquipmentLoadout {
            suit,
            boots,
            ..EquipmentLoadout::default()
        }
    }

    /// Returns read-only access to the active game world.
    #[must_use]
    pub const fn world(&self) -> &GameWorld {
        &self.world
    }

    /// Returns mutable access to the active game world.
    #[must_use]
    pub const fn world_mut(&mut self) -> &mut GameWorld {
        &mut self.world
    }

    /// Returns the definition of the currently loaded planet.
    #[must_use]
    pub const fn active_planet(&self) -> &PlanetDef {
        &self.active_planet
    }

    /// Returns the active game mode.
    #[must_use]
    pub const fn game_mode(&self) -> GameMode {
        self.game_mode
    }

    /// Switches the session's active game mode and resets survival meters to match.
    pub fn set_game_mode(&mut self, game_mode: GameMode) {
        self.game_mode = game_mode;
        self.stats = Self::initial_stats(game_mode);
        if game_mode == GameMode::Creative {
            self.death_state = None;
            self.player_stats = PlayerStats::default();
            self.player.body = PlayerActorState::new(self.player_position()).body;
        }
    }

    /// Returns the material registry used by this session.
    #[must_use]
    pub const fn materials(&self) -> &MaterialRegistry {
        &self.materials
    }

    /// Returns the item registry used by this session.
    #[must_use]
    pub const fn items(&self) -> &ItemRegistry {
        &self.items
    }

    /// Returns the inventory slot indices bound to the quickbar.
    #[must_use]
    pub const fn quickbar(&self) -> &[usize; QUICKBAR_SIZE] {
        &self.quickbar
    }

    /// Returns the currently selected quickbar slot index (`0..QUICKBAR_SIZE`).
    #[must_use]
    pub const fn selected_slot(&self) -> usize {
        self.quickbar_index
    }

    /// Returns the material ID associated with the selected quickbar item, or `0` if none.
    #[must_use]
    pub fn selected_material(&self) -> MaterialId {
        self.selected_item()
            .and_then(|stack| self.items.material_of(stack.item))
            .unwrap_or(0)
    }

    /// Returns the item stack in the currently selected quickbar slot, if occupied.
    #[must_use]
    pub fn selected_item(&self) -> Option<ItemStack> {
        let slot = self.quickbar[self.quickbar_index];
        self.inventory
            .slots()
            .get(slot)
            .and_then(|entry| entry.stack)
    }

    /// Returns the name key of the selected item, or `"empty"` if the slot is empty.
    #[must_use]
    pub fn selected_item_name(&self) -> &str {
        self.selected_item()
            .and_then(|stack| self.items.name_of(stack.item))
            .unwrap_or("empty")
    }

    #[must_use]
    fn signal_probe_selected(&self) -> bool {
        self.selected_item().is_some_and(|stack| {
            stack.item
                == self
                    .items
                    .get_by_name("signal_probe")
                    .expect("items.toml must define signal_probe")
                    .0
        })
    }

    /// Returns the item count in the selected quickbar slot, or `0` if empty.
    #[must_use]
    pub fn selected_item_stack_count(&self) -> u16 {
        self.selected_item().map_or(0, |stack| stack.count)
    }

    /// Returns read-only access to the open processor script editor state, if any.
    #[must_use]
    pub const fn script_editor(&self) -> Option<&ScriptEditorState> {
        self.script_editor.as_ref()
    }

    /// Returns mutable access to the open processor script editor state, if any.
    #[must_use]
    pub const fn script_editor_mut(&mut self) -> Option<&mut ScriptEditorState> {
        self.script_editor.as_mut()
    }

    /// Returns whether the processor attached to the open script editor is powered.
    ///
    /// # Panics
    ///
    /// Panics if the open script editor references a position missing from `processor_blocks`.
    #[must_use]
    pub fn script_editor_powered(&self) -> Option<bool> {
        let editor = self.script_editor.as_ref()?;
        Some(
            self.processor_blocks
                .get(&editor.pos)
                .unwrap_or_else(|| panic!("missing processor block state at {:?}", editor.pos))
                .machine
                .state
                .powered,
        )
    }

    /// Returns read-only access to the player's inventory.
    #[must_use]
    pub const fn inventory(&self) -> &Inventory {
        &self.inventory
    }

    /// Handles a left click on inventory slot `slot_index` (pick up, merge, or swap with cursor).
    pub fn inventory_click_slot(&mut self, slot_index: usize) {
        self.inventory.click_slot(&self.items, slot_index);
    }

    /// Handles a right click on inventory slot `slot_index` (split stack or place a single unit).
    pub fn inventory_right_click_slot(&mut self, slot_index: usize) {
        self.inventory.right_click_slot(&self.items, slot_index);
    }

    /// Quick-moves the stack in `slot_index` between hotbar and backpack slots.
    pub fn inventory_quick_move_slot(&mut self, slot_index: usize) {
        self.inventory.quick_move_slot(&self.items, slot_index);
    }

    /// Returns any held cursor stack back into the inventory when closing the inventory UI.
    pub fn inventory_close_cleanup(&mut self) {
        self.inventory.return_cursor_to_inventory(&self.items);
    }

    /// In Creative mode, takes a full stack of `item` onto the cursor (or inserts directly
    /// into inventory/hotbar when `quick_insert` is true).
    pub fn inventory_creative_take(&mut self, item: cosmos_core::item::ItemId, quick_insert: bool) {
        if self.game_mode != GameMode::Creative {
            return;
        }
        let Some(def) = self.items.get(item) else {
            return;
        };
        let stack = ItemStack {
            item,
            count: def.max_stack,
            durability: def.default_durability(),
        };
        if quick_insert {
            let _ = self.inventory.insert_stack(&self.items, stack);
        } else {
            self.inventory.set_cursor(Some(stack));
        }
    }

    /// In Creative mode, clears any item stack currently held on the cursor.
    pub fn inventory_creative_clear_cursor(&mut self) {
        if self.game_mode == GameMode::Creative {
            self.inventory.set_cursor(None);
        }
    }

    /// Returns the active machine panel target, if open.
    #[must_use]
    pub const fn machine_panel(&self) -> Option<MachinePanelState> {
        self.machine_panel
    }

    /// Closes the currently open machine panel, if any.
    pub const fn close_machine_panel(&mut self) {
        self.machine_panel = None;
    }

    /// Opens the machine or generator control panel for the block at `pos`, returning `false`
    /// if the block does not expose a machine/generator panel.
    pub fn open_machine_panel(&mut self, pos: WorldPos) -> bool {
        let world_material = self.world.get_voxel_lazy(pos).material;
        if !self.is_machine_panel_material(world_material) {
            return false;
        }
        self.crafting_station = None;
        if self
            .machine_blocks
            .get(&pos)
            .is_none_or(|existing| existing.actor.material != world_material)
        {
            let state = self.default_machine_state(pos, world_material);
            self.machine_blocks.insert(pos, state);
        }
        let _ = attach_voxel_to_power_grid(
            pos,
            world_material,
            &self.power_bindings,
            &self.materials,
            &self.machines,
            &mut self.simulation.power_grid,
        );
        self.machine_panel = Some(MachinePanelState { pos });
        true
    }

    /// Returns the currently open crafting station modal state, if any.
    #[must_use]
    pub const fn crafting_station(&self) -> Option<CraftingStationState> {
        self.crafting_station
    }

    /// Closes the currently open crafting station modal, if any.
    pub const fn close_crafting_station(&mut self) {
        self.crafting_station = None;
    }

    /// Opens the crafting modal for a placed `workbench` (38), `assembler` (44), or
    /// `printer_3d` (45) at `pos`, returning `false` if `pos` is not a crafting station.
    pub fn open_crafting_station(&mut self, pos: WorldPos) -> bool {
        let world_material = self.world.get_voxel_lazy(pos).material;
        if !self.is_crafting_station_material(world_material) {
            return false;
        }
        self.machine_panel = None;
        if self
            .machine_blocks
            .get(&pos)
            .is_none_or(|existing| existing.actor.material != world_material)
            && self.machines.get_by_material(world_material).is_some()
        {
            let state = self.default_machine_state(pos, world_material);
            self.machine_blocks.insert(pos, state);
        }
        let _ = attach_voxel_to_power_grid(
            pos,
            world_material,
            &self.power_bindings,
            &self.materials,
            &self.machines,
            &mut self.simulation.power_grid,
        );
        self.crafting_station = Some(CraftingStationState {
            pos,
            station_material: world_material,
        });
        true
    }

    /// Builds headless recipe entries for `station_material` (`0` = hand-crafting in inventory,
    /// `38` = workbench, `44` = assembler, `45` = 3D printer).
    #[must_use]
    pub fn crafting_recipe_snapshots(
        &self,
        station_material: MaterialId,
    ) -> Vec<CraftingRecipeSnapshot> {
        let station_powered = self.crafting_station_is_powered(station_material);
        self.recipes
            .for_machine_material(station_material)
            .map(|(recipe_id, recipe)| {
                let inputs = recipe
                    .inputs
                    .iter()
                    .map(|slot| {
                        let key = slot.item.as_deref().map_or_else(
                            || {
                                self.materials
                                    .name_of(slot.material)
                                    .unwrap_or("unknown")
                                    .to_owned()
                            },
                            ToOwned::to_owned,
                        );
                        let have = u32::from(slot.count_in_inventory(&self.inventory, &self.items));
                        let need = u32::from(slot.count);
                        (key, have, need)
                    })
                    .collect();
                let (output_key, output_count) = recipe.outputs.first().map_or_else(
                    || (recipe.name.as_ref().to_owned(), 1),
                    |slot| {
                        let key = slot.item.as_deref().map_or_else(
                            || {
                                self.materials
                                    .name_of(slot.material)
                                    .unwrap_or_else(|| recipe.name.as_ref())
                                    .to_owned()
                            },
                            ToOwned::to_owned,
                        );
                        (key, slot.count)
                    },
                );
                let has_ingredients = recipe.can_craft_from_inventory(&self.inventory, &self.items);
                CraftingRecipeSnapshot {
                    recipe_id,
                    name: recipe.name.as_ref().to_owned(),
                    category: Self::classify_recipe_category(recipe.name.as_ref(), &output_key),
                    inputs,
                    output_key,
                    output_count,
                    craftable: has_ingredients && station_powered,
                    station_powered,
                    station_material,
                }
            })
            .collect()
    }

    /// Executes `recipe_id` against player inventory (for hand-crafting or an open crafting
    /// station), enforcing station electrical power for powered assemblers/printers and
    /// firing progression achievements.
    pub fn craft_recipe(&mut self, recipe_id: RecipeId) -> bool {
        let Some(recipe) = self.recipes.get(recipe_id).cloned() else {
            return false;
        };
        if !recipe.is_hand_craftable() {
            let Some(station) = self.crafting_station else {
                return false;
            };
            if station.station_material != recipe.machine_material {
                return false;
            }
            if !self.crafting_station_is_powered(station.station_material) {
                self.push_system_message("Crafting station requires power");
                return false;
            }
        }
        if !recipe.craft_in_inventory(&mut self.inventory, &self.items) {
            return false;
        }
        self.apply_craft_achievements(&recipe);
        if self.crafting_station.is_some_and(|station| {
            self.machines
                .get_by_material(station.station_material)
                .is_some_and(|def| def.base_power_watts > 0.0)
        }) {
            self.apply_event("automation_line", 1);
        }
        self.push_system_message(format!("Crafted {}", recipe.name));
        true
    }

    /// Returns the active [`MiningSession`] progress state.
    #[must_use]
    pub const fn mining_session(&self) -> MiningSession {
        self.mining
    }

    /// Resets any in-progress Survival mining session timer.
    pub const fn reset_mining(&mut self) {
        self.mining.reset();
    }

    /// Advances continuous tool-tier- and hardness-gated mining against the current target
    /// voxel by `dt_seconds` (instant break in Creative mode).
    pub fn step_mining_target(&mut self, dt_seconds: f32) -> MineOutcome {
        let Some(target) = self.target else {
            self.mining.reset();
            return MineOutcome::EmptyTarget;
        };
        if !can_interact_with(&self.player, target.hit) {
            self.mining.reset();
            return MineOutcome::OutOfRange;
        }
        if self.game_mode == GameMode::Creative
            || self.is_remote()
            || self.creature_id_at(target.hit).is_some()
        {
            self.mining.reset();
            let before_mat = self.world.get_voxel_lazy(target.hit).material;
            if self.break_target() {
                return MineOutcome::Harvested {
                    pos: target.hit,
                    material: before_mat,
                    harvested_item: self.items.item_for_material(before_mat),
                    tool_broke: false,
                    remaining_durability: self.selected_item().and_then(|s| s.durability),
                };
            }
            return MineOutcome::EmptyTarget;
        }
        let voxel = self.world.get_voxel_lazy(target.hit);
        if voxel.material == 0 {
            self.mining.reset();
            return MineOutcome::EmptyTarget;
        }
        let Some(mat_def) = self.materials.get(voxel.material) else {
            self.mining.reset();
            return MineOutcome::EmptyTarget;
        };
        if mat_def.phase_at_293k != Phase::Solid {
            self.mining.reset();
            return MineOutcome::EmptyTarget;
        }
        let (tool_tier, tool_efficiency) = self.selected_mining_tool();
        let required_tier = Self::survival_required_tier(mat_def.hardness);
        if tool_tier < required_tier {
            self.mining.reset();
            return MineOutcome::InsufficientTier {
                required_tier,
                tool_tier,
                material_hardness: mat_def.hardness,
            };
        }
        let arm_scale = self.mining_arm_speed_scale();
        let required =
            compute_mine_time_seconds(mat_def.hardness, tool_efficiency, tool_tier, arm_scale);
        if self.mining.target != Some(target.hit) {
            self.mining.target = Some(target.hit);
            self.mining.elapsed_seconds = 0.0;
        }
        self.mining.required_seconds = required;
        self.mining.elapsed_seconds += dt_seconds.max(0.0);
        if self.mining.elapsed_seconds + 1e-5 < required {
            return MineOutcome::InProgress {
                pos: target.hit,
                progress_fraction: self.mining.progress_fraction(),
            };
        }
        let broken_material = voxel.material;
        let had_tool = self.selected_item().and_then(|s| s.durability).is_some();
        self.mining.reset();
        if !self.break_target() {
            return MineOutcome::EmptyTarget;
        }
        let remaining_durability = self.selected_item().and_then(|s| s.durability);
        MineOutcome::Harvested {
            pos: target.hit,
            material: broken_material,
            harvested_item: self.items.item_for_material(broken_material),
            tool_broke: had_tool && remaining_durability.is_none(),
            remaining_durability,
        }
    }

    /// Eats one unit of the currently selected consumable item (e.g. `berry_ration`),
    /// restoring survival hunger and decrementing the hotbar stack.
    pub fn consume_selected_item(&mut self) -> bool {
        let Some(selected) = self.selected_item() else {
            return false;
        };
        let ItemKind::Consumable { effect } = self.items[selected.item].kind else {
            return false;
        };
        match effect {
            ConsumableEffect::RestoreHealth(amount) => {
                self.player_stats.health = (self.player_stats.health + f32::from(amount))
                    .clamp(0.0, self.player_stats.max_health);
            }
            ConsumableEffect::RestoreHunger(amount) => {
                self.player_stats.hunger =
                    (self.player_stats.hunger + f32::from(amount)).clamp(0.0, 100.0);
            }
            ConsumableEffect::RestoreOxygen(amount) => {
                self.player_stats.oxygen =
                    (self.player_stats.oxygen + f32::from(amount)).clamp(0.0, 100.0);
            }
        }
        if self.game_mode != GameMode::Creative {
            let slot_index = self.quickbar[self.quickbar_index];
            let next_stack = if selected.count > 1 {
                Some(ItemStack {
                    count: selected.count - 1,
                    ..selected
                })
            } else {
                None
            };
            self.inventory.set_slot(slot_index, next_stack);
        }
        self.sync_survival_meters();
        true
    }

    /// Returns read-only access to airborne continuous falling granular blocks.
    #[must_use]
    pub const fn falling_blocks(&self) -> &FallingBlockSystem {
        &self.falling_blocks
    }

    /// Advances airborne continuous falling granular blocks by `dt_seconds` and settles
    /// blocks that land on solid or liquid support back into `VoxelWorld`.
    pub fn step_falling_blocks(&mut self, dt_seconds: f32) -> FallingStepStats {
        self.falling_blocks
            .step(self.world.voxels_mut(), &self.materials, dt_seconds)
    }

    /// Collects render snapshots for all currently airborne falling granular blocks.
    #[must_use]
    pub fn falling_block_snapshots(&self) -> Vec<FallingBlockSnapshot> {
        self.falling_blocks.snapshots()
    }

    /// Returns an immutable snapshot of the authoritative electrical power grid.
    #[must_use]
    pub fn power_grid_snapshot(&self) -> PowerGridSnapshot {
        PowerGridSnapshot::from_grid(&self.simulation.power_grid)
    }

    /// Returns the electrical satisfaction ratio (`0.0..=1.0`) for a consumer at `pos`.
    #[must_use]
    pub fn power_satisfaction_at(&self, pos: WorldPos) -> f32 {
        self.simulation.power_grid.satisfaction_at(pos)
    }

    /// Fuels a placed combustion generator at `pos` with `count` units of `item_id` (supporting
    /// `ItemKind::Fuel` items such as `coal_chunk` / `rocket_fuel_cell` as well as `wood_block`).
    pub fn fuel_generator_at(&mut self, pos: WorldPos, item_id: ItemId, count: u16) -> bool {
        if count == 0 {
            return false;
        }
        let world_material = self.world.get_voxel_lazy(pos).material;
        if Some(world_material) != self.materials.id_of("generator") {
            return false;
        }
        let Some(joules_per_unit) = self.generator_fuel_joules_for_item(item_id) else {
            return false;
        };
        let _ = attach_voxel_to_power_grid(
            pos,
            world_material,
            &self.power_bindings,
            &self.materials,
            &self.machines,
            &mut self.simulation.power_grid,
        );
        let Some(generator) = self.simulation.power_grid.generators.get_mut(&pos) else {
            return false;
        };
        if matches!(generator.kind, GeneratorKind::Solar { .. }) {
            return false;
        }
        let extracted = if self.game_mode == GameMode::Creative {
            count
        } else {
            self.inventory.extract_item(item_id, count)
        };
        if extracted == 0 {
            return false;
        }
        generator.insert_fuel(joules_per_unit * f32::from(extracted));
        generator.enabled = true;
        self.simulation
            .active_chunks
            .activate(cosmos_simulate::SimKind::Signal, pos.to_chunk_and_local().0);
        true
    }

    /// Returns all planets in the solar system as a owned vector (for `ChunkStreamer::new_solar_system`).
    #[must_use]
    pub fn all_planets(&self) -> Vec<PlanetDef> {
        self.planets.iter().cloned().collect()
    }

    /// Returns the current bed respawn override if the player has used a bed block.
    #[must_use]
    pub const fn bed_respawn_point(&self) -> Option<WorldPos> {
        self.bed_respawn_point
    }

    /// Returns the player's current ship boarding state (`OnFoot` or `Seated`).
    #[must_use]
    pub const fn boarding_state(&self) -> BoardingState {
        self.boarding
    }

    /// Returns the active player input focus (`PlayerMovement` or `FlightControl`).
    #[must_use]
    pub const fn input_focus(&self) -> InputFocus {
        self.boarding.input_focus()
    }

    /// Returns read-only access to all live assembled voxel ships.
    #[must_use]
    pub fn ships(&self) -> &[LiveShip] {
        &self.ships
    }

    /// Returns mutable access to all live assembled voxel ships.
    pub fn ships_mut(&mut self) -> &mut [LiveShip] {
        &mut self.ships
    }

    /// Returns references to all live ship [`VoxelBody`] instances for [`crate::ship_render::ShipRenderBridge`].
    #[must_use]
    pub fn live_ship_bodies(&self) -> Vec<&VoxelBody> {
        self.ships.iter().map(|ship| &ship.body).collect()
    }

    /// Assembles a connected voxel spacecraft rooted at the `control_seat` block at `seat_world_pos`,
    /// detaches its voxels from `VoxelWorld`, spawns a live ship, and boards the player into its seat.
    ///
    /// # Errors
    ///
    /// Propagates [`FlightError`] if `seat_world_pos` is not a control seat, the connected craft
    /// is too large, or boarding fails.
    pub fn assemble_and_board_ship(
        &mut self,
        seat_world_pos: WorldPos,
    ) -> Result<u64, FlightError> {
        let config = self.ship_material_config();
        let body_id = self.next_ship_body_id;
        let (mut body, mut assembly, detached_positions) = assemble_ship_from_world(
            self.world.voxels(),
            seat_world_pos,
            &config,
            &self.materials,
            body_id,
        )?;
        self.next_ship_body_id = self.next_ship_body_id.wrapping_add(1).max(1);

        let has_main_thruster = assembly
            .thrusters
            .iter()
            .any(|thruster| thruster.kind == ThrusterKind::Main);
        let mut modified_assembly = if assembly.fuel_tanks.is_empty()
            && (has_main_thruster || self.game_mode == GameMode::Creative)
        {
            let reserve_kg = if self.game_mode == GameMode::Creative {
                1_000.0
            } else {
                250.0
            };
            assembly.add_fuel_tank(FuelTank::new(
                WorldPos { x: 0, y: 0, z: 0 },
                reserve_kg,
                reserve_kg,
            ));
            let _ = assembly.sync_mass_properties(&mut body, &self.materials);
            true
        } else {
            false
        };

        let wet_weight_n = body.mass.max(500.0) * STANDARD_GRAVITY_M_S2;
        if has_main_thruster && assembly.forward_axis_local.y < 0.5 {
            // Horizontal craft (thrusters placed alongside the seat) still respond to `Space Up`
            // with balanced vertical VTOL liftoff thrust through the center of mass (`+Y`).
            let vtol_thrust_n = (wet_weight_n * 2.2).max(25_000.0);
            if let Ok(mut vtol) = ThrusterBlock::new(
                WorldPos { x: 0, y: 0, z: 0 },
                assembly.up_axis_local,
                vtol_thrust_n,
                DEFAULT_ASSEMBLED_THRUSTER_ISP_S,
                ThrusterKind::Vtol,
            ) {
                vtol.local_position = body.center_of_mass;
                assembly.add_thruster(vtol);
                modified_assembly = true;
            }
        } else if !has_main_thruster && self.game_mode == GameMode::Creative {
            // Creative single-seat test craft gets an integrated vertical lifter so `Shift`/`Space`
            // always produces visible throttle and upward liftoff.
            let lift_thrust_n = (wet_weight_n * 2.5).max(30_000.0);
            if let Ok(mut lifter) = ThrusterBlock::new(
                WorldPos { x: 0, y: 0, z: 0 },
                DVec3::Y,
                lift_thrust_n,
                DEFAULT_ASSEMBLED_THRUSTER_ISP_S,
                ThrusterKind::Main,
            ) {
                lifter.local_position = body.center_of_mass;
                assembly.add_thruster(lifter);
                modified_assembly = true;
            }
        }
        if modified_assembly {
            let _ = assembly.sync_mass_properties(&mut body, &self.materials);
        }

        let (next_boarding, attachment) =
            assembly.board_seat(&body, 1, WorldPos { x: 0, y: 0, z: 0 }, self.boarding)?;
        self.boarding = next_boarding;

        for pos in detached_positions {
            let _ = self
                .world
                .set_voxel_lazy(pos, cosmos_core::voxel::Voxel::VACUUM);
            self.placed_voxels.remove(&pos);
            self.close_machine_panel_at(pos);
            self.close_crafting_station_at(pos);
            self.machine_blocks.remove(&pos);
            self.mechanical_blocks.remove(&pos);
            self.machine_work_accums.remove(&pos);
            self.simulation.power_grid.remove_node(pos);
            self.pending_packets
                .push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                    pos,
                    material: 0,
                }));
        }

        self.ships.push(LiveShip { body, assembly });
        self.set_player_voxel(dvec3_to_world_pos(attachment.world_position));
        self.machine_panel = None;
        self.crafting_station = None;
        self.script_editor = None;
        self.mining.reset();
        Ok(body_id)
    }

    /// Attempts to board the nearest unoccupied live ship control seat within `max_distance_m`.
    pub fn board_nearest_ship(&mut self, max_distance_m: f64) -> bool {
        if self.boarding.is_seated() {
            return false;
        }
        let player_pos = world_pos_center_dvec3(self.player_position());
        let mut best: Option<(usize, WorldPos, f64)> = None;
        for (idx, ship) in self.ships.iter().enumerate() {
            for seat in &ship.assembly.seats {
                if seat.occupant_player_id.is_some() {
                    continue;
                }
                let seat_world = ship.body.local_to_world(seat.seat_local_position());
                let dist = seat_world.distance(player_pos);
                if dist <= max_distance_m && best.is_none_or(|(_, _, best_d)| dist < best_d) {
                    best = Some((idx, seat.local_voxel, dist));
                }
            }
        }
        let Some((idx, seat_voxel, _)) = best else {
            return false;
        };
        let ship = &mut self.ships[idx];
        let Ok((next_boarding, attachment)) =
            ship.assembly
                .board_seat(&ship.body, 1, seat_voxel, self.boarding)
        else {
            return false;
        };
        self.boarding = next_boarding;
        self.set_player_voxel(dvec3_to_world_pos(attachment.world_position));
        self.machine_panel = None;
        self.crafting_station = None;
        self.script_editor = None;
        self.mining.reset();
        true
    }

    /// Exits the currently boarded control seat, returning the world-space exit position and
    /// velocity `(exit_pos_m, exit_vel_m_s)` for the player body. When `try_reanchor` is `true`
    /// and the ship is landed and stationary on solid terrain, re-anchors the ship back into
    /// static `VoxelWorld` blocks.
    pub fn unboard_ship(&mut self, try_reanchor: bool) -> Option<(DVec3, DVec3)> {
        let body_id = self.boarding.seated_body_id()?;
        let idx = self.ships.iter().position(|ship| ship.body.id == body_id)?;
        let (exit_pos, exit_vel) = {
            let ship = &mut self.ships[idx];
            let pose = self.boarding.world_pose(&ship.body, 1)?;
            if let Ok((next_boarding, _)) = ship.assembly.unboard_seat(&ship.body, 1) {
                self.boarding = next_boarding;
            } else {
                self.boarding = BoardingState::OnFoot;
            }
            let radial_up = self.radial_up_at(pose.world_position);
            let exit_pos = pose.world_position + radial_up * 1.6;
            (exit_pos, pose.world_velocity)
        };

        if try_reanchor {
            let can_anchor = can_anchor_to_world(
                &self.ships[idx].body,
                self.world.voxels(),
                AnchorCriteria::default(),
            );
            if can_anchor {
                let ship = self.ships.remove(idx);
                if let Ok(placed) = anchor_ship_to_world(
                    &ship.body,
                    self.world.voxels_mut(),
                    AnchorCriteria::default(),
                ) {
                    for (pos, material) in placed {
                        self.placed_voxels.insert(pos);
                        self.pending_packets.push(ServerPacket::VoxelChange(
                            cosmos_net::VoxelChange { pos, material },
                        ));
                    }
                } else {
                    self.ships.push(ship);
                }
            }
        }

        self.set_player_voxel(dvec3_to_world_pos(exit_pos));
        self.update_space_progression(exit_pos);
        Some((exit_pos, exit_vel))
    }

    /// Steps 6-DoF flight dynamics for all live ships using radial solar-system gravity and
    /// planetary atmospheres, returning the updated [`PlayerAttachment`] if seated.
    pub fn step_active_ships(
        &mut self,
        pilot_input: &FlightControlInput,
        dt_seconds: f64,
    ) -> Option<PlayerAttachment> {
        if self.ships.is_empty() || !dt_seconds.is_finite() || dt_seconds <= 0.0 {
            return None;
        }
        let (gravity, atmosphere) = self.build_solar_system_gravity_and_atmosphere();
        let clamped_dt = dt_seconds.clamp(0.0, 0.05);
        let substeps = if clamped_dt > 0.025 { 2usize } else { 1usize };
        #[allow(clippy::cast_precision_loss)]
        let sub_dt = clamped_dt / substeps as f64;
        let seated_id = self.boarding.seated_body_id();
        let default_input = FlightControlInput::default();

        for _ in 0..substeps {
            for ship in &mut self.ships {
                let input = if seated_id == Some(ship.body.id) {
                    pilot_input
                } else {
                    &default_input
                };
                let _ = ship.assembly.step_flight(
                    &mut ship.body,
                    &self.materials,
                    &gravity,
                    Some(&atmosphere),
                    input,
                    sub_dt,
                );
                if self.game_mode == GameMode::Creative {
                    for tank in &mut ship.assembly.fuel_tanks {
                        tank.propellant_kg = tank.capacity_kg;
                    }
                }
                Self::resolve_ship_terrain_contact(&mut ship.body, self.world.voxels(), &gravity);
            }
        }

        let seated_body_id = seated_id?;
        let ship = self.ships.iter().find(|s| s.body.id == seated_body_id)?;
        let attachment = self.boarding.world_pose(&ship.body, 1)?;
        self.set_player_voxel(dvec3_to_world_pos(attachment.world_position));
        self.update_space_progression(attachment.world_position);
        Some(attachment)
    }

    /// Builds the complete [`PilotHudBundle`] when the player is seated in a ship control seat.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn pilot_hud_bundle(&self) -> Option<PilotHudBundle> {
        let body_id = self.boarding.seated_body_id()?;
        let ship = self.ships.iter().find(|s| s.body.id == body_id)?;
        let world_com = ship.body.world_center_of_mass();
        let (gravity, atmosphere) = self.build_solar_system_gravity_and_atmosphere();
        let dominant_source = gravity.dominant_source(world_com)?;
        let dominant_planet = self.planet_by_gravity_id(dominant_source.id)?;
        let dominant_atmo = atmosphere.get(dominant_source.id);

        // Pick nearest non-dominant planet as navigation target.
        let mut target_pair: Option<(&PlanetDef, GravitySource, f64)> = None;
        for (idx, planet) in self.planets.iter().enumerate() {
            let pid = (idx as u64) + 1;
            if pid == dominant_source.id {
                continue;
            }
            let center = world_pos_to_dvec3(planet.center);
            let radius = planet.radius.max(1) as f64;
            let dist_m = ((center - world_com).length() - radius).max(0.0);
            if target_pair.is_none_or(|(_, _, best_d)| dist_m < best_d) {
                target_pair = Some((
                    planet,
                    GravitySource::new(pid, center, planet.mass_kg, radius),
                    dist_m,
                ));
            }
        }

        let target_source = target_pair.as_ref().map(|(_, src, _)| src);
        let view_model = PilotHudViewModel::from_ship_and_planet(
            &self.boarding,
            &ship.body,
            &ship.assembly,
            dominant_source,
            dominant_atmo,
            target_source,
        );
        let radial_dist = (world_com - dominant_source.center).length().max(1.0);
        let circular_v = (GRAVITATIONAL_CONSTANT * dominant_source.mass_kg / radial_dist).sqrt();
        let orbital_velocity_ratio = (circular_v > 1e-3
            && view_model.telemetry.terrain_altitude_m > 100.0)
            .then_some(view_model.telemetry.orbital_speed_m_s / circular_v);

        Some(PilotHudBundle {
            vertical_speed_m_s: view_model.telemetry.vertical_speed_m_s,
            view_model,
            planet_name: dominant_planet.name.clone(),
            target_planet: target_pair.map(|(p, _, dist_m)| (p.name.clone(), dist_m / 1_000.0)),
            orbital_velocity_ratio,
        })
    }

    /// Evaluates solar-system planetary SOI, atmospheric escape, space travel distance, and
    /// second-planet landing progression for `world_pos`.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn update_space_progression(&mut self, world_pos: DVec3) {
        let Some(dominant) = self.dominant_planet_at(world_pos) else {
            return;
        };
        if self.active_planet.name != dominant.name {
            self.active_planet = dominant.clone();
        }
        let dominant = &self.active_planet;
        let center = world_pos_to_dvec3(dominant.center);
        let altitude = (world_pos - center).length() - dominant.radius as f64;
        let in_space = if dominant.has_atmosphere {
            altitude > dominant.atmosphere_height as f64
        } else {
            altitude > f64::from(dominant.noise_params.amplitude) + 64.0
        };
        if in_space {
            if !self.has_left_atmosphere {
                self.has_left_atmosphere = true;
                self.apply_event("leave_atmosphere", 1);
            }
            if let Some(prev) = self.last_space_pos {
                let delta = (world_pos - prev).length();
                if delta.is_finite() && delta > 0.0 {
                    self.space_travel_distance_accum_m += delta;
                    let whole_m = self.space_travel_distance_accum_m.floor() as u64;
                    if whole_m > 0 {
                        self.space_travel_distance_accum_m -= whole_m as f64;
                        self.apply_event("travel_in_space", whole_m);
                    }
                }
            }
            self.last_space_pos = Some(world_pos);
        } else {
            self.last_space_pos = None;
            let on_surface = altitude <= f64::from(dominant.noise_params.amplitude) + 128.0;
            if on_surface && dominant.name != self.starter_planet_name {
                let first_visit = !self.visited_planets.contains(&dominant.name);
                if first_visit {
                    self.visited_planets.insert(dominant.name.clone());
                }
                self.apply_event("land_on_second_planet", 1);
                if first_visit {
                    self.apply_event("visit_planet", 1);
                }
            }
        }
    }

    /// Builds a UI snapshot for the currently open machine or generator panel, if open and valid.
    ///
    /// # Panics
    ///
    /// Panics if the open machine's material is missing from the material registry.
    #[must_use]
    pub fn machine_panel_snapshot(&mut self) -> Option<MachinePanelSnapshot> {
        let panel = self.machine_panel?;
        if !self.machine_blocks.contains_key(&panel.pos) {
            self.machine_panel = None;
            return None;
        }
        let machine = self
            .machine_blocks
            .get(&panel.pos)
            .expect("open machine panel must point to a stored machine");
        let material = machine.actor.material;
        let machine_def = self.machines.get_by_material(material);
        let machine_name = self
            .materials
            .name_of(material)
            .unwrap_or_else(|| panic!("missing machine material name {material}"))
            .to_owned();
        let recipes = self
            .recipes
            .for_machine_material(material)
            .map(|(id, recipe)| MachinePanelRecipeSnapshot {
                id,
                name: recipe.name.as_ref().to_owned(),
            })
            .collect();
        let input_buffer = machine
            .state
            .input_buffer
            .iter()
            .map(|stack| self.machine_panel_buffer_entry(*stack))
            .collect();
        let output_buffer = machine
            .state
            .output_buffer
            .iter()
            .map(|stack| self.machine_panel_buffer_entry(*stack))
            .collect();
        let (grid_supply_watts, grid_demand_watts, grid_satisfaction) =
            self.power_badge_metrics_at(panel.pos, material);
        let is_fuel_generator = Some(material) == self.materials.id_of("generator");
        let is_solar_panel = Some(material) == self.materials.id_of("solar_panel");
        let power_percent = if is_fuel_generator
            || is_solar_panel
            || machine_def.is_some_and(|def| def.base_power_watts > 0.0)
        {
            round_clamped_u8(grid_satisfaction * 100.0, 100)
        } else {
            u8::try_from(power_satisfaction_milli(machine.state.powered) / 10)
                .expect("power percentage fits in u8")
        };
        let can_insert_selected = self.selected_item().is_some_and(|selected| {
            if is_fuel_generator {
                self.generator_fuel_joules_for_item(selected.item).is_some()
            } else if is_solar_panel {
                false
            } else {
                matches!(self.items[selected.item].kind, ItemKind::Fuel { .. })
                    || machine_def.is_some_and(|def| {
                        machine.state.input_buffer.len() < usize::from(def.max_input_slots)
                    })
            }
        });
        Some(MachinePanelSnapshot {
            pos: panel.pos,
            machine_name,
            status: machine.state.status(),
            recipe: machine.state.recipe,
            recipes,
            progress_percent: round_clamped_u8(
                machine.state.progress_fraction(&self.recipes) * 100.0,
                100,
            ),
            power_percent,
            grid_supply_watts,
            grid_demand_watts,
            grid_satisfaction,
            temperature_kelvin: machine.state.temperature,
            input_buffer,
            output_buffer,
            selected_item_name: self.selected_item_name().to_owned(),
            can_insert_selected,
            can_extract_output: !machine.state.output_buffer.is_empty(),
        })
    }

    /// Samples diagnostics at the targeted voxel when holding a signal probe.
    ///
    /// # Panics
    ///
    /// Panics if `signal_probe` is missing from the item registry, if a machine's
    /// power demand is negative, or if a sorter filter references an unknown material.
    #[must_use]
    pub fn target_diagnostics_snapshot(&self) -> Option<TargetDiagnosticsSnapshot> {
        if !self.signal_probe_selected() {
            return None;
        }
        let target = self.target?;
        let signal = self
            .signal_state
            .voxels
            .get(&target.hit)
            .map(|signal| TargetSignalSnapshot {
                channel: signal.channel,
                strength: signal.strength,
            });
        let machine = self.machine_blocks.get(&target.hit).map(|machine| {
            let power_demand_milliwatts = u32::try_from(machine_power_demand_milliwatts(
                self.machines.get_by_material(machine.actor.material),
            ))
            .expect("machine power demand must be non-negative");
            let power_percent = u8::try_from(power_satisfaction_milli(machine.state.powered) / 10)
                .expect("power percentage fits in u8");
            let power_supply_milliwatts = power_demand_milliwatts * u32::from(power_percent) / 100;
            TargetMachineDiagnosticsSnapshot {
                status: machine.state.status(),
                recipe_name: machine
                    .state
                    .recipe_name(&self.recipes)
                    .unwrap_or_default()
                    .to_owned(),
                progress_percent: round_clamped_u8(
                    machine.state.progress_fraction(&self.recipes) * 100.0,
                    100,
                ),
                power_percent,
                power_supply_milliwatts,
                power_demand_milliwatts,
                temperature_kelvin: machine.state.temperature,
            }
        });
        let logistics = self.logistics_blocks.get(&target.hit).map(|logistics| {
            TargetLogisticsDiagnosticsSnapshot {
                kind_name: match &logistics.kind {
                    LogisticsKind::Belt { .. } => "belt",
                    LogisticsKind::Sorter { .. } => "sorter",
                    LogisticsKind::Container { .. } => "container",
                    LogisticsKind::Pipe { .. } => "pipe",
                    LogisticsKind::Pump { .. } => "pump",
                    LogisticsKind::Hopper => "hopper",
                },
                direction: match &logistics.kind {
                    LogisticsKind::Belt { direction, .. } => Some(*direction),
                    _ => None,
                },
                speed_tenths: match &logistics.kind {
                    LogisticsKind::Belt { speed, .. } => {
                        Some(round_clamped_u16(speed * 10.0, 0, u16::MAX))
                    }
                    _ => None,
                },
                filter_name: match &logistics.kind {
                    LogisticsKind::Sorter { filter } => filter.map(|material| {
                        self.materials
                            .name_of(material)
                            .unwrap_or_else(|| panic!("missing material name for {material}"))
                            .to_owned()
                    }),
                    _ => None,
                },
                capacity: logistics.container_capacity(),
                stored_items: logistics
                    .container_items()
                    .map(|items| items.iter().map(|stack| stack.count).sum()),
                powered: logistics.powered,
                fluid_only: match &logistics.kind {
                    LogisticsKind::Pipe { fluid_only } => Some(*fluid_only),
                    _ => None,
                },
                rate_tenths: match &logistics.kind {
                    LogisticsKind::Pump { rate } => {
                        Some(round_clamped_u16(rate * 10.0, 0, u16::MAX))
                    }
                    _ => None,
                },
            }
        });
        if signal.is_none() && machine.is_none() && logistics.is_none() {
            return None;
        }
        Some(TargetDiagnosticsSnapshot {
            pos: target.hit,
            signal,
            machine,
            logistics,
        })
    }

    /// Assigns `recipe` to the currently open machine panel's machine.
    ///
    /// # Panics
    ///
    /// Panics if the open machine panel points to a missing machine, if `recipe` does
    /// not exist, or if `recipe` belongs to a different machine material.
    pub fn set_machine_panel_recipe(&mut self, recipe: Option<RecipeId>) -> bool {
        let Some(panel) = self.machine_panel else {
            return false;
        };
        let machine = self
            .machine_blocks
            .get_mut(&panel.pos)
            .expect("open machine panel must point to a stored machine");
        if let Some(recipe_id) = recipe {
            let recipe = self
                .recipes
                .get(recipe_id)
                .unwrap_or_else(|| panic!("machine panel recipe {recipe_id} is missing"));
            assert_eq!(
                recipe.machine_material, machine.actor.material,
                "machine panel recipe {} does not belong to material {}",
                recipe.name, machine.actor.material
            );
        }
        machine.state.set_recipe(recipe);
        true
    }

    /// Inserts one unit of the selected item into the open machine panel's machine.
    pub fn insert_selected_into_machine_panel(&mut self) -> bool {
        let Some(panel) = self.machine_panel else {
            return false;
        };
        self.insert_selected_into_machine(panel.pos)
    }

    /// Extracts one stack from the open machine panel's output buffer into inventory.
    pub fn extract_from_machine_panel(&mut self) -> bool {
        let Some(panel) = self.machine_panel else {
            return false;
        };
        self.extract_from_machine(panel.pos)
    }

    /// Active `cosmos-engine` runtime mode (`Singleplayer`, `Host`, or `Client`).
    #[must_use]
    pub const fn server_mode(&self) -> ServerModeKind {
        self.server_mode
    }

    /// Whether this session is hosting a live in-place multiplayer server.
    #[must_use]
    pub const fn is_hosting(&self) -> bool {
        matches!(self.server_mode, ServerModeKind::Host)
    }

    /// Transitions an authoritative session between [`ServerModeKind::Singleplayer`] and
    /// [`ServerModeKind::Host`] in place without resetting world state or degrading local movement.
    ///
    /// # Panics
    ///
    /// Panics if called on a remote client session.
    pub fn set_host_mode(&mut self, hosting: bool) {
        assert!(
            !self.is_remote(),
            "remote client sessions cannot toggle in-place hosting"
        );
        self.server_mode = if hosting {
            ServerModeKind::Host
        } else {
            ServerModeKind::Singleplayer
        };
    }

    /// Returns read-only access to the authoritative `cosmos-engine` physics & simulation state.
    #[must_use]
    pub const fn simulation(&self) -> &AuthoritativeSimulation {
        &self.simulation
    }

    /// Returns mutable access to the authoritative `cosmos-engine` physics & simulation state.
    pub const fn simulation_mut(&mut self) -> &mut AuthoritativeSimulation {
        &mut self.simulation
    }

    /// Whether this session's world is owned by a remote server (`ServerModeKind::Client`).
    #[must_use]
    pub const fn is_remote(&self) -> bool {
        matches!(self.server_mode, ServerModeKind::Client)
    }

    /// Place the player at `position`, for the client-side body to drive.
    ///
    /// The body integrates a continuous position; gameplay works in whole
    /// voxels, so once a frame the body reports which voxel it now occupies and
    /// the actor pose follows. Local sessions only: a remote session's position
    /// is the server's to decide, and goes through the prediction path instead.
    ///
    /// # Panics
    ///
    /// Panics if called on a remote client session.
    pub fn set_player_voxel(&mut self, position: WorldPos) {
        assert!(
            !self.is_remote(),
            "remote player position is server-authoritative"
        );
        if self.player.pose.position == position {
            return;
        }
        self.player.pose.position = position;
        self.player_eye = None;
        self.record_player_scent(position);
    }

    /// Publish the local player's precise view for targeting and breathing.
    pub fn sync_player_body(&mut self, body: &crate::player::PlayerBody) {
        let (feet, eye) = body.eye();
        self.set_player_voxel(feet);
        self.player_eye = Some(eye);
        self.player.movement.grounded = body.is_on_ground();
        self.player.movement.swimming = body.is_swimming();
        self.player.movement.zero_g = body.is_eva_mode();
    }

    /// Camera and interaction origin relative to the player's feet cell.
    #[must_use]
    pub fn eye_offset(&self) -> glam::Vec3 {
        self.player_eye.unwrap_or_else(|| {
            let up = glam::I64Vec3::from_array(
                self.active_planet.radial_up_step(self.player_position()),
            )
            .as_vec3();
            glam::Vec3::splat(0.5) + up * (self.player.pose.eye_height - 0.5)
        })
    }

    fn eye_cell(&self) -> (WorldPos, glam::Vec3) {
        cosmos_engine::player_sim::normalise_pos(
            self.player_position(),
            self.eye_offset().as_dvec3(),
        )
    }

    /// Returns the player's current voxel position.
    #[must_use]
    pub fn player_position(&self) -> WorldPos {
        self.player.pose().position
    }

    /// Teleports the player to `position`, clearing the active target and recording scent.
    pub fn teleport_player_to(&mut self, position: WorldPos) {
        let pose = self.player.pose();
        self.player.set_pose(ActorPose { position, ..pose });
        self.remote_swim = RemoteSwim::default();
        self.player_eye = None;
        self.target = None;
        self.record_player_scent(position);
    }

    fn apply_predicted_player_movement(&mut self, direction: Direction) -> bool {
        match cosmos_core::actor::try_move_actor(&mut self.player, &self.world, direction) {
            MoveOutcome::Moved(next) => {
                self.record_player_scent(next);
                true
            }
            MoveOutcome::Blocked(_) | MoveOutcome::Immobile => false,
        }
    }

    fn record_remote_prediction(&mut self, tick: Tick, direction: Direction) {
        self.remote_prediction
            .push_input(PredictedInput { tick, direction });
        self.remote_prediction.push_state(PredictedState {
            tick,
            player_pos: self.player_position(),
        });
    }

    fn reconcile_remote_player_position(&mut self, tick: Tick, authoritative_position: WorldPos) {
        let predicted_position = self
            .remote_prediction
            .predicted_state(tick)
            .unwrap_or_else(|| {
                panic!(
                    "missing predicted state for acknowledged remote input tick {}",
                    tick.0
                )
            })
            .player_pos;
        if predicted_position == authoritative_position {
            self.remote_prediction.discard_through(tick);
            return;
        }
        let replay_inputs = self.remote_prediction.inputs_after(tick);
        self.remote_prediction.discard_through(tick);
        self.teleport_player_to(authoritative_position);
        for input in replay_inputs {
            self.apply_predicted_player_movement(input.direction);
            self.record_remote_prediction(input.tick, input.direction);
        }
    }

    /// Returns the player's body part health and material state.
    #[must_use]
    pub const fn player_body_parts(&self) -> crate::actors::PlayerBodyParts {
        self.player.body
    }

    /// Returns the current simulation tick counter.
    #[must_use]
    pub const fn world_tick(&self) -> u64 {
        self.world_tick
    }

    /// Sets the simulation tick counter and advances the remote input tick floor.
    pub fn set_world_tick(&mut self, ticks: u64) {
        self.world_tick = ticks;
        self.remote_input_tick = self.remote_input_tick.max(ticks);
    }

    /// Verifies that all remote authoritative ticks received for this frame were matched.
    ///
    /// # Panics
    ///
    /// Panics if unmatched authoritative tick acknowledgements remain.
    pub fn finalize_remote_frame(&self) {
        assert!(
            self.pending_remote_authoritative_ticks.is_empty(),
            "unmatched remote authoritative ticks remained after frame processing"
        );
    }

    /// Serializes the player's state into a persistence [`PlayerRecord`].
    #[must_use]
    pub fn snapshot_player_record(&self) -> PlayerRecord {
        let (unlocked, progress) = self.progress.snapshot();
        PlayerRecord {
            position: self.player_position(),
            rotation: [0.0, 0.0, 0.0, 1.0],
            inventory: self.inventory.clone(),
            selected_slot: self.quickbar_index,
            equipment: PlayerEquipmentRecord::default(),
            stats: PlayerStatsRecord {
                health: self.player_stats.health,
                hunger: self.player_stats.hunger,
                oxygen: self.player_stats.oxygen,
                body_temperature_k: self.player_stats.body_temperature_k,
                radiation_sv: self.player_stats.radiation_dose_sv,
            },
            body: player_body_record(self.player.body),
            blueprints: Vec::new(),
            tech_unlocked: Vec::new(),
            achievements: PlayerAchievementRecord { unlocked, progress },
        }
    }

    /// Returns a deterministically sorted list of player-placed voxel coordinates.
    #[must_use]
    pub fn snapshot_placed_voxels(&self) -> Vec<WorldPos> {
        let mut positions = self.placed_voxels.iter().copied().collect::<Vec<_>>();
        positions.sort_unstable_by_key(|pos| (pos.x, pos.y, pos.z));
        positions
    }

    /// Restores player position, inventory, survival meters, body parts, and achievements.
    ///
    /// # Panics
    ///
    /// Panics if `record.selected_slot` exceeds [`QUICKBAR_SIZE`].
    pub fn restore_player_record(&mut self, record: PlayerRecord) {
        let pose = self.player.pose();
        self.player.set_pose(ActorPose {
            position: record.position,
            ..pose
        });
        self.player_eye = None;
        self.inventory = record.inventory;
        assert!(
            record.selected_slot < QUICKBAR_SIZE,
            "saved quickbar index {} exceeds {} slots",
            record.selected_slot,
            QUICKBAR_SIZE
        );
        self.quickbar_index = record.selected_slot;
        let restored_temp_k = if record.stats.body_temperature_k.is_finite()
            && record.stats.body_temperature_k > 0.0
        {
            record.stats.body_temperature_k
        } else {
            CORE_TEMP_NORM_K
        };
        let restored_radiation_sv = if record.stats.radiation_sv.is_finite() {
            record.stats.radiation_sv.max(0.0)
        } else {
            0.0
        };
        self.player_stats = PlayerStats {
            health: record.stats.health.clamp(0.0, 100.0),
            max_health: 100.0,
            hunger: record.stats.hunger.clamp(0.0, 100.0),
            oxygen: record.stats.oxygen.clamp(0.0, 100.0),
            body_temperature_k: restored_temp_k,
            radiation_dose_sv: restored_radiation_sv,
        };
        self.sync_survival_meters();
        self.player.body = restore_player_body(record.body);
        self.progress = PlayerAchievements::from_snapshot(
            record.achievements.unlocked,
            record.achievements.progress,
        );
        self.record_player_scent(record.position);
    }

    /// Restores the tracked set of player-placed voxel coordinates.
    pub fn restore_placed_voxels(&mut self, positions: &[WorldPos]) {
        self.placed_voxels = positions.iter().copied().collect();
    }

    /// Serializes all active creatures into persistence [`CreatureRecord`] entries.
    #[must_use]
    pub fn snapshot_creature_records(&self) -> Vec<CreatureRecord> {
        self.creatures
            .iter()
            .map(|(id, creature)| CreatureRecord {
                id: *id,
                species_name: creature.species_name.clone(),
                pose: creature.actor.pose(),
                profile: creature.actor.profile(),
                material: creature.actor.material,
                home: creature.home,
                health: creature.health,
                needs: CreatureNeedsRecord {
                    hunger_milli: quantize_need(creature.needs.hunger),
                    thirst_milli: quantize_need(creature.needs.thirst),
                    fear_milli: quantize_need(creature.needs.fear),
                    fatigue_milli: quantize_need(creature.needs.fatigue),
                },
                patrol_index: creature.patrol_index,
                variation: self
                    .find_creature_def(&creature.species_name)
                    .body_plan
                    .variation,
            })
            .collect()
    }

    /// Restores creatures and their materialized world voxels from saved records.
    ///
    /// # Panics
    ///
    /// Panics if a creature's species is unknown or if a non-burrowing creature's
    /// spawn cell is already occupied by a different material.
    pub fn restore_creature_records(&mut self, creatures: &[CreatureRecord]) {
        for creature in self.creatures.values() {
            let _ = self.world.set_voxel_lazy(
                creature.actor.pose().position,
                cosmos_core::voxel::Voxel::VACUUM,
            );
        }
        self.creatures.clear();
        for record in creatures {
            let def = self.find_creature_def(&record.species_name);
            let replaced = self.world.set_voxel_lazy(
                record.pose.position,
                cosmos_core::voxel::Voxel::solid(record.material),
            );
            assert!(
                replaced.material == 0
                    || replaced.material == record.material
                    || matches!(def.locomotion, LocomotionType::Burrowing { .. }),
                "restored creature at {:?} replaced non-empty voxel {}",
                record.pose.position,
                replaced.material
            );
            self.next_actor_id = self.next_actor_id.max(record.id + 1);
            self.creatures.insert(
                record.id,
                CreatureState {
                    actor: CreatureActorState {
                        pose: record.pose,
                        profile: record.profile,
                        material: record.material,
                    },
                    species_name: record.species_name.clone(),
                    home: record.home,
                    health: record.health,
                    needs: CreatureNeeds {
                        hunger: restore_need(record.needs.hunger_milli),
                        thirst: restore_need(record.needs.thirst_milli),
                        fear: restore_need(record.needs.fear_milli),
                        fatigue: restore_need(record.needs.fatigue_milli),
                    },
                    patrol_index: record.patrol_index,
                },
            );
        }
    }

    /// Replaces the session chat history with saved [`ChatRecord`] entries.
    pub fn restore_chat_records(&mut self, records: &[ChatRecord]) {
        self.chat = ChatState::new();
        for record in records {
            self.chat.push(ChatEntry {
                sender: record.sender_name.clone(),
                content: record.content.clone(),
                kind: ChatMessageKind::Player,
            });
        }
    }

    /// Serializes all tracked machine blocks into [`MachineRecord`] entries.
    #[must_use]
    pub fn snapshot_machine_records(&self) -> Vec<MachineRecord> {
        self.machine_blocks
            .iter()
            .map(|(pos, machine)| MachineRecord {
                pos: *pos,
                material: machine.actor.material,
                recipe: machine.state.recipe,
                progress: machine.state.progress,
                input_buffer: machine.state.input_buffer.iter().copied().collect(),
                output_buffer: machine.state.output_buffer.iter().copied().collect(),
                powered: machine.state.powered,
                temperature: machine.state.temperature,
            })
            .collect()
    }

    /// Restores machine block state from saved [`MachineRecord`] entries.
    ///
    /// # Panics
    ///
    /// Panics if the world voxel at `record.pos` does not match `record.material`.
    pub fn restore_machine_records(&mut self, records: &[MachineRecord]) {
        self.machine_blocks.clear();
        for record in records {
            let world_material = self.world.get_voxel_lazy(record.pos).material;
            assert_eq!(
                world_material, record.material,
                "restored machine at {:?} expected material {} but found {}",
                record.pos, record.material, world_material
            );
            self.machine_blocks.insert(
                record.pos,
                MachineBlockState {
                    actor: MachineActorState::new(record.pos, record.material),
                    state: MachineState {
                        recipe: record.recipe,
                        progress: record.progress,
                        input_buffer: record.input_buffer.iter().copied().collect(),
                        output_buffer: record.output_buffer.iter().copied().collect(),
                        powered: record.powered,
                        temperature: record.temperature,
                    },
                },
            );
        }
    }

    /// Serializes all processor blocks and their disks into [`ScriptRecord`] entries.
    ///
    /// # Panics
    ///
    /// Panics if a Wasm processor is missing its compiled component bytes.
    #[must_use]
    pub fn snapshot_script_records(&self) -> Vec<ScriptRecord> {
        self.processor_blocks
            .values()
            .map(|processor| ScriptRecord {
                id: processor.processor.id.0,
                pos: processor.processor.pos,
                chip: processor.processor.chip,
                editor_buffer: processor.processor.editor_buffer.clone().into_bytes(),
                program: match processor.processor.language {
                    ScriptLanguage::Python => cosmos_core::script::ScriptProgram::Python(
                        cosmos_core::script::PythonSource {
                            source_text: processor.processor.editor_buffer.clone(),
                        },
                    ),
                    ScriptLanguage::Wasm => cosmos_core::script::ScriptProgram::Wasm(
                        cosmos_core::script::WasmComponent {
                            component_bytes: processor.processor.wasm_bytes.clone().unwrap_or_else(
                                || {
                                    panic!(
                                        "wasm processor missing component bytes at {:?}",
                                        processor.processor.pos
                                    )
                                },
                            ),
                        },
                    ),
                },
                disk_pages: self.serialized_disk_pages(processor.processor.pos),
                running: processor.processor.running,
            })
            .collect()
    }

    /// Restores processor blocks, script runtimes, and disk pages from [`ScriptRecord`] entries.
    ///
    /// # Panics
    ///
    /// Panics if a processor voxel position is occupied by another material, if an editor
    /// buffer is not valid UTF-8, or if validating/starting a restored runtime fails.
    pub fn restore_script_records(&mut self, records: &[ScriptRecord]) {
        self.processor_blocks.clear();
        self.processor_radios.clear();
        self.processor_disks.clear();
        let processor_material = self.processor_material();
        for record in records {
            let replaced = self.world.set_voxel_lazy(
                record.pos,
                cosmos_core::voxel::Voxel::solid(processor_material),
            );
            assert!(
                replaced.material == 0 || replaced.material == processor_material,
                "restored processor at {:?} replaced non-empty voxel {}",
                record.pos,
                replaced.material
            );
            let mut state = self.default_processor_state(record.pos, processor_material);
            if let Some(machine) = self.machine_blocks.get(&record.pos).cloned() {
                state.machine = machine;
            }
            state.processor.id = ScriptId(record.id);
            state.processor.chip = record.chip;
            state.processor.language = record.program.language();
            state.processor.editor_buffer = String::from_utf8(record.editor_buffer.clone())
                .unwrap_or_else(|error| panic!("restored editor buffer must be utf8: {error}"));
            state.processor.wasm_bytes = match &record.program {
                cosmos_core::script::ScriptProgram::Python(_) => None,
                cosmos_core::script::ScriptProgram::Wasm(component) => {
                    Some(component.component_bytes.clone())
                }
            };
            state.processor.running = record.running;
            self.next_script_id = self.next_script_id.max(record.id + 1);
            self.machine_blocks
                .insert(record.pos, state.machine.clone());
            self.script_runtime
                .validate_and_upsert(&self.script_validator, state.processor.as_instance())
                .unwrap_or_else(|error| {
                    panic!("restore processor runtime at {:?}: {error}", record.pos)
                });
            if state.processor.running {
                self.script_runtime
                    .start(state.processor.runtime_id())
                    .expect("start restored processor runtime");
            }
            self.processor_radios
                .insert(record.pos, FxHashMap::default());
            self.processor_disks.insert(
                record.pos,
                record
                    .disk_pages
                    .iter()
                    .filter_map(|page| {
                        u32::try_from(page.addr)
                            .ok()
                            .map(|addr| (addr, page.data.clone()))
                    })
                    .collect(),
            );
            self.processor_blocks.insert(record.pos, state);
        }
    }

    /// Returns the currently targeted voxel, if any.
    #[must_use]
    pub const fn target(&self) -> Option<InteractionTarget> {
        self.target
    }

    /// Computes contextual left/right mouse action prompts for `target`.
    #[must_use]
    pub fn target_action_prompts(&self, target: InteractionTarget) -> Vec<TargetActionPrompt> {
        let mut prompts = Vec::with_capacity(2);
        if let Some(kind) = self.target_break_action_kind(target) {
            prompts.push(TargetActionPrompt {
                trigger: TargetActionTrigger::LeftMouse,
                kind,
            });
        }
        if let Some(kind) = self.target_use_action_kind(target) {
            prompts.push(TargetActionPrompt {
                trigger: TargetActionTrigger::RightMouse,
                kind,
            });
        }
        prompts
    }

    /// Returns the active build brush and mirror symmetry settings.
    #[must_use]
    pub const fn build_tool_state(&self) -> BuildToolState {
        self.build_tool
    }

    /// Returns a UI snapshot of the current blueprint selection, if one is active.
    #[must_use]
    pub fn blueprint_selection(&self) -> Option<BlueprintSelectionSnapshot> {
        self.blueprint_selection.map(|selection| {
            let size = blueprint_selection_size(selection);
            BlueprintSelectionSnapshot {
                start: selection.start,
                end: selection.end,
                size,
                capturable: size
                    .into_iter()
                    .all(|extent| extent <= MAX_BLUEPRINT_DIMENSION),
            }
        })
    }

    /// Returns the captured or loaded blueprint ready for stamping, if any.
    #[must_use]
    pub const fn active_blueprint(&self) -> Option<&Blueprint> {
        self.active_blueprint.as_ref()
    }

    /// Returns the current blueprint name buffer.
    #[must_use]
    pub const fn blueprint_name(&self) -> &str {
        self.blueprint_name.as_str()
    }

    /// Returns mutable access to the blueprint name buffer.
    pub const fn blueprint_name_mut(&mut self) -> &mut String {
        &mut self.blueprint_name
    }

    /// Returns the cached compiled planet registry for this session.
    #[must_use]
    pub const fn planets(&self) -> &PlanetRegistry {
        &self.planets
    }

    /// Returns the compiled recipe registry for this session.
    #[must_use]
    pub const fn recipes(&self) -> &RecipeRegistry {
        &self.recipes
    }

    /// Apply a CPU pick aimed at the centre of the selected face.
    pub fn apply_probe(&mut self, probe: InteractionProbeResult) {
        let Some(hit) = probe.hit else {
            self.target = None;
            return;
        };
        let (x, y, z) = hit.face.offset();
        let normal = glam::IVec3::new(x, y, z).as_vec3();
        self.apply_probe_at(probe, ((normal + 1.0) * 0.5).to_array());
    }

    /// Validate the ray from the current eye to the point reported by the GPU.
    /// The previous frame's hit may now be behind a wall or gone altogether.
    pub fn apply_probe_at(&mut self, probe: InteractionProbeResult, hit_offset: [f32; 3]) {
        self.target = probe.hit.and_then(|mut target| {
            // Check reach before touching chunk storage so aiming at distant
            // unloaded chunks never stalls the main thread with terrain gen.
            if !can_interact_with(&self.player, target.hit) {
                return None;
            }
            target.material = self.world.voxels().get_voxel(target.hit).material;
            if target.material == 0 {
                return None;
            }
            let (eye_cell, eye) = self.eye_cell();
            let delta = cosmos_engine::player_sim::relative_position_m(
                target.hit,
                glam::Vec3::from_array(hit_offset),
                eye_cell,
            ) - eye.as_dvec3();
            let clear = eye_cell
                .ray_intervals(eye.as_dvec3().to_array(), delta.to_array())
                .take_while(|(cell, _)| *cell != target.hit)
                .all(|(cell, _)| {
                    cell == eye_cell || self.world.voxels().get_voxel(cell).material == 0
                });
            clear.then_some(target)
        });
    }

    /// Returns read-only access to the chat state.
    #[must_use]
    pub const fn chat(&self) -> &ChatState {
        &self.chat
    }

    /// Returns mutable access to the chat state.
    #[must_use]
    pub const fn chat_mut(&mut self) -> &mut ChatState {
        &mut self.chat
    }

    /// Opens the chat input overlay.
    pub const fn open_chat(&mut self) {
        self.chat.open();
    }

    /// Closes the chat input overlay.
    pub const fn close_chat(&mut self) {
        self.chat.close();
    }

    /// Grants `count` units of `item_name` into the player's inventory.
    ///
    /// # Errors
    ///
    /// Returns an error if `count` is `0`, `item_name` is unknown, or the inventory overflows.
    pub fn give_item_by_name(&mut self, item_name: &str, count: u16) -> Result<(), String> {
        if count == 0 {
            return Err("give count must be positive".to_owned());
        }
        let Some((item, def)) = self.items.get_by_name(item_name) else {
            return Err(format!("unknown item {item_name}"));
        };
        let leftover = self.inventory.insert_stack(
            &self.items,
            ItemStack {
                item,
                count,
                durability: def.default_durability(),
            },
        );
        if let Some(overflow) = leftover {
            return Err(format!(
                "inventory overflow after giving {}x {} ({} leftover)",
                count, item_name, overflow.count
            ));
        }
        Ok(())
    }

    /// Submits the current chat draft as a chat message or slash command from `sender`.
    pub fn submit_chat(&mut self, sender: &str) -> bool {
        let Some(command) = self.chat.take_submission() else {
            return false;
        };
        match command {
            ChatCommand::Say { content } => match self.server_mode {
                ServerModeKind::Singleplayer | ServerModeKind::Host => {
                    self.chat.push(ChatEntry {
                        sender: sender.to_owned(),
                        content: content.clone(),
                        kind: ChatMessageKind::Player,
                    });
                    self.pending_packets
                        .push(ServerPacket::chat_broadcast(sender, content));
                }
                ServerModeKind::Client => {
                    self.pending_client_packets
                        .push(ClientPacket::chat(content));
                }
            },
            ChatCommand::Whisper { player, content } => {
                self.chat.push(ChatEntry {
                    sender: sender.to_owned(),
                    content,
                    kind: ChatMessageKind::Whisper { target: player },
                });
            }
            ChatCommand::Mute { player } => {
                let changed = self.chat.mute(player.clone());
                self.chat.push(ChatEntry {
                    sender: "system".into(),
                    content: if changed {
                        format!("Muted {player}")
                    } else {
                        format!("{player} is already muted")
                    },
                    kind: ChatMessageKind::System,
                });
            }
            ChatCommand::Unmute { player } => {
                let changed = self.chat.unmute(&player);
                self.chat.push(ChatEntry {
                    sender: "system".into(),
                    content: if changed {
                        format!("Unmuted {player}")
                    } else {
                        format!("{player} was not muted")
                    },
                    kind: ChatMessageKind::System,
                });
            }
            ChatCommand::Teleport { player, position } => {
                let result = if chat_targets_local_player(&player, sender) {
                    self.teleport_player_to(position);
                    Ok(format!(
                        "Teleported {sender} to {},{},{}",
                        position.x, position.y, position.z
                    ))
                } else {
                    Err(format!("singleplayer only supports targeting {sender}"))
                };
                self.push_chat_admin_result(result);
            }
            ChatCommand::Give {
                player,
                item_name,
                count,
            } => {
                let result = if chat_targets_local_player(&player, sender) {
                    self.give_item_by_name(&item_name, count)
                        .map(|()| format!("Gave {count}x {item_name} to {sender}"))
                } else {
                    Err(format!("singleplayer only supports targeting {sender}"))
                };
                self.push_chat_admin_result(result);
            }
            ChatCommand::GameMode { player, mode } => {
                let result = if chat_targets_local_player(&player, sender) {
                    self.set_game_mode(mode);
                    Ok(format!("Set game mode to {}", mode.label_key()))
                } else {
                    Err(format!("singleplayer only supports targeting {sender}"))
                };
                self.push_chat_admin_result(result);
            }
            ChatCommand::Time { ticks } => {
                self.set_world_tick(ticks);
                self.push_chat_admin_result(Ok(format!("Set world time to {ticks}")));
            }
            ChatCommand::Invalid { message } => {
                self.push_chat_admin_result(Err(message));
            }
        }
        self.close_chat();
        true
    }

    fn push_chat_admin_result(&mut self, result: Result<String, String>) {
        let content = match result {
            Ok(message) | Err(message) => message,
        };
        self.chat.push(ChatEntry {
            sender: "system".into(),
            content,
            kind: ChatMessageKind::System,
        });
    }

    /// Appends a system message to the chat log.
    pub fn push_system_message(&mut self, content: impl Into<String>) {
        self.chat.push(ChatEntry {
            sender: "system".into(),
            content: content.into(),
            kind: ChatMessageKind::System,
        });
    }

    /// Returns read-only access to the player's achievement progress.
    #[must_use]
    pub const fn progress(&self) -> &PlayerAchievements {
        &self.progress
    }

    /// Returns the achievement registry used by this session.
    #[must_use]
    pub const fn achievements(&self) -> &AchievementRegistry {
        &self.achievements
    }

    /// Returns a copy of the player's survival statistics.
    #[must_use]
    pub const fn stats(&self) -> SurvivalStats {
        self.stats
    }

    /// Returns the player's continuous SI physiological survival state.
    #[must_use]
    pub const fn player_stats(&self) -> PlayerStats {
        self.player_stats
    }

    /// Returns the player's core body temperature in SI kelvin (nominal `310.15 K`).
    #[must_use]
    pub const fn body_temperature_kelvin(&self) -> f32 {
        self.player_stats.body_temperature_k
    }

    /// Returns the player's accumulated equivalent radiation dose in SI sieverts (`Sv`).
    #[must_use]
    pub const fn radiation_sieverts(&self) -> f32 {
        self.player_stats.radiation_dose_sv
    }

    /// Returns active death animation/overlay state when the player is awaiting respawn.
    #[must_use]
    pub const fn death_state(&self) -> Option<DeathState> {
        self.death_state
    }

    /// Returns `true` while the player is in the death/respawn state.
    #[must_use]
    pub const fn is_dead(&self) -> bool {
        self.death_state.is_some()
    }

    /// Returns normalized post-respawn wake-up fade intensity in `[0.0, 1.0]`.
    #[must_use]
    pub fn respawn_fade_progress(&self) -> f32 {
        const RESPAWN_FADE_DURATION_S: f32 = 0.85;
        (self.respawn_fade_seconds / RESPAWN_FADE_DURATION_S).clamp(0.0, 1.0)
    }

    /// Advances smooth frame-rate death collapse and post-respawn wake-up fade timers.
    pub fn advance_death_animation(&mut self, dt_seconds: f32) {
        if !dt_seconds.is_finite() || dt_seconds <= 0.0 {
            return;
        }
        if let Some(death) = &mut self.death_state {
            death.elapsed_seconds = (death.elapsed_seconds + dt_seconds).min(60.0);
        }
        if self.respawn_fade_seconds > 0.0 {
            self.respawn_fade_seconds = (self.respawn_fade_seconds - dt_seconds).max(0.0);
        }
    }

    /// Completes player respawn after death, restoring nominal SI stats, starter clothing,
    /// and queueing a physics/camera teleport back to the planet spawn point.
    pub fn respawn_after_death(&mut self) -> bool {
        if self.death_state.is_none() {
            return false;
        }
        self.death_state = None;
        self.respawn_fade_seconds = 0.85;
        self.player_stats = PlayerStats::default();
        self.equipment = Self::starter_equipment_loadout(&self.items);
        self.player.body = PlayerActorState::new(self.player_position()).body;
        if let Some(spawn) = self.bed_respawn_point.or(self.active_planet.spawn_point) {
            let pose = self.player.pose();
            self.player.set_pose(ActorPose {
                position: spawn,
                ..pose
            });
            self.player_eye = None;
            self.pending_respawn = Some(spawn);
        }
        self.sync_survival_meters();
        true
    }

    /// Returns snapshots of all active creatures for GPU dynamic-body rendering.
    #[must_use]
    pub fn creature_render_snapshots(&self) -> Vec<CreatureRenderSnapshot> {
        self.creatures
            .iter()
            .map(|(&id, creature)| CreatureRenderSnapshot {
                id,
                species_name: creature.species_name.clone(),
                position: creature.actor.pose().position,
                facing: creature.actor.pose().facing,
            })
            .collect()
    }

    /// Consumes a pending respawn target produced when survival health reaches zero.
    #[must_use]
    pub const fn take_respawn_position(&mut self) -> Option<WorldPos> {
        self.pending_respawn.take()
    }

    /// Samples the physical SI survival environment at the player's current position.
    pub fn survival_environment(&mut self) -> SurvivalEnvironment {
        self.sample_survival_environment(self.player_position())
    }

    /// Samples the ambient voxel temperature in SI kelvin at the player's current position.
    pub fn environment_temperature_kelvin(&mut self) -> f32 {
        self.sample_voxel_temperature_kelvin(self.player_position())
    }

    /// Returns the next locked progression hint achievement, if any remain.
    #[must_use]
    pub fn next_hint(&self) -> Option<AchievementId> {
        [
            AchievementId::new("lumberjack"),
            AchievementId::new("home_sweet_home"),
            AchievementId::new("alchemist"),
            AchievementId::new("automation_pioneer"),
            AchievementId::new("liftoff"),
        ]
        .into_iter()
        .find(|id| !self.progress.is_unlocked(id))
    }

    /// Selects quickbar slot `slot`.
    ///
    /// # Panics
    ///
    /// Panics if `slot >= QUICKBAR_SIZE`.
    pub fn select_slot(&mut self, slot: usize) {
        assert!(slot < QUICKBAR_SIZE, "quickbar slot out of range");
        self.quickbar_index = slot;
    }

    /// Sets the active build brush after validating its dimensions.
    pub fn set_build_brush(&mut self, brush: BuildBrush) {
        self.build_tool.set_brush(brush);
    }

    /// Changes the active build brush shape while keeping its primary dimension.
    pub fn set_build_brush_shape(&mut self, shape: BrushShape) {
        let mut brush = self.build_tool.brush;
        brush.shape = shape;
        self.build_tool.set_brush(brush);
    }

    /// Sets or clears the active build symmetry mirror plane.
    pub const fn set_build_symmetry(&mut self, symmetry: Option<MirrorPlane>) {
        self.build_tool.symmetry = symmetry;
    }

    /// Begins a new blueprint selection anchored at `pos`.
    pub const fn start_blueprint_selection(&mut self, pos: WorldPos) {
        self.blueprint_selection = Some(BlueprintSelection {
            start: pos,
            end: pos,
        });
    }

    /// Updates the opposite corner of the blueprint selection (or starts one if unset).
    pub const fn finish_blueprint_selection(&mut self, pos: WorldPos) {
        let Some(selection) = self.blueprint_selection.as_mut() else {
            self.start_blueprint_selection(pos);
            return;
        };
        selection.end = pos;
    }

    /// Clears any active blueprint selection bounds.
    pub const fn clear_blueprint_selection(&mut self) {
        self.blueprint_selection = None;
    }

    /// Captures the voxels inside the active blueprint selection into `active_blueprint`.
    ///
    /// # Panics
    ///
    /// Panics if any selection axis exceeds `MAX_BLUEPRINT_DIMENSION`.
    pub fn capture_blueprint_selection(&mut self) -> bool {
        let Some(selection) = self.blueprint_selection else {
            return false;
        };
        let size = blueprint_selection_size(selection);
        assert!(
            size.into_iter()
                .all(|extent| extent <= MAX_BLUEPRINT_DIMENSION),
            "blueprint selection exceeds supported {MAX_BLUEPRINT_DIMENSION}x{MAX_BLUEPRINT_DIMENSION}x{MAX_BLUEPRINT_DIMENSION} volume"
        );
        self.active_blueprint = Some(self.capture_blueprint(selection));
        true
    }

    /// Sets `blueprint` as the active blueprint ready for stamping.
    pub fn set_active_blueprint(&mut self, blueprint: Blueprint) {
        self.active_blueprint = Some(blueprint);
    }

    /// Stamps the active blueprint at the current target placement position.
    pub fn stamp_active_blueprint(&mut self) -> bool {
        let Some(target) = self.target else {
            return false;
        };
        let Some(blueprint) = self.active_blueprint.clone() else {
            return false;
        };
        self.place_blueprint(target.place, &blueprint)
    }

    /// Cycles the selected quickbar slot by `delta` with wrap-around.
    ///
    /// # Panics
    ///
    /// Panics if [`QUICKBAR_SIZE`] or the resulting index overflows `i32`/`usize`.
    pub fn cycle_slot(&mut self, delta: i32) {
        let size = i32::try_from(QUICKBAR_SIZE).expect("quickbar size overflowed i32");
        let current = i32::try_from(self.quickbar_index).expect("quickbar index overflowed i32");
        let next = (current + delta).rem_euclid(size);
        self.quickbar_index = usize::try_from(next).expect("next quickbar index overflowed usize");
    }

    /// Returns the total quantity of items backing `material` in the player's inventory.
    #[must_use]
    pub fn available_count(&self, material: MaterialId) -> u16 {
        self.inventory.count_material(&self.items, material)
    }

    /// Returns the number of currently active creatures in the session.
    #[must_use]
    pub fn creature_count(&self) -> usize {
        self.creatures.len()
    }

    /// Samples telemetry for the client debug overlay.
    ///
    /// # Panics
    ///
    /// Panics if the active planet's `biome_table` is empty or references a missing biome.
    #[must_use]
    pub fn debug_overlay_snapshot(&mut self) -> DebugOverlaySnapshot {
        let player_position = self.player_position();
        let ground = self
            .world
            .get_voxel_lazy(WorldPos {
                x: player_position.x,
                y: player_position.y - 1,
                z: player_position.z,
            })
            .material;
        let biome_name = self
            .active_planet
            .biome_table
            .iter()
            .find_map(|biome_name| {
                self.world
                    .biomes()
                    .get_by_name(biome_name)
                    .filter(|biome| biome.surface_material == ground)
                    .map(|_| biome_name.clone())
            })
            .unwrap_or_else(|| {
                self.active_planet
                    .biome_table
                    .first()
                    .unwrap_or_else(|| panic!("active planet must reference at least one biome"))
                    .clone()
            });
        DebugOverlaySnapshot {
            player_position,
            biome_name,
            light_level: self.estimate_light_level(player_position),
            temperature_kelvin: self.approximate_temperature(player_position),
            entity_count: 1
                + self.creatures.len()
                + self.robots.len()
                + self.machine_blocks.len()
                + self.mechanical_blocks.len()
                + self.logistics_blocks.len()
                + self.processor_blocks.len(),
        }
    }

    /// Integrate held swim strokes on a remote client. The network represents
    /// motion in metres, so only completed steps enter prediction and replay.
    ///
    /// # Panics
    ///
    /// Panics if the terrain generator returns a non-cardinal up step.
    pub fn advance_remote_swim(&mut self, intent: crate::player::MoveIntent, dt: f32) {
        if !self.is_remote() || intent.jump == intent.crouch {
            self.remote_swim = RemoteSwim::default();
            return;
        }
        let feet = self.player_position();
        let step = glam::I64Vec3::from_array(self.active_planet.radial_up_step(feet));
        let up = step.as_dvec3();
        let (base, offset) = cosmos_engine::player_sim::normalise_pos(feet, (1.0 - up) * 0.5);
        let immersion = cosmos_engine::player_sim::body::Immersion::sample(
            self.world.voxels(),
            &self.materials,
            base,
            offset,
            up,
        );
        // A grid player rests with their feet in the top liquid cell. A
        // further upward step would leave them standing on air without gravity.
        if !immersion.swimming() || (intent.jump && !immersion.eye_underwater()) {
            self.remote_swim = RemoteSwim::default();
            return;
        }
        let sign = if intent.jump { 1 } else { -1 };
        let travel = step * sign;
        let ahead = |distance| WorldPos {
            x: feet.x + travel.x * distance,
            y: feet.y + travel.y * distance,
            z: feet.z + travel.z * distance,
        };
        if self.world.voxels().get_voxel(ahead(1)).material != 0
            || (intent.jump && self.world.voxels().get_voxel(ahead(2)).material != 0)
        {
            self.remote_swim = RemoteSwim::default();
            return;
        }
        let g = self.local_gravity_magnitude_at(world_pos_center_dvec3(feet));
        let dt = f64::from(dt);
        let stroke = &mut self.remote_swim;
        let effort = f64::from(intent.jump) - f64::from(intent.crouch);
        if effort * stroke.velocity < 0.0 {
            *stroke = RemoteSwim::default();
        }
        let velocity = immersion
            .swim_velocity(up * stroke.velocity, DVec3::ZERO, effort, g, dt)
            .dot(up);
        stroke.travel_m = f64::midpoint(stroke.velocity, velocity).mul_add(dt, stroke.travel_m);
        stroke.velocity = velocity;
        if stroke.travel_m * effort >= 1.0 {
            stroke.travel_m -= effort;
            let direction = Direction::all()
                .into_iter()
                .find(|dir| {
                    let (x, y, z) = dir.offset();
                    glam::IVec3::new(x, y, z).as_i64vec3() == travel
                })
                .expect("radial_up_step is cardinal");
            self.move_player(direction);
        }
    }

    /// Moves the player one voxel in `direction` (predicting locally in remote client mode).
    pub fn move_player(&mut self, direction: Direction) -> bool {
        let remote_tick = if self.is_remote() {
            self.remote_input_tick = self.remote_input_tick.wrapping_add(1);
            let tick = Tick(self.remote_input_tick);
            self.pending_client_packets
                .push(ClientPacket::Input { tick, direction });
            Some(tick)
        } else {
            None
        };
        let moved = self.apply_predicted_player_movement(direction);
        if let Some(tick) = remote_tick {
            self.record_remote_prediction(tick, direction);
        }
        moved
    }

    /// Drains confirmed solid breaks once for the next particle dispatch.
    pub fn take_break_effects(&mut self) -> Vec<cosmos_render::ParticleEmitterRequest> {
        std::mem::take(&mut self.break_effects)
    }

    fn record_break(&mut self, pos: WorldPos, material: MaterialId, face: Direction) {
        use cosmos_render::{MAX_EMITTER_COMMANDS, ParticleEmitterRequest, ParticleEmitterType};
        let props = &self.materials[material];
        if props.phase_at_293k != Phase::Solid || self.break_effects.len() >= MAX_EMITTER_COMMANDS {
            return;
        }
        let center = world_pos_center_dvec3(pos);
        let up = self.radial_up_at(center);
        let (x, y, z) = face.offset();
        let normal = DVec3::new(f64::from(x), f64::from(y), f64::from(z));
        // Keep the burst inside the vacated cell even at maximum jitter.
        let origin = center + normal * 0.25;
        let seed = self.world_tick
            ^ pos.x.cast_unsigned().rotate_left(17)
            ^ pos.y.cast_unsigned().rotate_left(37)
            ^ pos.z.cast_unsigned();
        let bytes = seed.to_le_bytes();
        let mut burst = ParticleEmitterRequest::preset(
            ParticleEmitterType::MiningDebris,
            origin.as_vec3().to_array(),
            if props.granular { 32 } else { 16 },
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
                ^ u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        );
        burst.origin_spread_m = 0.24;
        burst.velocity_m_s = (normal * 1.6 + up * 1.3).as_vec3().to_array();
        burst.size_m = if props.granular { 0.045 } else { 0.095 };
        burst.drag = if props.granular { 1.4 } else { 0.4 };
        burst.bounce_restitution = props.hardness * 0.45;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "particle physics uses f32 metres per second squared"
        )]
        let gravity = self.local_gravity_magnitude_at(center) as f32;
        burst.gravity_scale = gravity / 9.81;
        let [red, green, blue] = props.optical.albedo;
        burst.color = [red, green, blue, 1.0];
        self.break_effects.push(burst);
    }

    /// Breaks or harvests the currently targeted voxel(s), spending tool durability.
    #[allow(clippy::too_many_lines)]
    pub fn break_target(&mut self) -> bool {
        let Some(target) = self.target else {
            return false;
        };
        if self.is_remote() {
            let mut queued = false;
            for pos in self.build_target_positions(target.hit, target.face) {
                if !can_interact_with(&self.player, pos) {
                    continue;
                }
                // Rejections can be silent. Bound outstanding visual hints to a burst batch.
                self.pending_break_faces.retain(|&(hit, _)| hit != pos);
                if self.pending_break_faces.len() == cosmos_render::MAX_EMITTER_COMMANDS {
                    self.pending_break_faces.pop_front();
                }
                self.pending_break_faces.push_back((pos, target.face));
                self.pending_client_packets
                    .push(ClientPacket::RemoveVoxel { pos });
                queued = true;
            }
            return queued;
        }
        let mut removed_count = 0u16;
        let mut changed = false;
        for pos in self.build_target_positions(target.hit, target.face) {
            if !can_interact_with(&self.player, pos) {
                continue;
            }
            if pos == target.hit && self.creature_id_at(pos).is_some() {
                if self.harvest_creature(pos) {
                    changed = true;
                    removed_count = removed_count.saturating_add(1);
                }
                continue;
            }
            if !self.can_break_placed_voxel(pos) {
                continue;
            }
            let current_voxel = self.world.get_voxel_lazy(pos);
            let current_material = if current_voxel.material != 0 {
                current_voxel.material
            } else if current_voxel.fluid_level > 0 {
                current_voxel.fluid_type
            } else {
                0
            };
            if let Some(props) = self.materials.get(current_material)
                && matches!(
                    props.phase_at_293k,
                    cosmos_core::material::Phase::Gas | cosmos_core::material::Phase::Plasma
                )
            {
                continue;
            }
            let Some(material) = self.remove_world_actor_or_voxel(pos) else {
                continue;
            };
            self.record_break(pos, material, target.face);
            self.close_machine_panel_at(pos);
            self.close_crafting_station_at(pos);
            self.machine_blocks.remove(&pos);
            self.mechanical_blocks.remove(&pos);
            self.machine_work_accums.remove(&pos);
            self.simulation.power_grid.remove_node(pos);
            // Immediately detach unsupported granular columns above `pos` into smooth
            // 60+ FPS continuous SI-gravity falling dynamic bodies.
            let gravity_m_s2 = self.local_gravity_magnitude_at(world_pos_center_dvec3(pos));
            let _ = self.falling_blocks.spawn_column_above(
                self.world.voxels_mut(),
                &self.materials,
                pos,
                gravity_m_s2,
            );
            if let Some(item) = self.items.item_for_material(material) {
                let _leftover = self.inventory.insert_stack(
                    &self.items,
                    ItemStack {
                        item,
                        count: 1,
                        durability: self.items[item].default_durability(),
                    },
                );
            } else {
                debug_assert!(
                    false,
                    "missing item definition for broken material {material}"
                );
                tracing::error!(
                    material,
                    "missing item definition for broken voxel material"
                );
            }
            self.pending_packets
                .push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                    pos,
                    material: 0,
                }));
            self.apply_material_event(material, 1);
            removed_count = removed_count.saturating_add(1);
            changed = true;
        }
        if changed {
            self.spend_selected_tool_durability(u32::from(removed_count.max(1)));
        }
        changed
    }

    /// Places the currently selected material or robot at the target placement voxel(s).
    pub fn place_selected(&mut self) -> bool {
        let Some(target) = self.target else {
            return false;
        };
        let material = self.selected_material();
        if material == 0 {
            return false;
        }
        if self.is_remote() {
            let placements = self.collect_placeable_positions(
                self.build_target_positions(target.place, target.face)
                    .into_iter()
                    .map(|pos| (pos, material)),
            );
            for &(pos, place_material) in &placements {
                self.pending_client_packets.push(ClientPacket::PlaceVoxel {
                    pos,
                    material: place_material,
                });
            }
            return !placements.is_empty();
        }
        let placements = self.collect_placeable_positions(
            self.build_target_positions(target.place, target.face)
                .into_iter()
                .map(|pos| (pos, material)),
        );
        self.place_materials(&placements)
    }

    /// Interacts with the targeted robot, processor, control seat, crafting station, machine,
    /// generator, campfire, bed, consumable, or falls back to placement.
    pub fn interact_target(&mut self) -> bool {
        let Some(target) = self.target else {
            if self.consume_selected_item() {
                return true;
            }
            return self.board_nearest_ship(6.0);
        };
        if !can_interact_with(&self.player, target.hit) {
            return self.consume_selected_item();
        }
        if self.is_remote() {
            if target.material == self.processor_material() {
                if self.selected_chip().is_some() {
                    return false;
                }
                return self.open_processor_editor(target.hit);
            }
            if self.is_crafting_station_material(target.material) {
                return self.open_crafting_station(target.hit);
            }
            if self.is_machine_panel_material(target.material) {
                return self.open_machine_panel(target.hit);
            }
            if self.consume_selected_item() {
                return true;
            }
            return self.place_selected();
        }
        if self.robot_id_at(target.hit).is_some() {
            return self.toggle_robot_mode(target.hit);
        }
        if target.material == self.processor_material() {
            if self.selected_chip().is_some() {
                return self.install_selected_chip(target.hit);
            }
            return self.open_processor_editor(target.hit);
        }
        if Some(target.material) == self.materials.id_of("control_seat") {
            return self.assemble_and_board_ship(target.hit).is_ok();
        }
        if self.is_crafting_station_material(target.material) {
            return self.open_crafting_station(target.hit);
        }
        if self.is_machine_panel_material(target.material) {
            return self.open_machine_panel(target.hit);
        }
        if Some(target.material) == self.materials.id_of("campfire") {
            return self.ignite_campfire(target.hit);
        }
        if Some(target.material) == self.materials.id_of("bed_block") {
            return self.use_bed(target.hit);
        }
        if self.consume_selected_item() {
            return true;
        }
        if self.place_selected() {
            return true;
        }
        self.board_nearest_ship(6.0)
    }

    /// Advances the authoritative world simulation by one tick, returning whether state changed.
    pub fn tick_world(&mut self) -> bool {
        if self.is_remote() {
            return false;
        }
        self.world_tick = self.world_tick.wrapping_add(1);
        let bodies_stepped = self.simulation.step_physics(
            self.world.voxels(),
            &self.materials,
            &self.active_planet,
            &self.sim_config,
        );
        let sim_updates = self.simulation.step_voxel_simulation(
            self.world.voxels_mut(),
            &self.materials,
            &self.active_planet,
            &self.sim_config,
            self.active_planet.seed,
            self.world_tick,
            None,
        );
        let _power_stats = self.simulation.step_power_grid(
            self.world.voxels(),
            &self.materials,
            &self.active_planet,
            self.world_tick,
            TICK_DT_SECONDS,
        );
        let spawned = self.populate_habitat(false);
        let creature_changed = self.tick_creatures() || spawned;
        self.tick_robots();
        self.tick_scripts();
        self.tick_agriculture();
        let survival_changed = self.tick_survival();
        self.tick_machines_and_power();
        bodies_stepped > 0
            || sim_updates > 0
            || creature_changed
            || survival_changed
            || !self.pending_packets.is_empty()
    }

    fn tick_machines_and_power(&mut self) {
        let furnace_material = self.materials.id_of("furnace");
        let iron_material = self.materials.id_of("iron");
        let copper_material = self.materials.id_of("copper");
        let steel_material = self.materials.id_of("steel");
        let generator_material = self.materials.id_of("generator");
        let solar_panel_material = self.materials.id_of("solar_panel");
        let processor_material = self.processor_material();

        let mut positions = self.machine_blocks.keys().copied().collect::<Vec<_>>();
        positions.sort_unstable_by_key(|p| (p.x, p.y, p.z));
        let mut smelted_ingots = 0u64;
        let mut automated_cycles = 0u64;

        for pos in positions {
            let Some(machine) = self.machine_blocks.get_mut(&pos) else {
                continue;
            };
            let mat = machine.actor.material;
            if Some(mat) == generator_material || Some(mat) == solar_panel_material {
                let output_w = self
                    .simulation
                    .power_grid
                    .generators
                    .get(&pos)
                    .map_or(0.0, |g| g.last_output_watts);
                machine.state.powered = output_w > 0.0;
                continue;
            }

            let base_power_watts = self
                .machines
                .get_by_material(mat)
                .map_or(0.0, |def| def.base_power_watts.max(0.0));
            let recipe_watts = machine
                .state
                .recipe
                .and_then(|id| self.recipes.get(id))
                .map_or(0.0, |r| r.energy_per_tick.max(0.0) * 20.0);
            let needs_power = base_power_watts > 0.0 || recipe_watts > 0.0;

            if needs_power {
                let satisfaction = self
                    .simulation
                    .power_grid
                    .satisfaction_at(pos)
                    .clamp(0.0, 1.0);
                machine.state.powered = satisfaction > 0.0;
                if mat == processor_material
                    && let Some(proc_block) = self.processor_blocks.get_mut(&pos)
                {
                    proc_block.machine.state.powered = machine.state.powered;
                }
                if satisfaction <= 0.0 {
                    continue;
                }
                let accum = self.machine_work_accums.entry(pos).or_insert(0.0);
                let result = if machine
                    .state
                    .recipe
                    .and_then(|id| self.recipes.get(id))
                    .is_some_and(|r| r.energy_per_tick > 0.0)
                {
                    machine
                        .state
                        .tick_throttled(&self.recipes, &self.items, satisfaction, accum)
                } else {
                    machine.state.tick(&self.recipes, &self.items)
                };
                if result.produced_outputs {
                    automated_cycles += 1;
                }
            } else {
                machine.state.powered = true;
                let result = machine.state.tick(&self.recipes, &self.items);
                if result.produced_outputs && Some(mat) == furnace_material {
                    let has_ingot = machine.state.output_buffer.iter().any(|stack| {
                        let out_mat = self.items.material_of(stack.item);
                        out_mat == iron_material
                            || out_mat == copper_material
                            || out_mat == steel_material
                    });
                    if has_ingot {
                        smelted_ingots += 1;
                    }
                }
            }
        }
        if smelted_ingots > 0 {
            self.apply_event("smelt_ingot", smelted_ingots);
        }
        if automated_cycles > 0 {
            self.apply_event("automation_line", automated_cycles);
        }
    }

    /// Returns a snapshot of currently queued achievement toast notifications.
    #[must_use]
    pub fn queued_toasts(&self) -> Vec<AchievementToastViewModel> {
        self.toasts.iter().cloned().collect()
    }

    /// Drains and returns all queued achievement toast notifications.
    pub fn drain_toasts(&mut self) -> Vec<AchievementToastViewModel> {
        self.toasts.drain(..).collect()
    }

    /// Drains and returns all outbound authoritative server packets queued this tick.
    pub fn drain_packets(&mut self) -> Vec<ServerPacket> {
        std::mem::take(&mut self.pending_packets)
    }

    fn clear_remote_block_state(&mut self, pos: WorldPos) {
        self.close_machine_panel_at(pos);
        self.close_crafting_station_at(pos);
        self.machine_blocks.remove(&pos);
        self.mechanical_blocks.remove(&pos);
        self.logistics_blocks.remove(&pos);
        self.machine_work_accums.remove(&pos);
        self.simulation.power_grid.remove_node(pos);
    }

    fn apply_remote_voxel_change(&mut self, pos: WorldPos, material: MaterialId) {
        let previous = self.world.get_voxel_lazy(pos);
        if let Some(index) = self
            .pending_break_faces
            .iter()
            .position(|&(hit, _)| hit == pos)
            && let Some((_, face)) = self.pending_break_faces.remove(index)
            && material == 0
            && previous.material != 0
            && self.creature_id_at(pos).is_none()
        {
            self.record_break(pos, previous.material, face);
        }
        let processor_material = self.processor_material();
        if previous.material == processor_material && material != processor_material {
            self.remove_processor_block(pos);
        } else if previous.material != material {
            self.clear_remote_block_state(pos);
        }
        let voxel = if material == 0 {
            cosmos_core::voxel::Voxel::VACUUM
        } else if self.materials.get(material).is_some_and(|def| {
            matches!(
                def.phase_at_293k,
                cosmos_core::material::Phase::Liquid
                    | cosmos_core::material::Phase::Gas
                    | cosmos_core::material::Phase::Plasma
            )
        }) {
            cosmos_core::voxel::Voxel::new(
                0,
                material,
                u8::MAX,
                previous
                    .temperature_kelvin()
                    .max(cosmos_core::voxel::DEFAULT_TEMPERATURE_KELVIN),
                previous.pressure_pascal(),
            )
        } else {
            cosmos_core::voxel::Voxel::new(
                material,
                previous.fluid_type,
                previous.fluid_level,
                previous
                    .temperature_kelvin()
                    .max(cosmos_core::voxel::DEFAULT_TEMPERATURE_KELVIN),
                previous.pressure_pascal(),
            )
        };
        let _ = self.world.set_voxel_lazy(pos, voxel);
        self.wake_voxel_simulation(pos, previous, voxel);
        if material == processor_material {
            self.ensure_processor_block(pos);
        } else if self.machines.get_by_material(material).is_some() {
            let state = self.default_machine_state(pos, material);
            self.machine_blocks.entry(pos).or_insert(state);
        } else if material == 0 {
            self.clear_remote_block_state(pos);
        }
    }

    fn apply_remote_creature_spawn(&mut self, spawn: &cosmos_net::CreatureSpawn) {
        let def = self.find_creature_def(&spawn.species_name);
        let replaced = self.world.set_voxel_lazy(
            spawn.pose.position,
            cosmos_core::voxel::Voxel::solid(spawn.material),
        );
        assert!(
            replaced.material == 0 || replaced.material == spawn.material,
            "remote creature spawn at {:?} replaced non-empty voxel {}",
            spawn.pose.position,
            replaced.material
        );
        let mut actor = CreatureActorState::new(
            spawn.pose.position,
            spawn.material,
            def.stats.speed,
            def.senses.sight_range,
        );
        actor.set_pose(spawn.pose);
        let previous = self.creatures.insert(
            spawn.creature_id,
            CreatureState {
                actor,
                species_name: spawn.species_name.clone(),
                home: spawn.pose.position,
                health: spawn.health,
                needs: CreatureNeeds::default(),
                patrol_index: 0,
            },
        );
        assert!(
            previous.is_none(),
            "remote creature spawn duplicated id {}",
            spawn.creature_id
        );
    }

    fn apply_remote_creature_update(&mut self, update: &cosmos_net::CreatureUpdate) {
        let Some(creature) = self.creatures.get_mut(&update.creature_id) else {
            panic!(
                "remote creature update referenced unknown id {}",
                update.creature_id
            );
        };
        let origin = creature.actor.pose().position;
        if origin != update.pose.position {
            let _ = self
                .world
                .set_voxel_lazy(origin, cosmos_core::voxel::Voxel::VACUUM);
            let _ = self.world.set_voxel_lazy(
                update.pose.position,
                cosmos_core::voxel::Voxel::solid(creature.actor.material),
            );
        }
        creature.actor.set_pose(update.pose);
        creature.health = update.health;
        creature.needs.hunger = update.hunger;
        creature.needs.fear = update.fear;
        creature.needs.fatigue = update.fatigue;
    }

    fn apply_remote_creature_death(&mut self, death: &cosmos_net::CreatureDeath) {
        let Some(creature) = self.creatures.remove(&death.creature_id) else {
            panic!(
                "remote creature death referenced unknown id {}",
                death.creature_id
            );
        };
        assert_eq!(
            creature.actor.pose().position,
            death.pose.position,
            "remote creature death position mismatched stored creature position"
        );
        let _ = self
            .world
            .set_voxel_lazy(death.pose.position, cosmos_core::voxel::Voxel::VACUUM);
        self.clear_creature_target_references(death.creature_id);
    }

    fn apply_remote_script_data(&mut self, script: &cosmos_net::ScriptData) {
        let processor_material = self.processor_material();
        let replaced = self.world.set_voxel_lazy(
            script.pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        assert!(
            replaced.material == 0 || replaced.material == processor_material,
            "remote script sync at {:?} replaced non-empty voxel {}",
            script.pos,
            replaced.material
        );
        let mut state = if let Some(existing) = self.processor_blocks.remove(&script.pos) {
            let _ = self.script_runtime.remove(existing.processor.runtime_id());
            existing
        } else {
            self.default_processor_state(script.pos, processor_material)
        };
        state.processor.chip = script.chip;
        state.processor.language = script.program.language();
        state
            .processor
            .editor_buffer
            .clone_from(&script.editor_buffer);
        state.processor.wasm_bytes = match &script.program {
            cosmos_core::script::ScriptProgram::Python(_) => None,
            cosmos_core::script::ScriptProgram::Wasm(component) => {
                Some(component.component_bytes.clone())
            }
        };
        state.processor.running = script.running;
        self.machine_blocks
            .insert(script.pos, state.machine.clone());
        let _ = self.processor_radios.entry(script.pos).or_default();
        let _ = self.processor_disks.entry(script.pos).or_default();
        if let Some(editor) = &mut self.script_editor
            && editor.pos == script.pos
        {
            editor.language = state.processor.language;
            editor
                .editor_buffer
                .clone_from(&state.processor.editor_buffer);
            editor.chip = state.processor.chip;
            editor.running = state.processor.running;
        }
        self.processor_blocks.insert(script.pos, state);
    }

    fn push_achievement_feedback(&mut self, achievement: &AchievementId, broadcast: bool) {
        let def = self
            .achievements
            .get(achievement)
            .expect("unlocked achievement missing definition");
        self.toasts
            .push_back(AchievementToastViewModel::from_definition(def));
        self.chat.push(ChatEntry {
            sender: "system".into(),
            content: format!("{} - {}", def.name, def.description),
            kind: ChatMessageKind::AchievementUnlock,
        });
        if broadcast {
            self.pending_packets.push(ServerPacket::AchievementUnlock {
                achievement_id: achievement.as_str().to_owned(),
            });
        }
    }

    fn apply_remote_achievement_unlock(&mut self, achievement_id: &str) {
        let achievement = AchievementId::new(achievement_id);
        assert!(
            self.achievements.get(&achievement).is_some(),
            "remote achievement unlock referenced unknown id {}",
            achievement.as_str()
        );
        if self.progress.is_unlocked(&achievement) {
            return;
        }
        self.progress.unlock(achievement.clone());
        self.push_achievement_feedback(&achievement, false);
    }

    fn apply_remote_player_roster(&mut self, players: &[PlayerPresence]) {
        self.player_roster.clear();
        for player in players {
            let replaced = self.player_roster.insert(player.player, player.clone());
            assert!(
                replaced.is_none(),
                "player roster contains duplicate player {:?}",
                player.player
            );
            if self.remote_identity_code == Some(player.identity_code) {
                self.remote_player_id = Some(player.player);
            }
        }
    }

    fn apply_remote_player_joined(&mut self, player: &PlayerPresence) {
        let replaced = self.player_roster.insert(player.player, player.clone());
        assert!(
            replaced.is_none(),
            "player join duplicated existing player {:?}",
            player.player
        );
        if self.remote_identity_code == Some(player.identity_code) {
            self.remote_player_id = Some(player.player);
        }
        self.chat.push(ChatEntry {
            sender: "system".to_owned(),
            content: format!("{} joined", player.display_name),
            kind: ChatMessageKind::PlayerJoined,
        });
    }

    fn apply_remote_player_left(&mut self, player: &PlayerPresence) {
        let removed = self.player_roster.remove(&player.player);
        assert!(
            removed.is_some(),
            "player leave referenced unknown player {:?}",
            player.player
        );
        self.chat.push(ChatEntry {
            sender: "system".to_owned(),
            content: format!("{} left", player.display_name),
            kind: ChatMessageKind::PlayerLeft,
        });
    }

    fn apply_remote_script_error(&mut self, pos: WorldPos, error: &str) {
        if let Some(processor) = self.processor_blocks.get_mut(&pos) {
            processor.processor.running = false;
        }
        if let Some(editor) = &mut self.script_editor
            && editor.pos == pos
        {
            editor.running = false;
            editor.push_terminal(ScriptMessageKind::RuntimeError, error.to_owned());
        }
    }

    fn apply_remote_entity_update(&mut self, player: PlayerId, position: cosmos_net::Vec3Wire) {
        if !self.is_remote() || self.remote_player_id != Some(player) {
            return;
        }
        let authoritative_position = WorldPos {
            x: round_f32_to_i64(position.x),
            y: round_f32_to_i64(position.y),
            z: round_f32_to_i64(position.z),
        };
        if let Some(tick) = self.pending_remote_authoritative_ticks.pop_front() {
            self.reconcile_remote_player_position(tick, authoritative_position);
        } else {
            self.teleport_player_to(authoritative_position);
        }
    }

    /// Applies an authoritative [`ServerPacket`] received by a remote client session.
    ///
    /// # Panics
    ///
    /// Panics if chunk decoding fails or if a roster, creature, or achievement packet
    /// violates server synchronization invariants.
    pub fn apply_server_packet(&mut self, packet: &ServerPacket) {
        match packet {
            ServerPacket::ChunkData(chunk) => {
                let chunk = chunk.decode_chunk().expect("decode remote chunk snapshot");
                self.world.insert_generated_chunk(chunk);
            }
            ServerPacket::CreatureSpawn(spawn) => self.apply_remote_creature_spawn(spawn),
            ServerPacket::CreatureUpdate(update) => self.apply_remote_creature_update(update),
            ServerPacket::CreatureDeath(death) => self.apply_remote_creature_death(death),
            ServerPacket::VoxelChange(change) => {
                self.apply_remote_voxel_change(change.pos, change.material);
            }
            ServerPacket::PlayerRoster { players } => self.apply_remote_player_roster(players),
            ServerPacket::PlayerJoined { player } => self.apply_remote_player_joined(player),
            ServerPacket::PlayerLeft { player } => self.apply_remote_player_left(player),
            ServerPacket::ChatBroadcast {
                sender_name,
                content,
            } => {
                self.chat.push(ChatEntry {
                    sender: sender_name.clone(),
                    content: content.clone(),
                    kind: ChatMessageKind::Player,
                });
            }
            ServerPacket::Error { message } => {
                self.chat.push(ChatEntry {
                    sender: "system".to_owned(),
                    content: message.clone(),
                    kind: ChatMessageKind::System,
                });
            }
            ServerPacket::ScriptSaved { tick, .. } => {
                if let Some(editor) = &mut self.script_editor {
                    editor.push_terminal(
                        ScriptMessageKind::Info,
                        format!("saved processor script at tick {}", tick.0),
                    );
                }
            }
            ServerPacket::ScriptOutput { pos, text } => {
                if let Some(editor) = &mut self.script_editor
                    && editor.pos == *pos
                {
                    editor.push_terminal(ScriptMessageKind::Info, text.clone());
                }
            }
            ServerPacket::ScriptError { pos, error } => {
                self.apply_remote_script_error(*pos, error);
            }
            ServerPacket::AchievementUnlock { achievement_id } => {
                self.apply_remote_achievement_unlock(achievement_id);
            }
            ServerPacket::ScriptData { script } => self.apply_remote_script_data(script),
            ServerPacket::Ack { tick } => {
                self.pending_remote_authoritative_ticks.push_back(*tick);
            }
            ServerPacket::EntityUpdate { player, position } => {
                self.apply_remote_entity_update(*player, *position);
            }
            ServerPacket::Welcome { .. }
            | ServerPacket::AuthChallenge { .. }
            | ServerPacket::Pong { .. }
            | ServerPacket::TimeSync { .. }
            | ServerPacket::VoiceFrame { .. } => {}
        }
    }

    /// Returns the list of players currently tracked in the session roster.
    #[must_use]
    pub fn player_roster(&self) -> Vec<PlayerPresence> {
        self.player_roster.values().cloned().collect()
    }

    /// Closes the processor script editor if open.
    pub fn close_script_editor(&mut self) {
        self.script_editor = None;
    }

    /// Appends `text` to the open processor script editor buffer.
    pub fn script_editor_append(&mut self, text: &str) {
        let Some(editor) = &mut self.script_editor else {
            return;
        };
        editor.editor_buffer.push_str(text);
    }

    /// Deletes the last character from the open processor script editor buffer.
    pub fn script_editor_backspace(&mut self) {
        let Some(editor) = &mut self.script_editor else {
            return;
        };
        let _ = editor.editor_buffer.pop();
    }

    /// Switches the open processor script editor between Python and Wasm targets.
    ///
    /// # Panics
    ///
    /// Panics if stopping an active processor runtime fails.
    pub fn set_script_editor_language(&mut self, language: ScriptLanguage) {
        let Some((pos, previous_language, previous_source)) = self
            .script_editor
            .as_ref()
            .map(|editor| (editor.pos, editor.language, editor.editor_buffer.clone()))
        else {
            return;
        };
        if previous_language == language {
            return;
        }
        if let Some(processor) = self.processor_blocks.get_mut(&pos)
            && processor.processor.running
        {
            self.script_runtime
                .stop(processor.processor.runtime_id())
                .expect("stop processor before changing editor language");
            processor.processor.running = false;
        }
        let replace_with_default = previous_source.trim().is_empty()
            || previous_source == Self::default_processor_source(previous_language);
        let editor = self
            .script_editor
            .as_mut()
            .expect("script editor should still be open");
        editor.language = language;
        editor.running = false;
        if replace_with_default {
            Self::default_processor_source(language).clone_into(&mut editor.editor_buffer);
        }
        editor.push_terminal(
            ScriptMessageKind::Info,
            format!("switched runtime target to {}", language.as_str()),
        );
    }

    /// Compiles/validates and saves the open script editor buffer to the processor block.
    ///
    /// # Panics
    ///
    /// Panics if the open editor's processor block state is missing.
    pub fn save_script_editor(&mut self) -> bool {
        let Some(editor) = self.script_editor.clone() else {
            return false;
        };
        let wasm = match editor.language {
            ScriptLanguage::Python => None,
            ScriptLanguage::Wasm => match compile_wasm_program(&editor.editor_buffer) {
                Ok(wasm) => Some(wasm),
                Err(error) => {
                    let message = anyhow::Error::to_string(&error);
                    self.script_editor
                        .as_mut()
                        .expect("script editor should still be open")
                        .push_terminal(ScriptMessageKind::CompileError, message);
                    return false;
                }
            },
        };
        if self.is_remote() {
            self.ensure_processor_block(editor.pos);
            let processor = self
                .processor_blocks
                .get_mut(&editor.pos)
                .unwrap_or_else(|| panic!("missing processor block state at {:?}", editor.pos));
            processor.processor.language = editor.language;
            processor
                .processor
                .editor_buffer
                .clone_from(&editor.editor_buffer);
            processor.processor.wasm_bytes.clone_from(&wasm);
            processor.processor.running = false;
            let program = match editor.language {
                ScriptLanguage::Python => {
                    cosmos_core::script::ScriptProgram::Python(cosmos_core::script::PythonSource {
                        source_text: editor.editor_buffer.clone(),
                    })
                }
                ScriptLanguage::Wasm => {
                    cosmos_core::script::ScriptProgram::Wasm(cosmos_core::script::WasmComponent {
                        component_bytes: wasm.expect("remote wasm save requires compiled bytes"),
                    })
                }
            };
            self.pending_client_packets.push(ClientPacket::ScriptSave {
                id: processor.processor.id,
                pos: editor.pos,
                editor_buffer: editor.editor_buffer.clone(),
                program,
            });
            self.script_editor
                .as_mut()
                .expect("script editor should still be open")
                .running = false;
            self.script_editor
                .as_mut()
                .expect("script editor should still be open")
                .push_terminal(ScriptMessageKind::Info, "queued script save for server");
            return true;
        }
        self.ensure_processor_block(editor.pos);
        let processor = self
            .processor_blocks
            .get_mut(&editor.pos)
            .unwrap_or_else(|| panic!("missing processor block state at {:?}", editor.pos));
        processor.processor.language = editor.language;
        processor
            .processor
            .editor_buffer
            .clone_from(&editor.editor_buffer);
        processor.processor.wasm_bytes = wasm;
        processor.processor.running = false;
        if let Err(error) = self
            .script_runtime
            .validate_and_upsert(&self.script_validator, processor.processor.as_instance())
        {
            self.script_editor
                .as_mut()
                .expect("script editor should still be open")
                .push_terminal(
                    ScriptMessageKind::ValidationError,
                    anyhow::Error::to_string(&error),
                );
            return false;
        }
        let editor_state = self
            .script_editor
            .as_mut()
            .expect("script editor should still be open");
        editor_state.running = false;
        editor_state.push_terminal(ScriptMessageKind::Info, "saved processor script");
        true
    }

    /// Saves and starts executing the open script editor's processor program.
    ///
    /// # Panics
    ///
    /// Panics if the local processor block state is missing or fails to start.
    pub fn start_script_editor(&mut self) -> bool {
        let Some(editor) = self.script_editor.clone() else {
            return false;
        };
        if self.is_remote() {
            if !self.save_script_editor() {
                return false;
            }
            self.pending_client_packets
                .push(ClientPacket::ScriptRun { pos: editor.pos });
            self.script_editor
                .as_mut()
                .expect("script editor should still be open")
                .push_terminal(ScriptMessageKind::Info, "queued processor start on server");
            return true;
        }
        if !self.save_script_editor() {
            return false;
        }
        let processor = self
            .processor_blocks
            .get_mut(&editor.pos)
            .unwrap_or_else(|| panic!("missing processor block state at {:?}", editor.pos));
        self.script_runtime
            .start(processor.processor.runtime_id())
            .expect("start local processor runtime");
        processor.processor.running = true;
        self.script_editor
            .as_mut()
            .expect("script editor should still be open")
            .running = true;
        self.script_editor
            .as_mut()
            .expect("script editor should still be open")
            .push_terminal(ScriptMessageKind::Info, "processor running");
        true
    }

    /// Pauses execution of the open script editor's processor program.
    ///
    /// # Panics
    ///
    /// Panics if stopping the local processor runtime fails.
    pub fn stop_script_editor(&mut self) -> bool {
        let Some(editor) = self.script_editor.clone() else {
            return false;
        };
        if self.is_remote() {
            self.pending_client_packets
                .push(ClientPacket::ScriptStop { pos: editor.pos });
            self.script_editor
                .as_mut()
                .expect("script editor should still be open")
                .running = false;
            self.script_editor
                .as_mut()
                .expect("script editor should still be open")
                .push_terminal(ScriptMessageKind::Info, "queued processor stop on server");
            return true;
        }
        let Some(processor) = self.processor_blocks.get_mut(&editor.pos) else {
            return false;
        };
        self.script_runtime
            .stop(processor.processor.runtime_id())
            .expect("stop local processor runtime");
        processor.processor.running = false;
        self.script_editor
            .as_mut()
            .expect("script editor should still be open")
            .running = false;
        self.script_editor
            .as_mut()
            .expect("script editor should still be open")
            .push_terminal(ScriptMessageKind::Info, "processor paused");
        true
    }

    /// Resets the open script editor buffer back to the default template for its language.
    ///
    /// # Panics
    ///
    /// Panics if stopping an active local processor runtime fails.
    pub fn reset_script_editor(&mut self) -> bool {
        let Some(editor) = self.script_editor.clone() else {
            return false;
        };
        if let Some(processor) = self.processor_blocks.get_mut(&editor.pos)
            && processor.processor.running
        {
            self.script_runtime
                .stop(processor.processor.runtime_id())
                .expect("stop local processor runtime before reset");
            processor.processor.running = false;
        }
        let editor_state = self
            .script_editor
            .as_mut()
            .expect("script editor should still be open");
        Self::default_processor_source(editor.language).clone_into(&mut editor_state.editor_buffer);
        editor_state.running = false;
        editor_state.push_terminal(ScriptMessageKind::Info, "reset editor buffer");
        true
    }

    fn apply_material_event(&mut self, material: MaterialId, amount: u64) {
        if let Some(event) = gather_event_for_material(&self.materials, material) {
            self.apply_event(event, amount);
        }
    }

    fn spend_selected_tool_durability(&mut self, amount: u32) {
        if self.game_mode == GameMode::Creative {
            return;
        }
        let Some(stack) = self.selected_item() else {
            return;
        };
        if !matches!(
            self.items[stack.item].kind,
            cosmos_core::item::ItemKind::Tool { .. }
        ) {
            return;
        }
        let _ = self
            .inventory
            .spend_hotbar_durability(self.quickbar_index, amount);
    }

    fn machine_panel_buffer_entry(&self, stack: ItemStack) -> MachinePanelBufferEntrySnapshot {
        let durability_percent = stack.durability.map(|durability| {
            let max_durability = self.items[stack.item]
                .default_durability()
                .unwrap_or_else(|| {
                    panic!("durable machine item {} is missing a max value", stack.item)
                });
            u8::try_from((durability.min(max_durability) * 100) / max_durability.max(1))
                .expect("durability percentage fits in u8")
        });
        let name = self
            .items
            .name_of(stack.item)
            .unwrap_or_else(|| panic!("missing item name for {}", stack.item))
            .to_owned();
        MachinePanelBufferEntrySnapshot {
            name,
            count: stack.count,
            durability_percent,
        }
    }

    fn default_machine_state(&self, pos: WorldPos, material: MaterialId) -> MachineBlockState {
        MachineBlockState {
            actor: MachineActorState::new(pos, material),
            state: MachineState {
                recipe: self.recipes.first_for_machine_material(material),
                progress: 0,
                input_buffer: SmallVec::new(),
                output_buffer: SmallVec::new(),
                powered: self
                    .machines
                    .get_by_material(material)
                    .is_some_and(|machine| machine.base_power_watts <= 0.0),
                temperature: 293,
            },
        }
    }

    fn default_processor_state(
        &mut self,
        pos: WorldPos,
        material: MaterialId,
    ) -> ProcessorBlockState {
        let id = ScriptId(self.next_script_id);
        self.next_script_id += 1;
        ProcessorBlockState {
            machine: self.default_machine_state(pos, material),
            processor: ScriptProcessorState {
                id,
                pos,
                chip: ComputeChip::StoneLogic,
                language: ScriptLanguage::Python,
                editor_buffer: Self::default_processor_source(ScriptLanguage::Python).to_owned(),
                wasm_bytes: None,
                running: false,
            },
            target_creature: None,
        }
    }

    fn ensure_processor_block(&mut self, pos: WorldPos) {
        if self.processor_blocks.contains_key(&pos) {
            let _ = self.processor_radios.entry(pos).or_default();
            let _ = self.processor_disks.entry(pos).or_default();
            return;
        }
        let material = self.world.get_voxel_lazy(pos).material;
        assert_eq!(
            material,
            self.processor_material(),
            "processor state requested at non-processor voxel {pos:?}"
        );
        let state = self.default_processor_state(pos, material);
        self.machine_blocks.insert(pos, state.machine.clone());
        self.processor_radios.insert(pos, FxHashMap::default());
        self.processor_disks.insert(pos, FxHashMap::default());
        self.processor_blocks.insert(pos, state);
    }

    fn open_processor_editor(&mut self, pos: WorldPos) -> bool {
        self.ensure_processor_block(pos);
        let processor = self
            .processor_blocks
            .get(&pos)
            .unwrap_or_else(|| panic!("missing processor block state at {pos:?}"));
        self.script_editor = Some(ScriptEditorState::new(
            pos,
            processor.processor.language,
            processor.processor.chip,
            processor.processor.editor_buffer.clone(),
            processor.processor.running,
        ));
        true
    }

    fn install_selected_chip(&mut self, pos: WorldPos) -> bool {
        let Some(chip) = self.selected_chip() else {
            return false;
        };
        let Some(stack) = self.selected_item() else {
            return false;
        };
        if self.inventory.extract_item(stack.item, 1) == 0 {
            return false;
        }
        self.ensure_processor_block(pos);
        let processor = self
            .processor_blocks
            .get_mut(&pos)
            .unwrap_or_else(|| panic!("missing processor block state at {pos:?}"));
        processor.processor.chip = chip;
        processor.processor.running = false;
        let _ = self.script_runtime.stop(processor.processor.runtime_id());
        if let Some(editor) = &mut self.script_editor
            && editor.pos == pos
        {
            editor.chip = chip;
            editor.running = false;
            editor.push_terminal(
                ScriptMessageKind::Info,
                format!("installed chip {}", chip.as_str()),
            );
        }
        true
    }

    /// Switches this session into remote client mode, resetting local authoritative state.
    pub fn configure_as_remote_client(&mut self, identity_code: IdentityCode) {
        self.pending_break_faces.clear();
        self.break_effects.clear();
        self.server_mode = ServerModeKind::Client;
        self.remote_identity_code = Some(identity_code);
        self.remote_player_id = None;
        self.creatures.clear();
        self.robots.clear();
        self.machine_blocks.clear();
        self.mechanical_blocks.clear();
        self.processor_thrusters.clear();
        self.processor_orbits.clear();
        self.processor_radios.clear();
        self.processor_disks.clear();
        self.logistics_blocks.clear();
        self.processor_blocks.clear();
        self.signal_state = SignalNetworkState::default();
        self.agriculture.clear();
        self.pending_packets.clear();
        self.pending_client_packets.clear();
        self.player_roster.clear();
        self.machine_panel = None;
        self.crafting_station = None;
        self.script_editor = None;
        self.mining.reset();
        self.falling_blocks.clear();
        self.ships.clear();
        self.boarding = BoardingState::OnFoot;
        self.target = None;
        // A remote session's clock belongs to the server. Carrying the local
        // start-of-day tick a fresh singleplayer world begins at into the
        // server's tick space would put client input sequence numbers years
        // ahead of the ticks they answer, and they never go backwards.
        self.world_tick = 0;
        self.remote_input_tick = 0;
        self.remote_prediction = PredictionHistory::new();
        self.pending_remote_authoritative_ticks.clear();
    }

    /// Drains and returns all outbound client packets queued for the remote server.
    pub fn drain_client_packets(&mut self) -> Vec<ClientPacket> {
        std::mem::take(&mut self.pending_client_packets)
    }

    fn insert_selected_into_machine(&mut self, pos: WorldPos) -> bool {
        let world_material = self.world_mut().get_voxel_lazy(pos).material;
        if Some(world_material) == self.materials.id_of("generator") {
            let Some(selected) = self.selected_item() else {
                return false;
            };
            return self.fuel_generator_at(pos, selected.item, 1);
        }
        if self.machines.get_by_material(world_material).is_none() {
            return false;
        }
        if self
            .machine_blocks
            .get(&pos)
            .is_none_or(|existing| existing.actor.material != world_material)
        {
            let state = self.default_machine_state(pos, world_material);
            self.machine_blocks.insert(pos, state);
        }
        let Some(selected) = self.selected_item() else {
            return false;
        };
        let item_def = &self.items[selected.item];
        if let cosmos_core::item::ItemKind::Fuel { energy_per_unit } = item_def.kind {
            let needs_as_recipe_input = self.machine_blocks.get(&pos).is_some_and(|machine| {
                let Some(recipe_id) = machine.state.recipe else {
                    return false;
                };
                let Some(recipe) = self.recipes.get(recipe_id) else {
                    return false;
                };
                let already_hot = recipe
                    .min_temperature
                    .is_none_or(|min_t| machine.state.temperature >= min_t);
                let recipe_uses_item = recipe
                    .inputs
                    .iter()
                    .any(|slot| slot.matches_item(selected.item, &self.items));
                let has_slot_space =
                    self.machines
                        .get_by_material(world_material)
                        .is_some_and(|def| {
                            machine.state.input_buffer.len() < usize::from(def.max_input_slots)
                        });
                already_hot && recipe_uses_item && has_slot_space
            });
            if !needs_as_recipe_input {
                if self.inventory.extract_item(selected.item, 1) == 0 {
                    return false;
                }
                let machine = self
                    .machine_blocks
                    .get_mut(&pos)
                    .expect("machine state must exist");
                machine.state.temperature = machine
                    .state
                    .temperature
                    .saturating_add(round_clamped_u16(energy_per_unit, 1, 2000));
                machine.state.powered = true;
                return true;
            }
        }
        let machine = self
            .machine_blocks
            .get_mut(&pos)
            .expect("machine state must exist");
        let machine_def = self
            .machines
            .get_by_material(world_material)
            .expect("machine definition must exist");
        if machine.state.input_buffer.len() >= usize::from(machine_def.max_input_slots) {
            return false;
        }
        if self.inventory.extract_item(selected.item, 1) == 0 {
            return false;
        }
        machine.state.input_buffer.push(ItemStack {
            item: selected.item,
            count: 1,
            durability: selected.durability,
        });
        true
    }

    fn extract_from_machine(&mut self, pos: WorldPos) -> bool {
        let Some(machine) = self.machine_blocks.get_mut(&pos) else {
            return false;
        };
        let Some(stack) = machine.state.output_buffer.pop() else {
            return false;
        };
        if let Some(leftover) = self.inventory.insert_stack(&self.items, stack) {
            machine.state.output_buffer.push(leftover);
            return leftover.count < stack.count;
        }
        true
    }

    fn robot_material(&self) -> MaterialId {
        self.materials
            .id_of("service_robot")
            .expect("materials.toml must define service_robot")
    }

    fn processor_material(&self) -> MaterialId {
        self.materials
            .id_of("processor_block")
            .expect("materials.toml must define processor_block")
    }

    const fn default_processor_source(language: ScriptLanguage) -> &'static str {
        match language {
            ScriptLanguage::Python => include_str!("../assets/scripts/default_processor.py"),
            ScriptLanguage::Wasm => include_str!("../assets/scripts/default_processor.wat"),
        }
    }

    fn chip_for_item_name(name: &str) -> Option<ComputeChip> {
        match name {
            "stone_logic_chip" => Some(ComputeChip::StoneLogic),
            "silicon_control_chip" => Some(ComputeChip::SiliconControl),
            "cryo_compute_chip" => Some(ComputeChip::CryoCompute),
            "radiation_hardened_ai_chip" => Some(ComputeChip::RadiationHardenedAi),
            _ => None,
        }
    }

    fn selected_chip(&self) -> Option<ComputeChip> {
        let stack = self.selected_item()?;
        let name = self
            .items
            .name_of(stack.item)
            .unwrap_or_else(|| panic!("missing selected item name for {}", stack.item));
        Self::chip_for_item_name(name)
    }

    fn iron_ore_material(&self) -> MaterialId {
        self.materials
            .id_of("iron_ore")
            .expect("materials.toml must define iron_ore")
    }

    fn robot_id_at(&self, pos: WorldPos) -> Option<ActorId> {
        self.robots.iter().find_map(|(id, robot)| {
            if robot.pose().position == pos {
                Some(*id)
            } else {
                None
            }
        })
    }

    fn deploy_robot(&mut self, pos: WorldPos) -> bool {
        let material = self.robot_material();
        let _ = self
            .world
            .set_voxel_lazy(pos, cosmos_core::voxel::Voxel::solid(material));
        let id = self.next_actor_id;
        self.next_actor_id += 1;
        self.robots
            .insert(id, RobotActorState::new(id, pos, material));
        self.pending_packets
            .push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                pos,
                material,
            }));
        true
    }

    fn remove_world_actor_or_voxel(&mut self, pos: WorldPos) -> Option<MaterialId> {
        if let Some(robot_id) = self.robot_id_at(pos) {
            let robot = self
                .robots
                .remove(&robot_id)
                .expect("robot id lookup must resolve to a stored robot");
            let _ = self
                .world
                .set_voxel_lazy(robot.pose().position, cosmos_core::voxel::Voxel::VACUUM);
            self.placed_voxels.remove(&robot.pose().position);
            return Some(robot.material);
        }
        let previous = self.world.get_voxel_lazy(pos);
        let removed = remove_voxel_or_liquid_for_player(&mut self.world, &self.materials, pos);
        if removed == Some(self.processor_material()) {
            self.remove_processor_block(pos);
        }
        if removed.is_some() {
            self.placed_voxels.remove(&pos);
            let updated = self.world.get_voxel_lazy(pos);
            self.wake_voxel_simulation(pos, previous, updated);
        }
        removed
    }

    fn wake_voxel_simulation(
        &mut self,
        pos: WorldPos,
        prev: cosmos_core::voxel::Voxel,
        next: cosmos_core::voxel::Voxel,
    ) {
        use cosmos_core::material::Phase;
        use cosmos_simulate::SimKind;

        let (coord, local) = pos.to_chunk_and_local();
        let is_liquid_id = |id: MaterialId| {
            self.materials
                .get(id)
                .is_some_and(|def| matches!(def.phase_at_293k, Phase::Liquid))
        };
        let is_granular_id =
            |id: MaterialId| self.materials.get(id).is_some_and(|def| def.granular);

        let mut wake_fluid = is_liquid_id(prev.fluid_type)
            || is_liquid_id(next.fluid_type)
            || is_liquid_id(prev.material)
            || is_liquid_id(next.material);
        let mut wake_granular = is_granular_id(prev.material) || is_granular_id(next.material);

        // Removing a solid block can unseal an adjacent liquid body or undermine granular sand/gravel.
        if prev.material != 0 && next.material == 0 {
            for dir in Direction::all() {
                let (dx, dy, dz) = dir.offset();
                let n_pos = WorldPos {
                    x: pos.x + i64::from(dx),
                    y: pos.y + i64::from(dy),
                    z: pos.z + i64::from(dz),
                };
                let neighbor = self.world.voxels().get_voxel(n_pos);
                if (neighbor.fluid_level > 0 && is_liquid_id(neighbor.fluid_type))
                    || is_liquid_id(neighbor.material)
                {
                    wake_fluid = true;
                }
                if is_granular_id(neighbor.material) {
                    wake_granular = true;
                }
            }
        }

        if wake_fluid {
            self.simulation
                .active_chunks
                .activate_with_boundary_neighbors(SimKind::Fluid, coord, local);
        }
        if wake_granular {
            self.simulation
                .active_chunks
                .activate_with_boundary_neighbors(SimKind::Granular, coord, local);
        }

        let is_hot_or_phase_active = |voxel: cosmos_core::voxel::Voxel| {
            let has_matter = voxel.material != 0 || voxel.fluid_level > 0;
            let temp = voxel.temperature_kelvin();
            (has_matter && temp > 0.0 && (temp > 340.0 || temp < 260.0))
                || [voxel.material, voxel.fluid_type].into_iter().any(|id| {
                    matches!(
                        self.materials.name_of(id),
                        Some("lava" | "fire" | "furnace")
                    )
                })
        };
        if is_hot_or_phase_active(prev) || is_hot_or_phase_active(next) {
            self.simulation
                .active_chunks
                .activate_with_boundary_neighbors(SimKind::Thermal, coord, local);
            self.simulation
                .active_chunks
                .activate_with_boundary_neighbors(SimKind::Chemistry, coord, local);
        }
    }

    fn build_target_positions(&self, origin: WorldPos, facing: Direction) -> Vec<WorldPos> {
        let mut seen = FxHashSet::default();
        let mut positions = Vec::new();
        for pos in self.build_tool.brush.affected_positions(origin, facing) {
            if seen.insert(pos) {
                positions.push(pos);
            }
            if let Some(symmetry) = self.build_tool.symmetry {
                let mirrored = symmetry.mirror(pos);
                if seen.insert(mirrored) {
                    positions.push(mirrored);
                }
            }
        }
        positions
    }

    fn collect_placeable_positions<I>(&mut self, placements: I) -> Vec<(WorldPos, MaterialId)>
    where
        I: IntoIterator<Item = (WorldPos, MaterialId)>,
    {
        placements
            .into_iter()
            .filter(|(pos, _)| can_interact_with(&self.player, *pos))
            .filter(|(pos, _)| self.world.get_voxel_lazy(*pos).material == 0)
            .collect()
    }

    fn can_break_placed_voxel(&self, pos: WorldPos) -> bool {
        !matches!(self.game_mode, GameMode::Adventure) || self.placed_voxels.contains(&pos)
    }

    fn target_break_action_kind(
        &self,
        target: InteractionTarget,
    ) -> Option<TargetActionPromptKind> {
        if !self.is_remote()
            && can_interact_with(&self.player, target.hit)
            && self.creature_id_at(target.hit).is_some()
        {
            return Some(TargetActionPromptKind::Harvest);
        }
        if !self
            .build_target_positions(target.hit, target.face)
            .into_iter()
            .any(|pos| self.can_break_target_position(pos, target.hit))
        {
            return None;
        }
        if !self.is_remote() && self.game_mode == GameMode::Survival {
            let hardness = self.materials[target.material].hardness;
            let (tier, _) = self.selected_mining_tool();
            return Some(if tier < Self::survival_required_tier(hardness) {
                TargetActionPromptKind::StrongerTool
            } else {
                TargetActionPromptKind::HoldToMine
            });
        }
        Some(TargetActionPromptKind::Break)
    }

    fn can_break_target_position(&self, pos: WorldPos, direct_hit: WorldPos) -> bool {
        if !can_interact_with(&self.player, pos) {
            return false;
        }
        if self.is_remote() {
            return true;
        }
        if pos == direct_hit && self.creature_id_at(pos).is_some() {
            return true;
        }
        let voxel = self.world.voxels().get_voxel(pos);
        let has_liquid = voxel.material == 0
            && voxel.fluid_level > 0
            && self.materials.get(voxel.fluid_type).is_some_and(|def| {
                matches!(def.phase_at_293k, cosmos_core::material::Phase::Liquid)
            });
        (self.robot_id_at(pos).is_some() || voxel.material != 0 || has_liquid)
            && self.can_break_placed_voxel(pos)
    }

    fn target_use_action_kind(&self, target: InteractionTarget) -> Option<TargetActionPromptKind> {
        if !can_interact_with(&self.player, target.hit) {
            return None;
        }
        match self.server_mode {
            ServerModeKind::Client => {
                if target.material == self.processor_material() {
                    return (self.selected_chip().is_none())
                        .then_some(TargetActionPromptKind::Program);
                }
                if self.is_crafting_station_material(target.material) {
                    return Some(TargetActionPromptKind::Craft);
                }
                if self.is_machine_panel_material(target.material) {
                    return Some(TargetActionPromptKind::Open);
                }
            }
            ServerModeKind::Singleplayer | ServerModeKind::Host => {
                if self.robot_id_at(target.hit).is_some() {
                    return Some(TargetActionPromptKind::ToggleMode);
                }
                if target.material == self.processor_material() {
                    return Some(if self.selected_chip().is_some() {
                        TargetActionPromptKind::InstallChip
                    } else {
                        TargetActionPromptKind::Program
                    });
                }
                if Some(target.material) == self.materials.id_of("control_seat") {
                    return Some(TargetActionPromptKind::Board);
                }
                if self.is_crafting_station_material(target.material) {
                    return Some(TargetActionPromptKind::Craft);
                }
                if self.is_machine_panel_material(target.material) {
                    return Some(TargetActionPromptKind::Open);
                }
                if Some(target.material) == self.materials.id_of("campfire")
                    || Some(target.material) == self.materials.id_of("bed_block")
                {
                    return Some(TargetActionPromptKind::Use);
                }
            }
        }
        if self
            .selected_item()
            .is_some_and(|stack| matches!(self.items[stack.item].kind, ItemKind::Consumable { .. }))
        {
            return Some(TargetActionPromptKind::Eat);
        }
        self.has_place_target(target)
            .then_some(TargetActionPromptKind::Place)
    }

    fn has_place_target(&self, target: InteractionTarget) -> bool {
        if self.selected_material() == 0 {
            return false;
        }
        self.build_target_positions(target.place, target.face)
            .into_iter()
            .any(|pos| {
                can_interact_with(&self.player, pos)
                    && self.world.voxels().get_voxel(pos).material == 0
            })
    }

    fn place_materials(&mut self, placements: &[(WorldPos, MaterialId)]) -> bool {
        if placements.is_empty() {
            return false;
        }
        if self.game_mode != GameMode::Creative {
            let mut requirements = FxHashMap::<MaterialId, u16>::default();
            for &(_, material) in placements {
                let count = requirements.entry(material).or_insert(0);
                *count = count
                    .checked_add(1)
                    .expect("build material requirement overflowed u16");
            }
            if requirements
                .iter()
                .any(|(&material, &count)| self.available_count(material) < count)
            {
                return false;
            }
            for (&material, &count) in &requirements {
                let extracted = extract_stack(&mut self.inventory, &self.items, material, count);
                assert_eq!(
                    extracted, count,
                    "inventory extraction must match validated build placement count"
                );
            }
        }
        let mut built_any = false;
        let mut built_shelter = false;
        for &(pos, material) in placements {
            let (placed, shelter) = self.place_material_at(pos, material);
            built_any |= placed;
            built_shelter |= shelter;
        }
        if built_shelter {
            self.apply_event("build_shelter", 1);
        }
        built_any
    }

    fn place_material_at(&mut self, pos: WorldPos, material: MaterialId) -> (bool, bool) {
        if material == self.robot_material() {
            let placed = self.deploy_robot(pos);
            if placed {
                self.placed_voxels.insert(pos);
            }
            return (placed, false);
        }
        let previous = self.world.get_voxel_lazy(pos);
        let built_shelter = place_voxel_for_player(&mut self.world, &self.materials, pos, material);
        let placed = self.world.get_voxel_lazy(pos);
        self.wake_voxel_simulation(pos, previous, placed);
        self.placed_voxels.insert(pos);
        if material == self.processor_material() {
            let state = self.default_processor_state(pos, material);
            self.machine_blocks.insert(pos, state.machine.clone());
            self.processor_radios.insert(pos, FxHashMap::default());
            self.processor_disks.insert(pos, FxHashMap::default());
            self.processor_blocks.insert(pos, state);
        } else if self.machines.get_by_material(material).is_some()
            || self.is_machine_panel_material(material)
        {
            let state = self.default_machine_state(pos, material);
            self.machine_blocks.entry(pos).or_insert(state);
        }
        if attach_voxel_to_power_grid(
            pos,
            material,
            &self.power_bindings,
            &self.materials,
            &self.machines,
            &mut self.simulation.power_grid,
        ) {
            self.simulation
                .active_chunks
                .activate(cosmos_simulate::SimKind::Signal, pos.to_chunk_and_local().0);
        }
        if Some(material) == self.materials.id_of("steam_engine") {
            self.apply_event("build_steam_engine", 1);
        }
        if Some(material) == self.materials.id_of("campfire") {
            let _ = self.ignite_campfire(pos);
        }
        if self.materials.get(material).is_some_and(|def| def.granular) {
            let below = WorldPos {
                x: pos.x,
                y: pos.y.saturating_sub(1),
                z: pos.z,
            };
            let gravity_m_s2 = self.local_gravity_magnitude_at(world_pos_center_dvec3(pos));
            let _ = self.falling_blocks.spawn_column_above(
                self.world.voxels_mut(),
                &self.materials,
                below,
                gravity_m_s2,
            );
        }
        self.pending_packets
            .push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                pos,
                material,
            }));
        (true, built_shelter)
    }

    fn capture_blueprint(&mut self, selection: BlueprintSelection) -> Blueprint {
        let (min, _) = blueprint_bounds(selection);
        let size = blueprint_selection_size(selection);
        let mut voxels = Vec::new();
        for z in 0..size[2] {
            for y in 0..size[1] {
                for x in 0..size[0] {
                    let pos = WorldPos {
                        x: min.x + i64::from(x),
                        y: min.y + i64::from(y),
                        z: min.z + i64::from(z),
                    };
                    let material = self.world.get_voxel_lazy(pos).material;
                    if material == 0 {
                        continue;
                    }
                    voxels.push(BlueprintVoxel {
                        local: LocalPos::new(
                            u8::try_from(x).expect("blueprint local x overflowed u8"),
                            u8::try_from(y).expect("blueprint local y overflowed u8"),
                            u8::try_from(z).expect("blueprint local z overflowed u8"),
                        ),
                        material,
                    });
                }
            }
        }
        Blueprint::new(
            [
                u8::try_from(size[0]).expect("blueprint width overflowed u8"),
                u8::try_from(size[1]).expect("blueprint height overflowed u8"),
                u8::try_from(size[2]).expect("blueprint depth overflowed u8"),
            ],
            voxels,
        )
    }

    fn place_blueprint(&mut self, origin: WorldPos, blueprint: &Blueprint) -> bool {
        let placements = self.collect_placeable_positions(blueprint.voxels.iter().map(|voxel| {
            (
                WorldPos {
                    x: origin.x + i64::from(voxel.local.x),
                    y: origin.y + i64::from(voxel.local.y),
                    z: origin.z + i64::from(voxel.local.z),
                },
                voxel.material,
            )
        }));
        self.place_materials(&placements)
    }

    fn remove_processor_block(&mut self, pos: WorldPos) {
        if let Some(processor) = self.processor_blocks.remove(&pos) {
            let _ = self.script_runtime.remove(processor.processor.runtime_id());
            if self
                .script_editor
                .as_ref()
                .is_some_and(|editor| editor.pos == pos)
            {
                self.script_editor = None;
            }
        }
        self.close_machine_panel_at(pos);
        self.machine_blocks.remove(&pos);
        self.processor_radios.remove(&pos);
        self.processor_disks.remove(&pos);
    }

    fn close_machine_panel_at(&mut self, pos: WorldPos) {
        if self.machine_panel.is_some_and(|panel| panel.pos == pos) {
            self.machine_panel = None;
        }
    }

    fn close_crafting_station_at(&mut self, pos: WorldPos) {
        if self
            .crafting_station
            .is_some_and(|station| station.pos == pos)
        {
            self.crafting_station = None;
        }
    }

    fn default_power_bindings(materials: &MaterialRegistry) -> PowerMaterialBindings {
        let mut bindings = PowerMaterialBindings::new();
        if let Some(gen_mat) = materials.id_of("generator") {
            bindings.bind(
                gen_mat,
                PowerBlockRole::Generator {
                    kind: GeneratorKind::Fuel {
                        max_output_watts: 400.0,
                        fuel_energy_joules: 0.0,
                        burn_rate_watts: 500.0,
                        efficiency: 0.8,
                    },
                    enabled: true,
                },
            );
        }
        if let Some(wire_mat) = materials.id_of("wire_block") {
            bindings.bind(wire_mat, PowerBlockRole::Wire);
        }
        if let Some(solar_mat) = materials.id_of("solar_panel") {
            bindings.bind(
                solar_mat,
                PowerBlockRole::Generator {
                    kind: GeneratorKind::Solar {
                        peak_output_watts: 250.0,
                    },
                    enabled: true,
                },
            );
        }
        bindings
    }

    fn is_crafting_station_material(&self, material: MaterialId) -> bool {
        material != 0
            && (Some(material) == self.materials.id_of("workbench")
                || Some(material) == self.materials.id_of("assembler")
                || Some(material) == self.materials.id_of("printer_3d"))
    }

    fn is_machine_panel_material(&self, material: MaterialId) -> bool {
        if material == 0 || material == self.processor_material() {
            return false;
        }
        self.machines.get_by_material(material).is_some()
            || Some(material) == self.materials.id_of("generator")
            || Some(material) == self.materials.id_of("solar_panel")
    }

    fn crafting_station_is_powered(&self, station_material: MaterialId) -> bool {
        if station_material == HAND_CRAFT_MACHINE_MATERIAL || self.game_mode == GameMode::Creative {
            return true;
        }
        let needs_power = self
            .machines
            .get_by_material(station_material)
            .is_some_and(|def| def.base_power_watts > 0.0);
        if !needs_power {
            return true;
        }
        let Some(station) = self.crafting_station else {
            return false;
        };
        if station.station_material != station_material {
            return false;
        }
        self.simulation.power_grid.satisfaction_at(station.pos) > 0.0
    }

    fn classify_recipe_category(recipe_name: &str, output_key: &str) -> &'static str {
        if recipe_name.contains("pickaxe")
            || recipe_name.contains("suit")
            || recipe_name.contains("parka")
            || recipe_name.contains("ration")
            || recipe_name.contains("probe")
        {
            if recipe_name.contains("space_suit") {
                "Space"
            } else {
                "Tools"
            }
        } else if recipe_name.contains("thruster")
            || recipe_name.contains("control_seat")
            || recipe_name.contains("fuel_tank")
            || recipe_name.contains("wing")
            || recipe_name.contains("hull")
            || recipe_name.contains("rocket_fuel")
            || output_key.contains("thruster")
            || output_key.contains("control_seat")
        {
            "Space"
        } else if recipe_name.contains("workbench")
            || recipe_name.contains("campfire")
            || recipe_name.contains("furnace")
            || recipe_name.contains("bed")
        {
            "Base"
        } else {
            "Industry"
        }
    }

    fn apply_craft_achievements(&mut self, recipe: &cosmos_core::recipe::RecipeDef) {
        let name = recipe.name.as_ref();
        let produces_item = |target: &str| {
            recipe
                .outputs
                .iter()
                .any(|slot| slot.item.as_deref() == Some(target))
        };
        let produces_steam_engine = self.materials.id_of("steam_engine").is_some_and(|mat| {
            recipe
                .outputs
                .iter()
                .any(|slot| slot.material == mat && slot.item.is_none())
        });
        if name == "craft_stone_pickaxe" || produces_item("stone_pickaxe") {
            self.apply_event("craft_stone_tool", 1);
        }
        if name == "craft_iron_pickaxe" || produces_item("iron_pickaxe") {
            self.apply_event("craft_iron_tool", 1);
        }
        if name == "craft_steam_engine" || produces_steam_engine {
            self.apply_event("build_steam_engine", 1);
        }
    }

    fn selected_mining_tool(&self) -> (u8, f32) {
        self.selected_item()
            .and_then(|stack| self.items.get(stack.item))
            .map_or((0u8, 1.0_f32), |def| match def.kind {
                ItemKind::Tool {
                    tier, efficiency, ..
                } => (tier, efficiency),
                _ => (0, 1.0),
            })
    }

    fn survival_required_tier(hardness: f32) -> u8 {
        // Survival lets bare hands collect stone and a stone pick collect
        // steel. Its harvest thresholds are one tier below the engine table.
        required_tier_for_hardness(hardness).saturating_sub(1)
    }

    fn mining_arm_speed_scale(&self) -> f32 {
        let left = f32::from(self.player.body.left_arm.health.min(100)) / 100.0;
        let right = f32::from(self.player.body.right_arm.health.min(100)) / 100.0;
        f32::midpoint(left, right).max(0.25)
    }

    fn generator_fuel_joules_for_item(&self, item_id: ItemId) -> Option<f32> {
        let def = self.items.get(item_id)?;
        match def.kind {
            ItemKind::Fuel { energy_per_unit } if energy_per_unit > 0.0 => {
                // `energy_per_unit` in items.toml is scaled in kJ (720 -> 720 kJ per coal chunk).
                Some(energy_per_unit * 1_000.0)
            }
            ItemKind::Block { material } if Some(material) == self.materials.id_of("wood") => {
                Some(180_000.0)
            }
            _ => None,
        }
    }

    fn power_badge_metrics_at(&self, pos: WorldPos, material: MaterialId) -> (f32, f32, f32) {
        let grid = &self.simulation.power_grid;
        if let Some(net_id) = grid.network_id_at(pos)
            && let Some(net) = grid.networks.iter().find(|n| n.id == net_id)
        {
            return (net.total_supply, net.total_demand, net.satisfaction);
        }
        if let Some(gen_state) = grid.generators.get(&pos) {
            let supply = gen_state.last_output_watts;
            let sat = if supply > 0.0 { 1.0 } else { 0.0 };
            return (supply, 0.0, sat);
        }
        let demand = grid.consumers.get(&pos).map_or_else(
            || {
                self.machines
                    .get_by_material(material)
                    .map_or(0.0, |def| def.base_power_watts.max(0.0))
            },
            |c| c.demand_watts.max(0.0),
        );
        let sat = grid.satisfaction_at(pos).clamp(0.0, 1.0);
        (demand * sat, demand, sat)
    }

    fn ignite_campfire(&mut self, pos: WorldPos) -> bool {
        let current = self.world.get_voxel_lazy(pos);
        if Some(current.material) != self.materials.id_of("campfire") {
            return false;
        }
        let heated = current.with_temperature_kelvin(900.0);
        let _ = self.world.set_voxel_lazy(pos, heated);
        self.wake_voxel_simulation(pos, current, heated);
        self.apply_event("light_campfire", 1);
        self.push_system_message("Campfire lit (900 K)");
        true
    }

    fn use_bed(&mut self, pos: WorldPos) -> bool {
        if Some(self.world.get_voxel_lazy(pos).material) != self.materials.id_of("bed_block") {
            return false;
        }
        let respawn = WorldPos {
            x: pos.x,
            y: pos.y.saturating_add(1),
            z: pos.z,
        };
        self.bed_respawn_point = Some(respawn);
        self.active_planet.spawn_point = Some(respawn);
        self.push_system_message(format!(
            "Respawn point set ({}, {}, {})",
            respawn.x, respawn.y, respawn.z
        ));
        true
    }

    fn ship_material_config(&self) -> ShipMaterialConfig {
        let mat_or_zero = |name: &str| self.materials.id_of(name).unwrap_or(0);
        let extra_hull = [
            "steel",
            "iron",
            "glass",
            "copper",
            "processor_block",
            "generator",
            "wire_block",
            "solar_panel",
        ]
        .into_iter()
        .filter_map(|name| self.materials.id_of(name));
        ShipMaterialConfig::new(
            mat_or_zero("control_seat"),
            mat_or_zero("thruster_block"),
            mat_or_zero("fuel_tank"),
            mat_or_zero("wing_block"),
            mat_or_zero("hull_block"),
        )
        .with_hull_materials(extra_hull)
        .with_initial_fuel_fraction(1.0)
    }

    #[allow(clippy::cast_precision_loss)]
    fn build_solar_system_gravity_and_atmosphere(&self) -> (GravityField, AtmosphereField) {
        let mut gravity = GravityField::new();
        let mut atmosphere = AtmosphereField::new();
        for (idx, planet) in self.planets.iter().enumerate() {
            let pid = (idx as u64) + 1;
            let center = world_pos_to_dvec3(planet.center);
            let radius = planet.radius.max(1) as f64;
            gravity.insert(GravitySource::new(pid, center, planet.mass_kg, radius));
            if planet.has_atmosphere && planet.atmosphere_height > 0 {
                let mut atm = PlanetaryAtmosphere::earth_like(
                    pid,
                    center,
                    radius,
                    planet.atmosphere_height as f64,
                );
                if planet.scale_height_m.is_finite() && planet.scale_height_m > 0.0 {
                    atm.scale_height_m = f64::from(planet.scale_height_m);
                }
                if planet.surface_pressure_pa.is_finite() && planet.surface_pressure_pa > 0.0 {
                    atm.surface_pressure_pa = f64::from(planet.surface_pressure_pa);
                }
                if planet.surface_temperature_k.is_finite() && planet.surface_temperature_k > 0.0 {
                    atm.surface_temperature_k = f64::from(planet.surface_temperature_k);
                }
                atmosphere.insert(atm);
            }
        }
        (gravity, atmosphere)
    }

    fn planet_by_gravity_id(&self, id: u64) -> Option<&PlanetDef> {
        let index = usize::try_from(id.checked_sub(1)?).ok()?;
        self.planets.get(index)
    }

    #[allow(clippy::cast_precision_loss)]
    fn dominant_planet_at(&self, world_pos: DVec3) -> Option<&PlanetDef> {
        self.planets.iter().max_by(|a, b| {
            let ca = world_pos_to_dvec3(a.center);
            let cb = world_pos_to_dvec3(b.center);
            let ga =
                GRAVITATIONAL_CONSTANT * a.mass_kg / (world_pos - ca).length_squared().max(1.0);
            let gb =
                GRAVITATIONAL_CONSTANT * b.mass_kg / (world_pos - cb).length_squared().max(1.0);
            ga.total_cmp(&gb)
        })
    }

    fn local_gravity_magnitude_at(&self, world_pos: DVec3) -> f64 {
        let Some(planet) = self.dominant_planet_at(world_pos) else {
            return self.active_planet.surface_gravity_m_s2().max(0.0);
        };
        let dist_sq = (world_pos - world_pos_to_dvec3(planet.center))
            .length_squared()
            .max(1.0);
        (GRAVITATIONAL_CONSTANT * planet.mass_kg / dist_sq).clamp(0.0, 100.0)
    }

    fn radial_up_at(&self, world_pos: DVec3) -> DVec3 {
        let Some(planet) = self.dominant_planet_at(world_pos) else {
            return DVec3::Y;
        };
        (world_pos - world_pos_to_dvec3(planet.center))
            .try_normalize()
            .unwrap_or(DVec3::Y)
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn resolve_ship_terrain_contact(
        body: &mut VoxelBody,
        world: &cosmos_voxel::VoxelWorld,
        gravity: &GravityField,
    ) {
        let world_com = body.world_center_of_mass();
        let Some(source) = gravity.dominant_source(world_com) else {
            return;
        };
        let radial_up = (world_com - source.center)
            .try_normalize()
            .unwrap_or(DVec3::Y);
        let mut max_penetration = 0.0_f64;
        let mut resting_on_ground = false;
        for local_wp in body.occupied_voxels_morton() {
            let center_w = body.local_to_world(DVec3::new(
                local_wp.x as f64 + 0.5,
                local_wp.y as f64 + 0.5,
                local_wp.z as f64 + 0.5,
            ));
            let sample_pos = dvec3_to_world_pos(center_w);
            if world.get_voxel(sample_pos).material != 0 {
                max_penetration = max_penetration.max(0.5);
                continue;
            }
            let below_pos = dvec3_to_world_pos(center_w - radial_up * 0.55);
            if world.get_voxel(below_pos).material != 0 {
                resting_on_ground = true;
            }
        }
        if max_penetration > 0.0 {
            body.position += radial_up * max_penetration;
            let v_radial = body.velocity.dot(radial_up);
            if v_radial < 0.0 {
                body.velocity -= radial_up * v_radial;
                body.velocity *= 0.85;
                body.angular_velocity *= 0.75;
            }
        } else if resting_on_ground {
            let v_radial = body.velocity.dot(radial_up);
            if v_radial < 0.0 {
                body.velocity -= radial_up * v_radial;
                body.velocity *= 0.92;
                body.angular_velocity *= 0.85;
            }
        }
    }

    fn toggle_robot_mode(&mut self, pos: WorldPos) -> bool {
        let Some(id) = self.robot_id_at(pos) else {
            return false;
        };
        let robot = self
            .robots
            .get_mut(&id)
            .expect("robot id lookup must resolve to a stored robot");
        robot.mode = match robot.mode {
            RobotMode::Idle => RobotMode::MineAndSmelt,
            RobotMode::MineAndSmelt => RobotMode::Idle,
        };
        true
    }

    fn nearest_ore_voxel(&mut self, origin: WorldPos, radius: i64) -> Option<WorldPos> {
        let ore = self.iron_ore_material();
        let mut best = None;
        let mut best_distance = i64::MAX;
        for dz in -radius..=radius {
            for dy in -radius..=radius {
                for dx in -radius..=radius {
                    let pos = WorldPos {
                        x: origin.x + dx,
                        y: origin.y + dy,
                        z: origin.z + dz,
                    };
                    if self.world.get_voxel_lazy(pos).material != ore {
                        continue;
                    }
                    let distance = dx.abs() + dy.abs() + dz.abs();
                    if distance < best_distance {
                        best_distance = distance;
                        best = Some(pos);
                    }
                }
            }
        }
        best
    }

    fn nearest_machine_pos(&self, origin: WorldPos) -> Option<WorldPos> {
        self.machine_blocks
            .keys()
            .min_by_key(|pos| {
                (pos.x - origin.x).abs() + (pos.y - origin.y).abs() + (pos.z - origin.z).abs()
            })
            .copied()
    }

    fn offset_world_pos(origin: WorldPos, offset: CellOffset) -> WorldPos {
        WorldPos {
            x: origin.x + i64::from(offset.dx),
            y: origin.y + i64::from(offset.dy),
            z: origin.z + i64::from(offset.dz),
        }
    }

    fn sample_script_creatures(&self) -> Vec<CreatureSensorSample> {
        self.creatures
            .iter()
            .map(|(id, creature)| {
                let def = self.find_creature_def(&creature.species_name);
                let hostile = behavior_tree_can_attack(
                    self.world
                        .behaviors()
                        .get(&def.behavior)
                        .unwrap_or_else(|| panic!("missing behavior tree {}", def.behavior)),
                );
                CreatureSensorSample {
                    id: *id,
                    species: creature.species_name.clone(),
                    pos: creature.actor.pose().position,
                    health: creature.health,
                    hostile,
                }
            })
            .collect()
    }

    fn sample_script_cell(
        &mut self,
        samples: &mut ScriptSensorSamples,
        origin: WorldPos,
        offset: CellOffset,
    ) {
        let target = Self::offset_world_pos(origin, offset);
        let (coord, local) = target.to_chunk_and_local();
        samples
            .sensed_voxels
            .insert(offset, self.world.get_voxel_lazy(target).material);
        if let Some(signal) = self.signal_state.voxels.get(&target) {
            samples.signal_values.insert(
                SignalSampleKey {
                    offset,
                    channel: signal.channel,
                },
                signal.strength,
            );
        }
        if let Some(machine) = self.machine_blocks.get(&target) {
            let status = match machine.state.status() {
                MachineStatus::Idle => ScriptMachineStatus::Idle,
                MachineStatus::Working => ScriptMachineStatus::Working,
                MachineStatus::Blocked => ScriptMachineStatus::Blocked,
                MachineStatus::Unpowered => ScriptMachineStatus::Unpowered,
            };
            samples.machine_statuses.insert(offset, status);
            samples.machine_progress.insert(
                offset,
                machine
                    .state
                    .progress_fraction(&self.recipes)
                    .clamp(0.0, 1.0),
            );
            let demand_w = i32_to_f32(machine_power_demand_milliwatts(
                self.machines.get_by_material(machine.actor.material),
            )) / 1000.0;
            let sat = f32::from(power_satisfaction_milli(machine.state.powered)) / 1000.0;
            samples.power_supply_w.insert(offset, demand_w * sat);
            samples.power_demand_w.insert(offset, demand_w);
            samples.power_satisfaction.insert(offset, sat);
        }
        if let Some(chunk_agri) = self.agriculture.get(&coord) {
            if let Some(soil) = chunk_agri.soils.get(&local) {
                samples.soil_moisture.insert(offset, soil.moisture);
                samples.soil_nutrient.insert(offset, soil.nutrient);
            }
            if let Some(crop) = chunk_agri.crops.get(&local) {
                samples.crop_stage.insert(offset, crop.stage);
                samples.crop_harvestable.insert(offset, crop.harvestable);
            }
        }
        if let Some(logistics) = self.logistics_blocks.get(&target) {
            if let Some(items) = logistics.container_material_items(&self.items) {
                samples.container_items.insert(
                    offset,
                    items
                        .into_iter()
                        .map(|(material, count)| ContainerItemSample { material, count })
                        .collect(),
                );
                samples.container_capacities.insert(
                    offset,
                    logistics
                        .container_capacity()
                        .expect("container items require container capacity"),
                );
            }
            if let Some(speed) = logistics.belt_speed() {
                samples.belt_speeds.insert(offset, speed);
            }
        }
        if let Some(mechanical) = self.mechanical_blocks.get(&target) {
            let kind = match &mechanical.kind {
                MechanicalKind::Piston { .. } => MechanicalSampleKind::Piston,
                MechanicalKind::Motor { .. } => MechanicalSampleKind::Motor,
                MechanicalKind::Hinge { .. } => MechanicalSampleKind::Hinge,
                MechanicalKind::Rotator => MechanicalSampleKind::Rotator,
            };
            samples.mechanical_samples.insert(
                offset,
                MechanicalSample {
                    kind,
                    current_value: mechanical.current_value,
                    target_value: mechanical.target_value,
                },
            );
        }
    }

    fn sample_script_context(&mut self, pos: WorldPos) -> ScriptTickContext {
        let facing = self
            .processor_blocks
            .get(&pos)
            .unwrap_or_else(|| panic!("missing processor block state at {pos:?}"))
            .machine
            .actor
            .pose
            .facing;
        let creature_samples = self.sample_script_creatures();
        let mut samples = ScriptSensorSamples::default();
        for dz in -SCRIPT_SENSOR_RANGE..=SCRIPT_SENSOR_RANGE {
            for dy in -SCRIPT_SENSOR_RANGE..=SCRIPT_SENSOR_RANGE {
                for dx in -SCRIPT_SENSOR_RANGE..=SCRIPT_SENSOR_RANGE {
                    self.sample_script_cell(&mut samples, pos, CellOffset::new(dx, dy, dz));
                }
            }
        }
        let processor_voxel = self.world.get_voxel_lazy(pos);
        ScriptTickContext {
            world_seed: self.active_planet.seed,
            tick: self.world_tick,
            sensor_distance_m: sensor_distance_ahead(pos, facing, SCRIPT_SENSOR_RANGE, |target| {
                self.world.get_voxel_lazy(target).material
            }),
            temperature_k: processor_voxel.temperature_kelvin(),
            pressure_pa: processor_voxel.pressure_pascal(),
            soil_moisture: samples.soil_moisture,
            soil_nutrient: samples.soil_nutrient,
            crop_stage: samples.crop_stage,
            crop_harvestable: samples.crop_harvestable,
            container_items: samples.container_items,
            container_capacities: samples.container_capacities,
            belt_speeds: samples.belt_speeds,
            mechanical_samples: samples.mechanical_samples,
            thruster_sample: self.processor_thrusters.get(&pos).copied(),
            orbit_sample: self.processor_orbits.get(&pos).copied(),
            creature_samples,
            sensed_voxels: samples.sensed_voxels,
            signal_values: samples.signal_values,
            machine_statuses: samples.machine_statuses,
            machine_progress: samples.machine_progress,
            power_supply_w: samples.power_supply_w,
            power_demand_w: samples.power_demand_w,
            power_satisfaction: samples.power_satisfaction,
            radio_messages: self.processor_radios.get(&pos).cloned().unwrap_or_default(),
            disk_pages: self.processor_disks.get(&pos).cloned().unwrap_or_default(),
            ..ScriptTickContext::default()
        }
    }

    fn apply_voxel_script_effect(
        &mut self,
        processor_pos: WorldPos,
        effect: &ScriptEffect,
    ) -> Result<(), String> {
        match *effect {
            ScriptEffect::PlaceVoxel { offset, material } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                if self.world.get_voxel_lazy(target).material != 0 {
                    return Err(format!("script place target {target:?} is occupied"));
                }
                let _ = self
                    .world
                    .set_voxel_lazy(target, cosmos_core::voxel::Voxel::solid(material));
                self.placed_voxels.insert(target);
                self.pending_packets
                    .push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                        pos: target,
                        material,
                    }));
                Ok(())
            }
            ScriptEffect::RemoveVoxel { offset } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                if self.world.get_voxel_lazy(target).material == 0 {
                    return Err(format!("script remove target {target:?} is empty"));
                }
                let _ = self
                    .world
                    .set_voxel_lazy(target, cosmos_core::voxel::Voxel::VACUUM);
                self.placed_voxels.remove(&target);
                self.pending_packets
                    .push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                        pos: target,
                        material: 0,
                    }));
                Ok(())
            }
            _ => unreachable!("non-voxel script effect routed to voxel handler"),
        }
    }

    fn apply_combat_script_effect(
        &mut self,
        processor_pos: WorldPos,
        effect: &ScriptEffect,
    ) -> Result<(), String> {
        match *effect {
            ScriptEffect::TargetCreature { id } => {
                if !self.creatures.contains_key(&id) {
                    return Err(format!("script target creature {id} is missing"));
                }
                let Some(processor) = self.processor_blocks.get_mut(&processor_pos) else {
                    panic!("missing processor block state at {processor_pos:?}");
                };
                processor.target_creature = Some(id);
                Ok(())
            }
            ScriptEffect::FireWeapon => {
                let Some(target_id) = self
                    .processor_blocks
                    .get(&processor_pos)
                    .and_then(|processor| processor.target_creature)
                else {
                    return Err("script weapon has no selected creature".into());
                };
                let Some(target_pos) = self
                    .creatures
                    .get(&target_id)
                    .map(|creature| creature.actor.pose().position)
                else {
                    return Err(format!(
                        "script weapon target creature {target_id} is missing"
                    ));
                };
                let dx = target_pos.x - processor_pos.x;
                let dy = target_pos.y - processor_pos.y;
                let dz = target_pos.z - processor_pos.z;
                let max_distance_sq =
                    i128::from(SCRIPT_ACTION_RANGE) * i128::from(SCRIPT_ACTION_RANGE);
                let distance_sq = i128::from(dx) * i128::from(dx)
                    + i128::from(dy) * i128::from(dy)
                    + i128::from(dz) * i128::from(dz);
                if distance_sq > max_distance_sq {
                    return Err(format!(
                        "script weapon target creature {target_id} is out of range from {processor_pos:?}"
                    ));
                }
                let Some(creature) = self.remove_creature_by_id(target_id) else {
                    return Err(format!(
                        "script weapon target creature {target_id} is missing"
                    ));
                };
                let def = self.find_creature_def(&creature.species_name);
                self.queue_creature_death(target_id, &creature, &def);
                Ok(())
            }
            _ => unreachable!("non-combat script effect routed to combat handler"),
        }
    }

    fn apply_agri_script_effect(
        &mut self,
        processor_pos: WorldPos,
        effect: &ScriptEffect,
    ) -> Result<(), String> {
        match *effect {
            ScriptEffect::AgricultureHarvest { offset } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                harvest_crop(
                    self.world.voxels_mut(),
                    &mut self.agriculture,
                    &self.crops,
                    target,
                )
                .map_err(|error| {
                    format!("script agri.harvest target {target:?} failed: {error}")
                })?;
                self.placed_voxels.remove(&target);
                Ok(())
            }
            ScriptEffect::AgriculturePlant {
                offset,
                seed_material,
            } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                plant_crop(
                    self.world.voxels_mut(),
                    &mut self.agriculture,
                    &self.crops,
                    target,
                    seed_material,
                )
                .map_err(|error| format!("script agri.plant target {target:?} failed: {error}"))?;
                self.placed_voxels.insert(target);
                Ok(())
            }
            ScriptEffect::AgricultureFertilize { offset } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                fertilize_crop(&mut self.agriculture, target).map_err(|error| {
                    format!("script agri.fertilize target {target:?} failed: {error}")
                })
            }
            _ => unreachable!("non-agri script effect routed to agri handler"),
        }
    }

    fn apply_actuator_script_effect(
        &mut self,
        processor_pos: WorldPos,
        effect: &ScriptEffect,
    ) -> Result<(), String> {
        match *effect {
            ScriptEffect::SetMotorAngularVelocity { offset, rad_per_s } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                set_motor_angular_velocity(&mut self.mechanical_blocks, target, rad_per_s).map_err(
                    |error| {
                        format!(
                            "script actuator.motor_set_angular_velocity target {target:?} failed: {error}"
                        )
                    },
                )
            }
            ScriptEffect::SetPistonTarget {
                offset,
                extension_m,
            } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                set_piston_target(&mut self.mechanical_blocks, target, extension_m).map_err(
                    |error| {
                        format!(
                            "script actuator.piston_set_target target {target:?} failed: {error}"
                        )
                    },
                )
            }
            ScriptEffect::SetHingeAngle { offset, angle_rad } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                let Some(state) = self.mechanical_blocks.get_mut(&target) else {
                    return Err(format!(
                        "script actuator.hinge_set_angle target {target:?} is missing mechanical state"
                    ));
                };
                let MechanicalKind::Hinge { max_angle } = state.kind else {
                    return Err(format!(
                        "script actuator.hinge_set_angle target {target:?} is not a hinge"
                    ));
                };
                if angle_rad.abs() > max_angle {
                    return Err(format!(
                        "script actuator.hinge_set_angle angle {angle_rad} exceeds max {max_angle}"
                    ));
                }
                state.target_value = angle_rad;
                Ok(())
            }
            ScriptEffect::SetThrusterPower { fraction } => {
                let Some(thruster) = self.processor_thrusters.get_mut(&processor_pos) else {
                    return Err(format!(
                        "script actuator.thruster_set_power processor {processor_pos:?} is missing thruster state"
                    ));
                };
                thruster.target_power = fraction;
                Ok(())
            }
            _ => unreachable!("non-actuator script effect routed to actuator handler"),
        }
    }

    fn apply_io_script_effect(
        &mut self,
        processor_pos: WorldPos,
        effect: ScriptEffect,
    ) -> Result<(), String> {
        match effect {
            ScriptEffect::RadioSend { channel, payload } => {
                for queues in self.processor_radios.values_mut() {
                    queues
                        .entry(channel)
                        .or_insert_with(VecDeque::new)
                        .push_back(payload.clone());
                }
                Ok(())
            }
            ScriptEffect::RadioConsume { channel } => {
                let Some(queues) = self.processor_radios.get_mut(&processor_pos) else {
                    return Err(format!(
                        "script radio consume missing processor queues at {processor_pos:?}"
                    ));
                };
                let Some(queue) = queues.get_mut(&channel) else {
                    return Err(format!(
                        "script radio consume missing channel {channel} at {processor_pos:?}"
                    ));
                };
                let Some(_) = queue.pop_front() else {
                    return Err(format!(
                        "script radio consume found empty channel {channel} at {processor_pos:?}"
                    ));
                };
                Ok(())
            }
            ScriptEffect::DiskWrite { addr, data } => {
                self.processor_disks
                    .entry(processor_pos)
                    .or_default()
                    .insert(addr, data);
                Ok(())
            }
            ScriptEffect::SignalWrite {
                offset,
                value,
                channel,
            } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                self.signal_state.voxels.insert(
                    target,
                    SignalVoxelState {
                        channel,
                        strength: value,
                    },
                );
                Ok(())
            }
            _ => unreachable!("non-io script effect routed to io handler"),
        }
    }

    fn apply_logistics_script_effect(
        &mut self,
        processor_pos: WorldPos,
        effect: &ScriptEffect,
    ) -> Result<(), String> {
        match *effect {
            ScriptEffect::ContainerInsert {
                offset,
                material,
                count,
            } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                let Some(logistics) = self.logistics_blocks.get_mut(&target) else {
                    return Err(format!(
                        "script container insert target {target:?} is missing"
                    ));
                };
                let Some(item) = self.items.item_for_material(material) else {
                    return Err(format!(
                        "script container insert material {material} has no backing item"
                    ));
                };
                if logistics.container_insert(ItemStack {
                    item,
                    count,
                    durability: None,
                }) {
                    Ok(())
                } else {
                    Err(format!("script container insert target {target:?} is full"))
                }
            }
            ScriptEffect::ContainerExtract {
                offset,
                material,
                count,
            } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                let Some(logistics) = self.logistics_blocks.get_mut(&target) else {
                    return Err(format!(
                        "script container extract target {target:?} is missing"
                    ));
                };
                let Some(item) = self.items.item_for_material(material) else {
                    return Err(format!(
                        "script container extract material {material} has no backing item"
                    ));
                };
                let extracted = logistics.container_extract(item, count);
                if extracted == count {
                    Ok(())
                } else {
                    Err(format!(
                        "script container extract target {target:?} expected {count} but removed {extracted}"
                    ))
                }
            }
            ScriptEffect::SorterSetFilter { offset, material } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                let Some(logistics) = self.logistics_blocks.get_mut(&target) else {
                    return Err(format!(
                        "script sorter set_filter target {target:?} is missing"
                    ));
                };
                logistics.set_sorter_filter(Some(material));
                Ok(())
            }
            _ => unreachable!("non-logistics script effect routed to logistics handler"),
        }
    }

    fn apply_script_effect(
        &mut self,
        processor_pos: WorldPos,
        effect: ScriptEffect,
    ) -> Result<(), String> {
        match effect {
            ScriptEffect::Print(text) => {
                if let Some(editor) = &mut self.script_editor
                    && editor.pos == processor_pos
                {
                    editor.push_terminal(ScriptMessageKind::Info, text.clone());
                }
                self.pending_packets.push(ServerPacket::ScriptOutput {
                    pos: processor_pos,
                    text,
                });
                Ok(())
            }
            ScriptEffect::DisplayClear | ScriptEffect::DisplayPixel { .. } => Ok(()),
            ScriptEffect::Log { level, message } => {
                if let Some(editor) = &mut self.script_editor
                    && editor.pos == processor_pos
                {
                    editor.push_terminal(
                        ScriptMessageKind::Info,
                        format!("[{}] {message}", level.as_str()),
                    );
                }
                Ok(())
            }
            ScriptEffect::PlaceVoxel { .. } | ScriptEffect::RemoveVoxel { .. } => {
                self.apply_voxel_script_effect(processor_pos, &effect)
            }
            ScriptEffect::TargetCreature { .. } | ScriptEffect::FireWeapon => {
                self.apply_combat_script_effect(processor_pos, &effect)
            }
            ScriptEffect::SetMachineRecipe {
                offset,
                recipe_name,
            } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                let Some(machine) = self.machine_blocks.get_mut(&target) else {
                    return Err(format!(
                        "script machine set_recipe target {target:?} is missing"
                    ));
                };
                let Some((recipe_id, _)) = self.recipes.iter().enumerate().find(|(_, recipe)| {
                    recipe.name.as_ref() == recipe_name
                        && recipe.machine_material == machine.actor.material
                }) else {
                    return Err(format!(
                        "script machine set_recipe unknown recipe {recipe_name} for material {}",
                        machine.actor.material
                    ));
                };
                let recipe_id = u16::try_from(recipe_id)
                    .expect("recipe registry index must fit within RecipeId");
                machine.state.set_recipe(Some(recipe_id));
                Ok(())
            }
            ScriptEffect::AgricultureHarvest { .. }
            | ScriptEffect::AgriculturePlant { .. }
            | ScriptEffect::AgricultureFertilize { .. } => {
                self.apply_agri_script_effect(processor_pos, &effect)
            }
            ScriptEffect::SetMotorAngularVelocity { .. }
            | ScriptEffect::SetPistonTarget { .. }
            | ScriptEffect::SetHingeAngle { .. }
            | ScriptEffect::SetThrusterPower { .. } => {
                self.apply_actuator_script_effect(processor_pos, &effect)
            }
            ScriptEffect::RadioSend { .. }
            | ScriptEffect::RadioConsume { .. }
            | ScriptEffect::DiskWrite { .. }
            | ScriptEffect::SignalWrite { .. } => {
                self.apply_io_script_effect(processor_pos, effect)
            }
            ScriptEffect::ContainerInsert { .. }
            | ScriptEffect::ContainerExtract { .. }
            | ScriptEffect::SorterSetFilter { .. } => {
                self.apply_logistics_script_effect(processor_pos, &effect)
            }
        }
    }

    fn tick_scripts(&mut self) {
        let active = self
            .processor_blocks
            .values()
            .filter(|processor| processor.processor.running)
            .map(|processor| (processor.processor.runtime_id(), processor.processor.pos))
            .collect::<Vec<_>>();
        if active.is_empty() {
            return;
        }
        let budgets = self
            .script_runtime
            .allocated_budgets(GlobalScriptBudget::default());
        let contexts = active
            .iter()
            .map(|(id, pos)| (*id, self.sample_script_context(*pos)))
            .collect::<FxHashMap<_, _>>();
        for result in self.script_runtime.tick(&budgets, contexts) {
            match result {
                ScriptTickResult::Output(output) => {
                    for effect in output.effects {
                        if let Err(error) = self.apply_script_effect(output.pos, effect) {
                            if let Some(editor) = &mut self.script_editor
                                && editor.pos == output.pos
                            {
                                editor
                                    .push_terminal(ScriptMessageKind::RuntimeError, error.clone());
                                editor.running = false;
                            }
                            self.pending_packets.push(ServerPacket::ScriptError {
                                pos: output.pos,
                                error,
                            });
                            let Some(processor) = self.processor_blocks.get_mut(&output.pos) else {
                                panic!("script output missing processor block at {:?}", output.pos);
                            };
                            self.script_runtime
                                .stop(processor.processor.runtime_id())
                                .expect("stop processor after local script error");
                            processor.processor.running = false;
                            break;
                        }
                    }
                }
                ScriptTickResult::Trap(trap) => {
                    let Some(processor) = self.processor_blocks.get_mut(&trap.pos) else {
                        panic!("script trap missing processor block at {:?}", trap.pos);
                    };
                    if trap.circuit_breaker_tripped {
                        processor.processor.running = false;
                    }
                    if let Some(editor) = &mut self.script_editor
                        && editor.pos == trap.pos
                    {
                        if trap.circuit_breaker_tripped {
                            editor.running = false;
                        }
                        editor.push_terminal(ScriptMessageKind::RuntimeError, trap.error.clone());
                    }
                    self.pending_packets.push(ServerPacket::ScriptError {
                        pos: trap.pos,
                        error: trap.error,
                    });
                }
            }
        }
    }

    fn serialized_disk_pages(&self, pos: WorldPos) -> Vec<ScriptDiskPageRecord> {
        let mut pages = self
            .processor_disks
            .get(&pos)
            .into_iter()
            .flat_map(|disk| disk.iter())
            .map(|(addr, data)| ScriptDiskPageRecord {
                addr: u64::from(*addr),
                data: data.clone(),
            })
            .collect::<Vec<_>>();
        pages.sort_by_key(|page| page.addr);
        pages
    }

    fn tick_agriculture(&mut self) {
        let active = self.agriculture.keys().copied().collect::<Vec<_>>();
        let _ = AuthoritativeSimulation::step_agriculture_chunks(
            self.world.voxels_mut(),
            &mut self.agriculture,
            &active,
            &self.crops,
            &self.materials,
            AgricultureConfig::default(),
            self.active_planet.center,
            None,
        );
    }

    fn record_player_scent(&mut self, pos: WorldPos) {
        if self.scent_trail.back().copied() == Some(pos) {
            return;
        }
        self.scent_trail.push_back(pos);
        while self.scent_trail.len() > 64 {
            let _ = self.scent_trail.pop_front();
        }
    }

    fn populate_habitat(&mut self, initial: bool) -> bool {
        let before = self.creatures.len();
        let origin = self.player_position();
        let chunk = origin.to_chunk_and_local().0;
        let mut eligible = self
            .world
            .creatures()
            .iter()
            .filter(|def| {
                let conditions = &def.spawn_conditions;
                spawn_allows_planet_type_runtime(conditions, self.active_planet.planet_kind.tag())
                    && (initial
                        || self
                            .world_tick
                            .is_multiple_of(u64::from(conditions.spawn_interval_ticks)))
            })
            .map(|def| def.name.clone())
            .collect::<Vec<_>>();
        eligible.sort_unstable();
        for name in eligible {
            let def = self.find_creature_def(&name);
            let roll = cosmos_engine::fauna::chunk_spawn_rng_u64(
                self.active_planet.seed,
                chunk,
                self.world_tick,
                &name,
            );
            let [min, max] = def.spawn_conditions.group_size.map(usize::from);
            let count = min
                + usize::try_from(roll % u64::try_from(max - min + 1).expect("group size"))
                    .expect("bounded group");
            let mut anchor = origin;
            // Independent groups outside interaction reach, then pack members
            // within a few metres of their first successful candidate.
            for ordinal in 0..count {
                if self.creatures.len() >= cosmos_engine::fauna::DEFAULT_POPULATION_CAP {
                    break;
                }
                let Some(pos) = self.find_habitat(
                    &def,
                    anchor,
                    roll.rotate_left(u32::try_from(ordinal).expect("group size")),
                    ordinal == 0,
                ) else {
                    break;
                };
                self.spawn_creature(&def, pos);
                anchor = pos;
            }
        }
        self.creatures.len() != before
    }

    fn find_habitat(
        &mut self,
        def: &CreatureDef,
        anchor: WorldPos,
        roll: u64,
        first: bool,
    ) -> Option<WorldPos> {
        let conditions = &def.spawn_conditions;
        // A group gets a bounded set of radial columns per spawn attempt.
        for attempt in 0..32_u32 {
            let Some(column) = self.active_planet.habitat_column(
                self.world.biomes(),
                def,
                anchor,
                roll.rotate_left(attempt * 2),
                first,
            ) else {
                continue;
            };
            let [cold, hot] = conditions.temperature_range;
            for pos in column {
                let altitude = self.active_planet.altitude_m(pos);
                if !(conditions.altitude_range[0]..=conditions.altitude_range[1])
                    .contains(&altitude)
                    || !self.creature_step_allowed(def, pos)
                {
                    continue;
                }
                let coord = pos.to_chunk_and_local().0;
                let occupied = self
                    .creatures
                    .values()
                    .filter(|c| {
                        c.species_name == def.name
                            && c.actor.pose().position.to_chunk_and_local().0 == coord
                    })
                    .count();
                if occupied >= usize::from(conditions.max_per_chunk) {
                    break;
                }
                let [low, high] = conditions.light_range;
                if (low..=high).contains(&self.estimate_light_level(pos)) {
                    let local = cosmos_planet::generator::surface_habitat(
                        &self.active_planet,
                        self.world.biomes(),
                        pos,
                    );
                    if local.biome.creature_species.contains(&def.name)
                        && (cold..=hot).contains(&local.temperature_k)
                    {
                        return Some(pos);
                    }
                }
            }
        }
        None
    }

    fn find_creature_def(&self, species_name: &str) -> CreatureDef {
        self.world
            .creatures()
            .get_by_name(species_name)
            .unwrap_or_else(|| panic!("missing creature species {species_name}"))
            .clone()
    }

    fn local_daylight(&self, pos: WorldPos) -> f32 {
        let sun = glam::Vec3::from_array(crate::world_time::sun_direction(self.world_tick));
        sun.dot(self.radial_up_at(world_pos_center_dvec3(pos)).as_vec3())
            .max(0.0)
    }

    fn estimate_light_level(&mut self, pos: WorldPos) -> f32 {
        let mut light = self.local_daylight(pos);
        for step in 1..=16 {
            let sample = self.active_planet.habitat_offset(pos, 0, step, 0);
            let material = self.world.get_voxel_lazy(sample).material;
            if material != 0 {
                light *= 1.0 - self.materials[material].optical.opacity;
                if light <= 0.0 {
                    break;
                }
            }
        }
        light
    }

    fn sample_voxel_temperature_kelvin(&mut self, pos: WorldPos) -> f32 {
        let body_voxel = self.world.get_voxel_lazy(pos);
        if body_voxel.material == 0 {
            return body_voxel.temperature_kelvin();
        }
        let up = self.active_planet.radial_up_step(pos);
        let head_voxel = self.world.get_voxel_lazy(WorldPos {
            x: pos.x + up[0],
            y: pos.y + up[1],
            z: pos.z + up[2],
        });
        if head_voxel.material == 0 {
            head_voxel.temperature_kelvin()
        } else {
            body_voxel.temperature_kelvin()
        }
    }

    fn sample_survival_environment(&mut self, pos: WorldPos) -> SurvivalEnvironment {
        let (head_pos, offset) = self.eye_cell();
        let up = self.active_planet.radial_up_step(head_pos);
        let body_voxel = self.world.get_voxel_lazy(pos);
        let mut head_voxel = self.world.get_voxel_lazy(head_pos);
        let mut head_submerged = false;
        if let Some(fill) =
            cosmos_engine::player_sim::body::Immersion::liquid_height(&head_voxel, &self.materials)
        {
            let vertical = glam::I64Vec3::from_array(up).as_dvec3();
            let height = (offset.as_dvec3() - 0.5).dot(vertical) + 0.5;
            head_submerged = height < fill;
            if !head_submerged {
                // A partly filled cell only stores one phase. Sample the gas
                // immediately above the free surface for oxygen and pressure.
                head_voxel = self.world.get_voxel_lazy(WorldPos {
                    x: head_pos.x + up[0],
                    y: head_pos.y + up[1],
                    z: head_pos.z + up[2],
                });
            }
        }

        let ambient_temperature_k = if body_voxel.material == 0 {
            body_voxel.temperature_kelvin()
        } else if head_voxel.material == 0 {
            head_voxel.temperature_kelvin()
        } else {
            body_voxel.temperature_kelvin()
        };
        let ambient_pressure_pa = head_voxel.pressure_pascal();
        let air_id = self.materials.id_of("air");
        let oxygen_id = self.materials.id_of("oxygen");
        let breathable_gas = !head_submerged
            && head_voxel.fluid_level > 0
            && (Some(head_voxel.fluid_type) == air_id || Some(head_voxel.fluid_type) == oxygen_id);

        SurvivalEnvironment {
            ambient_temperature_k,
            ambient_pressure_pa,
            breathable_gas,
            head_submerged,
            radiation_flux_sv_per_s: 0.0,
        }
    }

    fn sync_survival_meters(&mut self) {
        // Maps `[304.15 K, 310.15 K]` linearly into the legacy `0..=100` meter range while
        // `body_temperature_kelvin()` exposes the exact unclamped SI core temperature.
        const BODY_TEMP_METER_MIN_K: f32 = 304.15;
        const BODY_TEMP_METER_SPAN_K: f32 = 6.0;
        let temp_meter = ((self.player_stats.body_temperature_k - BODY_TEMP_METER_MIN_K)
            / BODY_TEMP_METER_SPAN_K)
            * 100.0;
        let rad_meter = self.player_stats.radiation_dose_sv * 100.0;
        self.stats = SurvivalStats {
            health: SurvivalMeter::new(round_clamped_u16(
                self.player_stats.health,
                0,
                SurvivalMeter::MAX,
            )),
            hunger: SurvivalMeter::new(round_clamped_u16(
                self.player_stats.hunger,
                0,
                SurvivalMeter::MAX,
            )),
            oxygen: SurvivalMeter::new(round_clamped_u16(
                self.player_stats.oxygen,
                0,
                SurvivalMeter::MAX,
            )),
            body_temperature: SurvivalMeter::new(round_clamped_u16(
                temp_meter,
                0,
                SurvivalMeter::MAX,
            )),
            radiation: SurvivalMeter::new(round_clamped_u16(rad_meter, 0, SurvivalMeter::MAX)),
        };
    }

    fn classify_death_cause(&self, outcome: SurvivalTickOutcome) -> DeathCause {
        if outcome.thermal_damage > 0.0
            && outcome.thermal_damage >= outcome.suffocation_damage
            && outcome.thermal_damage >= outcome.radiation_damage
            && outcome.thermal_damage >= outcome.starvation_damage
        {
            if self.player_stats.body_temperature_k < CORE_TEMP_SAFE_MIN_K {
                DeathCause::Hypothermia
            } else if self.player_stats.body_temperature_k > CORE_TEMP_SAFE_MAX_K {
                DeathCause::Hyperthermia
            } else {
                DeathCause::Injury
            }
        } else if outcome.suffocation_damage > 0.0
            && outcome.suffocation_damage >= outcome.radiation_damage
            && outcome.suffocation_damage >= outcome.starvation_damage
        {
            DeathCause::Suffocation
        } else if outcome.radiation_damage > 0.0
            && outcome.radiation_damage >= outcome.starvation_damage
        {
            DeathCause::Radiation
        } else if outcome.starvation_damage > 0.0 {
            DeathCause::Starvation
        } else {
            DeathCause::Injury
        }
    }

    fn tick_survival(&mut self) -> bool {
        if self.game_mode != GameMode::Survival {
            return false;
        }
        if self.death_state.is_some() {
            return true;
        }
        let before = self.player_stats;
        let torso_ratio = f32::from(self.player.body.torso.health.min(100)) / 100.0;
        self.player_stats.sync_max_health_from_torso(torso_ratio);
        let env = self.sample_survival_environment(self.player_position());
        let outcome = self
            .player_stats
            .step(&env, &self.equipment, false, TICK_DT_SECONDS);
        if outcome.dead {
            self.death_count = self.death_count.saturating_add(1);
            let cause = self.classify_death_cause(outcome);
            self.death_state = Some(DeathState {
                cause,
                elapsed_seconds: 0.0,
                death_count: self.death_count,
            });
        }
        self.sync_survival_meters();
        self.player_stats != before || self.death_state.is_some()
    }

    fn approximate_temperature(&mut self, pos: WorldPos) -> f32 {
        self.sample_voxel_temperature_kelvin(pos)
    }

    fn spawn_creature(&mut self, def: &CreatureDef, pos: WorldPos) {
        let material = creature_display_material_runtime(def, self.active_planet.surface_material);
        let replaced = self
            .world
            .set_voxel_lazy(pos, cosmos_core::voxel::Voxel::solid(material));
        assert!(
            replaced.material == 0 || matches!(def.locomotion, LocomotionType::Burrowing { .. }),
            "creature spawn at {pos:?} replaced non-empty voxel {}",
            replaced.material
        );
        let id = self.next_actor_id;
        self.next_actor_id += 1;
        let creature = CreatureState {
            actor: CreatureActorState::new(pos, material, def.stats.speed, def.senses.sight_range),
            species_name: def.name.clone(),
            home: pos,
            health: def.stats.max_health,
            needs: CreatureNeeds::default(),
            patrol_index: 0,
        };
        self.queue_creature_spawn(id, &creature, def);
        self.creatures.insert(id, creature);
        self.pending_packets
            .push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                pos,
                material,
            }));
    }

    fn creature_id_at(&self, pos: WorldPos) -> Option<ActorId> {
        self.creatures.iter().find_map(|(id, creature)| {
            if creature.actor.pose().position == pos {
                Some(*id)
            } else {
                None
            }
        })
    }

    fn remove_creature_at(&mut self, pos: WorldPos) -> Option<(ActorId, CreatureState)> {
        let id = self.creature_id_at(pos)?;
        let creature = self
            .remove_creature_by_id(id)
            .expect("creature id lookup must resolve to a stored creature");
        Some((id, creature))
    }

    fn clear_creature_target_references(&mut self, creature_id: ActorId) {
        for processor in self.processor_blocks.values_mut() {
            if processor.target_creature == Some(creature_id) {
                processor.target_creature = None;
            }
        }
    }

    fn remove_creature_by_id(&mut self, id: ActorId) -> Option<CreatureState> {
        let creature = self.creatures.remove(&id)?;
        let _ = self.world.set_voxel_lazy(
            creature.actor.pose().position,
            cosmos_core::voxel::Voxel::VACUUM,
        );
        self.clear_creature_target_references(id);
        self.pending_packets
            .push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                pos: creature.actor.pose().position,
                material: 0,
            }));
        Some(creature)
    }

    fn harvest_creature(&mut self, pos: WorldPos) -> bool {
        let Some((id, creature)) = self.remove_creature_at(pos) else {
            return false;
        };
        let def = self.find_creature_def(&creature.species_name);
        self.queue_creature_death(id, &creature, &def);
        for drop in &def.drops {
            let passes = drop.chance >= 0.5
                || ((self.world_tick + pos.x.unsigned_abs() + pos.z.unsigned_abs()) % 100)
                    < u64::from(trunc_clamped_u8(drop.chance * 100.0, 100));
            if !passes {
                continue;
            }
            if let Some(item) = self.items.item_for_material(drop.material) {
                for _ in 0..drop.count {
                    let _leftover = self.inventory.insert_stack(
                        &self.items,
                        ItemStack {
                            item,
                            count: 1,
                            durability: self.items[item].default_durability(),
                        },
                    );
                }
            }
            self.apply_material_event(drop.material, u64::from(drop.count));
        }
        true
    }

    fn nearest_material_voxel(
        &self,
        origin: WorldPos,
        radius: i64,
        material: MaterialId,
    ) -> Option<WorldPos> {
        // Visit Manhattan shells within the search cube without generating terrain.
        for distance in 0..=3 * radius {
            let z_limit = radius.min(distance);
            for dz in -z_limit..=z_limit {
                let remaining = distance - dz.abs();
                let y_limit = radius.min(remaining);
                for dy in -y_limit..=y_limit {
                    let x = remaining - dy.abs();
                    if x > radius {
                        continue;
                    }
                    for dx in [-x, x].into_iter().take(if x == 0 { 1 } else { 2 }) {
                        let pos = WorldPos {
                            x: origin.x + dx,
                            y: origin.y + dy,
                            z: origin.z + dz,
                        };
                        let voxel = self.world.voxels().get_voxel(pos);
                        if voxel.material == material
                            || (voxel.fluid_type == material && voxel.fluid_level > 0)
                        {
                            return Some(pos);
                        }
                    }
                }
            }
        }
        None
    }

    fn call_nearby_allies(&mut self, species_name: &str, origin: WorldPos, radius: f32) {
        let radius_sq = radius * radius;
        for ally in self.creatures.values_mut() {
            if ally.species_name != species_name {
                continue;
            }
            let dx = i64_to_f32(ally.actor.pose().position.x - origin.x);
            let dy = i64_to_f32(ally.actor.pose().position.y - origin.y);
            let dz = i64_to_f32(ally.actor.pose().position.z - origin.z);
            if dz.mul_add(dz, dy.mul_add(dy, dx * dx)) <= radius_sq {
                ally.needs.fear = (ally.needs.fear + 0.2).clamp(0.0, 1.0);
            }
        }
    }

    fn evaluate_behavior_condition(
        &mut self,
        creature: &CreatureState,
        def: &CreatureDef,
        node: &BehaviorNode,
    ) -> bool {
        match node {
            BehaviorNode::CanSeeTarget => {
                can_see_target(&creature.actor, &self.world, self.player_position()).visible
            }
            BehaviorNode::CanHearTarget => {
                let player = self.player_position();
                let pos = creature.actor.pose().position;
                let distance =
                    (player.x - pos.x).abs() + (player.y - pos.y).abs() + (player.z - pos.z).abs();
                i64_to_f32(distance) <= def.senses.hearing_range
            }
            BehaviorNode::CanSmellTrail => self.scent_trail.iter().any(|scent| {
                let pos = creature.actor.pose().position;
                let distance =
                    (scent.x - pos.x).abs() + (scent.y - pos.y).abs() + (scent.z - pos.z).abs();
                i64_to_f32(distance) <= def.senses.smell_range
            }),
            BehaviorNode::HealthBelow(threshold) => {
                creature.health / def.stats.max_health < *threshold
            }
            BehaviorNode::HungerAbove(threshold) => creature.needs.hunger > *threshold,
            BehaviorNode::IsNighttime => self.local_daylight(creature.actor.pose().position) <= 0.0,
            BehaviorNode::LightLevelBelow(threshold) => {
                self.estimate_light_level(creature.actor.pose().position) < *threshold
            }
            BehaviorNode::TemperatureInRange => {
                let temperature = self.approximate_temperature(creature.actor.pose().position);
                temperature >= def.senses.temperature_preference[0]
                    && temperature <= def.senses.temperature_preference[1]
            }
            BehaviorNode::NearNest => {
                let pos = creature.actor.pose().position;
                (pos.x - creature.home.x).abs()
                    + (pos.y - creature.home.y).abs()
                    + (pos.z - creature.home.z).abs()
                    <= 6
            }
            BehaviorNode::AlliesNearby(target) => {
                let count = self
                    .creatures
                    .values()
                    .filter(|ally| {
                        ally.species_name == creature.species_name
                            && ally.actor.pose().position != creature.actor.pose().position
                            && {
                                let pos = ally.actor.pose().position;
                                let here = creature.actor.pose().position;
                                (pos.x - here.x).abs()
                                    + (pos.y - here.y).abs()
                                    + (pos.z - here.z).abs()
                                    <= 8
                            }
                    })
                    .count();
                count >= usize::from(*target)
            }
            _ => panic!("non-condition node passed to condition evaluator: {node:?}"),
        }
    }

    fn evaluate_behavior_node(
        &mut self,
        creature: &CreatureState,
        def: &CreatureDef,
        node: &BehaviorNode,
    ) -> BehaviorEval {
        match node {
            BehaviorNode::CanSeeTarget
            | BehaviorNode::CanHearTarget
            | BehaviorNode::CanSmellTrail
            | BehaviorNode::HealthBelow(_)
            | BehaviorNode::HungerAbove(_)
            | BehaviorNode::IsNighttime
            | BehaviorNode::LightLevelBelow(_)
            | BehaviorNode::TemperatureInRange
            | BehaviorNode::NearNest
            | BehaviorNode::AlliesNearby(_) => {
                if self.evaluate_behavior_condition(creature, def, node) {
                    BehaviorEval::Success
                } else {
                    BehaviorEval::Failure
                }
            }
            BehaviorNode::Eat { target_material }
                if self
                    .nearest_material_voxel(creature.actor.pose().position, 8, *target_material)
                    .is_none() =>
            {
                BehaviorEval::Failure
            }
            BehaviorNode::CallAllies { radius } => {
                self.call_nearby_allies(
                    &creature.species_name,
                    creature.actor.pose().position,
                    *radius,
                );
                BehaviorEval::Success
            }
            BehaviorNode::Sequence(children) => {
                for child in children {
                    match self.evaluate_behavior_node(creature, def, child) {
                        BehaviorEval::Success => {}
                        BehaviorEval::Failure => return BehaviorEval::Failure,
                        BehaviorEval::Action(action) => return BehaviorEval::Action(action),
                    }
                }
                BehaviorEval::Success
            }
            BehaviorNode::Selector(children) => {
                for child in children {
                    match self.evaluate_behavior_node(creature, def, child) {
                        BehaviorEval::Failure => {}
                        other => return other,
                    }
                }
                BehaviorEval::Failure
            }
            BehaviorNode::Parallel(children) => {
                for child in children {
                    if let BehaviorEval::Action(action) =
                        self.evaluate_behavior_node(creature, def, child)
                    {
                        return BehaviorEval::Action(action);
                    }
                }
                BehaviorEval::Success
            }
            BehaviorNode::RepeatUntilFail(child) => {
                match self.evaluate_behavior_node(creature, def, child) {
                    BehaviorEval::Failure => BehaviorEval::Success,
                    other => other,
                }
            }
            BehaviorNode::Inverter(child) => {
                match self.evaluate_behavior_node(creature, def, child) {
                    BehaviorEval::Success => BehaviorEval::Failure,
                    BehaviorEval::Failure => BehaviorEval::Success,
                    BehaviorEval::Action(action) => BehaviorEval::Action(action),
                }
            }
            action => BehaviorEval::Action(action.clone()),
        }
    }

    fn select_creature_action(
        &mut self,
        creature: &CreatureState,
        def: &CreatureDef,
    ) -> Option<BehaviorNode> {
        let root = self
            .world
            .behaviors()
            .get(&def.behavior)
            .unwrap_or_else(|| panic!("missing behavior tree {}", def.behavior))
            .root
            .clone();
        match self.evaluate_behavior_node(creature, def, &root) {
            BehaviorEval::Action(action) => Some(action),
            BehaviorEval::Success | BehaviorEval::Failure => None,
        }
    }

    fn apply_player_damage(&mut self, damage: f32) {
        use cosmos_engine::player_sim::{BodyPart, armor_damage_reduction, armor_for_body_part};
        let raw = round_clamped_u16(damage, 1, 100);
        let selector = usize::from(self.stats.health.value().saturating_sub(raw) % 6);
        let armor = armor_for_body_part(&self.equipment, BodyPart::ALL[selector]);
        let damage_points =
            round_clamped_u16(damage * (1.0 - armor_damage_reduction(armor)), 1, 100);
        let next = self.stats.health.value().saturating_sub(damage_points);
        self.stats.health = SurvivalMeter::new(next);
        let target = damage_body_part(&mut self.player.body, selector);
        target.health = target.health.saturating_sub(damage_points);
    }

    fn execute_creature_forage_or_dig(
        &mut self,
        id: ActorId,
        creature: &CreatureState,
        def: &CreatureDef,
        action: &BehaviorNode,
    ) -> bool {
        let pos = creature.actor.pose().position;
        match *action {
            BehaviorNode::Eat { target_material } => {
                let Some(food_pos) = self.nearest_material_voxel(pos, 8, target_material) else {
                    return false;
                };
                if can_interact_with(&creature.actor, food_pos) {
                    let _ = remove_voxel_for_player(&mut self.world, food_pos);
                    if let Some(state) = self.creatures.get_mut(&id) {
                        state.needs.hunger = (state.needs.hunger - 0.45).max(0.0);
                    }
                    self.pending_packets
                        .push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                            pos: food_pos,
                            material: 0,
                        }));
                    true
                } else {
                    self.move_creature_actor(id, food_pos)
                }
            }
            BehaviorNode::Drink => {
                let Some(water_pos) =
                    self.nearest_material_voxel(pos, 6, self.active_planet.sea_material)
                else {
                    return false;
                };
                if can_interact_with(&creature.actor, water_pos) {
                    if let Some(state) = self.creatures.get_mut(&id) {
                        state.needs.thirst = (state.needs.thirst - 0.6).max(0.0);
                    }
                    true
                } else {
                    self.move_creature_actor(id, water_pos)
                }
            }
            BehaviorNode::Dig { direction } => {
                let (dx, dy, dz) = direction.offset();
                let target = self.active_planet.habitat_offset(
                    pos,
                    i64::from(dx),
                    i64::from(dy),
                    i64::from(dz),
                );
                let voxel = self.world.get_voxel_lazy(target);
                if voxel.material == 0 {
                    self.move_creature_actor(id, target)
                } else if let LocomotionType::Burrowing { max_hardness } = def.locomotion
                    && self.materials[voxel.material].hardness <= max_hardness
                {
                    let _ = self
                        .world
                        .set_voxel_lazy(target, cosmos_core::voxel::Voxel::VACUUM);
                    self.pending_packets
                        .push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                            pos: target,
                            material: 0,
                        }));
                    true
                } else {
                    false
                }
            }
            _ => unreachable!("non-forage/dig action routed to forage/dig handler"),
        }
    }

    fn execute_creature_action(
        &mut self,
        id: ActorId,
        creature: &CreatureState,
        def: &CreatureDef,
        action: BehaviorNode,
    ) -> bool {
        match action {
            BehaviorNode::Wander { radius } => {
                let target = cosmos_engine::fauna::wander_target(
                    &self.active_planet,
                    def,
                    id,
                    creature.home,
                    self.world_tick,
                    FAUNA_TICK_RATE,
                    radius,
                );
                self.move_creature_actor(id, target)
            }
            BehaviorNode::Patrol { waypoints } => {
                if waypoints.is_empty() {
                    return false;
                }
                let Some(state) = self.creatures.get_mut(&id) else {
                    return false;
                };
                let waypoint = waypoints[state.patrol_index % waypoints.len()];
                let target = WorldPos {
                    x: state.home.x + waypoint.x,
                    y: state.home.y + waypoint.y,
                    z: state.home.z + waypoint.z,
                };
                if state.actor.pose().position == target {
                    state.patrol_index = (state.patrol_index + 1) % waypoints.len();
                    return false;
                }
                self.move_creature_actor(id, target)
            }
            BehaviorNode::ChaseTarget => self.move_creature_actor(id, self.player_position()),
            BehaviorNode::FleeFromTarget => {
                let player = self.player_position();
                let pos = creature.actor.pose().position;
                let target = WorldPos {
                    x: pos.x + (pos.x - player.x).signum() * 4,
                    y: pos.y + (pos.y - player.y).signum() * 4,
                    z: pos.z + (pos.z - player.z).signum() * 4,
                };
                self.move_creature_actor(id, target)
            }
            BehaviorNode::AttackMelee { damage, range } => {
                if can_interact_with(&creature.actor, self.player_position()) || {
                    let pos = creature.actor.pose().position;
                    let player = self.player_position();
                    let distance = (player.x - pos.x).abs()
                        + (player.y - pos.y).abs()
                        + (player.z - pos.z).abs();
                    i64_to_f32(distance) <= range
                } {
                    self.apply_player_damage(damage);
                    true
                } else {
                    self.move_creature_actor(id, self.player_position())
                }
            }
            BehaviorNode::AttackRanged { range, .. } => {
                let pos = creature.actor.pose().position;
                let player = self.player_position();
                let distance =
                    (player.x - pos.x).abs() + (player.y - pos.y).abs() + (player.z - pos.z).abs();
                if i64_to_f32(distance) <= range {
                    self.apply_player_damage(def.stats.damage * 0.5);
                    true
                } else {
                    self.move_creature_actor(id, self.player_position())
                }
            }
            BehaviorNode::ReturnToNest { pos } => self.move_creature_actor(id, pos),
            BehaviorNode::Eat { .. } | BehaviorNode::Drink | BehaviorNode::Dig { .. } => {
                self.execute_creature_forage_or_dig(id, creature, def, &action)
            }
            BehaviorNode::Sleep => {
                if let Some(state) = self.creatures.get_mut(&id) {
                    state.needs.fatigue = (state.needs.fatigue - 0.35).max(0.0);
                }
                false
            }
            BehaviorNode::Hide => self.move_creature_actor(id, creature.home),
            other => panic!("unsupported direct creature action {other:?}"),
        }
    }

    fn occupies_player_body(&self, pos: WorldPos) -> bool {
        let player = self.player_position();
        pos == player || pos == self.active_planet.habitat_offset(player, 0, 1, 0)
    }

    fn is_creature_step_blocked_by_entity(&self, pos: WorldPos) -> bool {
        self.occupies_player_body(pos)
            || self.creature_id_at(pos).is_some()
            || self.robot_id_at(pos).is_some()
            || self.machine_blocks.contains_key(&pos)
            || self.processor_blocks.contains_key(&pos)
    }

    fn creature_step_allowed(&mut self, def: &CreatureDef, next: WorldPos) -> bool {
        if self.is_creature_step_blocked_by_entity(next) {
            return false;
        }
        let voxel = self.world.get_voxel_lazy(next);
        let support = self.active_planet.habitat_offset(next, 0, -1, 0);
        let below = self.world.get_voxel_lazy(support);
        match def.locomotion {
            LocomotionType::Walking { .. } | LocomotionType::Climbing { .. } => {
                voxel.material == 0
                    && below.material != 0
                    && self.creature_id_at(support).is_none()
                    && !self.occupies_player_body(support)
                    && (voxel.fluid_level == 0
                        || voxel.fluid_type != self.active_planet.sea_material)
            }
            LocomotionType::Flying { .. } => {
                let [low, high] = def.spawn_conditions.altitude_range;
                voxel.material == 0 && (low..=high).contains(&self.active_planet.altitude_m(next))
            }
            LocomotionType::Aquatic { .. } => {
                let sea = self.active_planet.sea_material;
                sea != 0
                    && (voxel.material == sea
                        || (voxel.material == 0
                            && voxel.fluid_type == sea
                            && voxel.fluid_level > 0))
            }
            LocomotionType::Burrowing { max_hardness } => {
                (voxel.material == 0 && below.material != 0)
                    || (voxel.material != 0
                        && self.materials[voxel.material].hardness <= max_hardness)
            }
        }
    }

    fn move_creature_actor(&mut self, id: ActorId, target: WorldPos) -> bool {
        let Some(mut creature) = self.creatures.remove(&id) else {
            return false;
        };
        let def = self.find_creature_def(&creature.species_name);
        let origin = creature.actor.pose().position;
        let material = creature.actor.material;
        let moved = if let Some(next) =
            cosmos_engine::fauna::step_candidates(&self.active_planet, &def, origin, target)
                .find(|&pos| self.creature_step_allowed(&def, pos))
        {
            let _ = self
                .world
                .set_voxel_lazy(origin, cosmos_core::voxel::Voxel::VACUUM);
            let _ = self
                .world
                .set_voxel_lazy(next, cosmos_core::voxel::Voxel::solid(material));
            self.pending_packets
                .push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                    pos: origin,
                    material: 0,
                }));
            self.pending_packets
                .push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                    pos: next,
                    material,
                }));
            let facing = cosmos_engine::fauna::step_facing(&self.active_planet, origin, next);
            creature.actor.set_pose(ActorPose {
                position: next,
                facing,
                ..creature.actor.pose()
            });
            creature.needs.fatigue = (creature.needs.fatigue + 0.04).clamp(0.0, 1.0);
            self.queue_creature_update(id, &creature);
            true
        } else {
            false
        };
        self.creatures.insert(id, creature);
        moved
    }

    fn queue_creature_spawn(&mut self, id: ActorId, creature: &CreatureState, def: &CreatureDef) {
        self.pending_packets
            .push(ServerPacket::CreatureSpawn(cosmos_net::CreatureSpawn {
                creature_id: id,
                species_name: creature.species_name.clone(),
                pose: creature.actor.pose(),
                material: creature.actor.material,
                variation: def.body_plan.variation,
                health: creature.health,
            }));
    }

    fn queue_creature_update(&mut self, id: ActorId, creature: &CreatureState) {
        self.pending_packets
            .push(ServerPacket::CreatureUpdate(cosmos_net::CreatureUpdate {
                creature_id: id,
                pose: creature.actor.pose(),
                health: creature.health,
                hunger: creature.needs.hunger,
                fear: creature.needs.fear,
                fatigue: creature.needs.fatigue,
            }));
    }

    fn queue_creature_death(&mut self, id: ActorId, creature: &CreatureState, def: &CreatureDef) {
        self.pending_packets
            .push(ServerPacket::CreatureDeath(cosmos_net::CreatureDeath {
                creature_id: id,
                pose: creature.actor.pose(),
                drops: def.drops.clone(),
            }));
    }

    fn move_robot_actor(&mut self, id: ActorId, target: WorldPos) -> bool {
        let Some(mut robot) = self.robots.remove(&id) else {
            return false;
        };
        let material = robot.material;
        let origin = robot.pose().position;
        let player_pos = self.player_position();
        let moved = if let Some(next) = move_materialized_actor(
            &mut robot,
            &mut self.world,
            &mut self.pending_packets,
            material,
            target,
            player_pos,
        ) {
            self.placed_voxels.remove(&origin);
            self.placed_voxels.insert(next);
            robot.traveled_voxels += 1;
            self.apply_event("robot_move_voxel", 1);
            true
        } else {
            false
        };
        self.robots.insert(id, robot);
        moved
    }

    fn tick_robots(&mut self) {
        let robot_ids = self.robots.keys().copied().collect::<Vec<_>>();
        for id in robot_ids {
            let Some(snapshot) = self.robots.get(&id).copied() else {
                continue;
            };
            if snapshot.mode != RobotMode::MineAndSmelt {
                continue;
            }
            let robot_pos = snapshot.pose().position;
            if snapshot.cargo_empty() {
                if let Some(ore_pos) = self.nearest_ore_voxel(robot_pos, 16) {
                    if can_interact_with(&snapshot, ore_pos) {
                        let material = remove_voxel_for_player(&mut self.world, ore_pos)
                            .expect("ore voxel should still exist while robot harvests");
                        let item = self
                            .items
                            .item_for_material(material)
                            .unwrap_or_else(|| panic!("missing item for material {material}"));
                        let robot = self
                            .robots
                            .get_mut(&id)
                            .expect("robot must exist after harvesting");
                        robot.carried = Some(ItemStack {
                            item,
                            count: 1,
                            durability: self.items[item].default_durability(),
                        });
                        self.pending_packets.push(ServerPacket::VoxelChange(
                            cosmos_net::VoxelChange {
                                pos: ore_pos,
                                material: 0,
                            },
                        ));
                    } else {
                        let _ = self.move_robot_actor(id, ore_pos);
                    }
                }
                continue;
            }
            if let Some(machine_pos) = self.nearest_machine_pos(robot_pos) {
                if can_interact_with(&snapshot, machine_pos) {
                    let Some(stack) = self
                        .robots
                        .get_mut(&id)
                        .expect("robot must exist while delivering")
                        .carried
                        .take()
                    else {
                        continue;
                    };
                    let Some(machine) = self.machine_blocks.get_mut(&machine_pos) else {
                        continue;
                    };
                    machine.state.input_buffer.push(stack);
                } else {
                    let _ = self.move_robot_actor(id, machine_pos);
                }
            }
        }
    }

    fn tick_creatures(&mut self) -> bool {
        let mut creature_ids = self.creatures.keys().copied().collect::<Vec<_>>();
        creature_ids.sort_unstable();
        let mut changed = false;
        for id in creature_ids {
            let Some(snapshot) = self.creatures.get(&id) else {
                continue;
            };
            let def = self
                .world
                .creatures()
                .get_by_name(&snapshot.species_name)
                .expect("registered creature");
            if !cosmos_engine::fauna::movement_due(def, id, self.world_tick, FAUNA_TICK_RATE) {
                continue;
            }
            let def = def.clone();
            let light = self.estimate_light_level(snapshot.actor.pose().position);
            if let Some(state) = self.creatures.get_mut(&id) {
                state.needs.hunger = (state.needs.hunger + 0.01).clamp(0.0, 1.0);
                state.needs.thirst = (state.needs.thirst + 0.008).clamp(0.0, 1.0);
                state.needs.fatigue = (state.needs.fatigue + 0.004).clamp(0.0, 1.0);
                if light > 1.0 - def.senses.light_sensitivity {
                    state.needs.fear = def
                        .senses
                        .light_sensitivity
                        .mul_add(0.05, state.needs.fear)
                        .clamp(0.0, 1.0);
                } else {
                    state.needs.fear = (state.needs.fear - 0.02).max(0.0);
                }
            }
            let refreshed = self
                .creatures
                .get(&id)
                .cloned()
                .expect("creature must still exist after need update");
            let action = self.select_creature_action(&refreshed, &def);
            let urgent = matches!(
                action,
                Some(
                    BehaviorNode::AttackMelee { .. }
                        | BehaviorNode::ChaseTarget
                        | BehaviorNode::FleeFromTarget
                )
            );
            if !urgent && refreshed.needs.fatigue > 0.85 {
                changed |= self.execute_creature_action(id, &refreshed, &def, BehaviorNode::Sleep);
            } else if !urgent
                && refreshed.needs.thirst > 0.7
                && self.active_planet.sea_material != 0
                && self.execute_creature_action(id, &refreshed, &def, BehaviorNode::Drink)
            {
                changed = true;
            } else if let Some(action) = action {
                changed |= self.execute_creature_action(id, &refreshed, &def, action);
            }
        }
        changed
    }

    fn apply_event(&mut self, event: &str, amount: u64) {
        let unlocked = self.progress.apply_event(event, amount, &self.achievements);
        for achievement in unlocked {
            self.push_achievement_feedback(&achievement, true);
        }
    }
}

fn spiral_ring(radius: i64) -> impl Iterator<Item = (i64, i64)> {
    let mut offsets = Vec::new();
    if radius == 0 {
        offsets.push((0, 0));
        return offsets.into_iter();
    }
    for dz in -radius..=radius {
        for dx in -radius..=radius {
            if dx.abs() != radius && dz.abs() != radius {
                continue;
            }
            offsets.push((dx, dz));
        }
    }
    offsets.into_iter()
}

const NEED_SCALE: f32 = 1000.0;

#[derive(Default)]
struct ScriptSensorSamples {
    sensed_voxels: FxHashMap<CellOffset, MaterialId>,
    signal_values: FxHashMap<SignalSampleKey, u8>,
    machine_statuses: FxHashMap<CellOffset, ScriptMachineStatus>,
    machine_progress: FxHashMap<CellOffset, f32>,
    power_supply_w: FxHashMap<CellOffset, f32>,
    power_demand_w: FxHashMap<CellOffset, f32>,
    power_satisfaction: FxHashMap<CellOffset, f32>,
    soil_moisture: FxHashMap<CellOffset, f32>,
    soil_nutrient: FxHashMap<CellOffset, f32>,
    crop_stage: FxHashMap<CellOffset, u8>,
    crop_harvestable: FxHashMap<CellOffset, bool>,
    container_items: FxHashMap<CellOffset, Vec<ContainerItemSample>>,
    container_capacities: FxHashMap<CellOffset, u16>,
    belt_speeds: FxHashMap<CellOffset, f32>,
    mechanical_samples: FxHashMap<CellOffset, MechanicalSample>,
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn round_clamped_u8(value: f32, max: u8) -> u8 {
    if !value.is_finite() {
        return 0;
    }
    value.round().clamp(0.0, f32::from(max)) as u8
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn trunc_clamped_u8(value: f32, max: u8) -> u8 {
    if !value.is_finite() {
        return 0;
    }
    value.clamp(0.0, f32::from(max)) as u8
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn round_clamped_u16(value: f32, min: u16, max: u16) -> u16 {
    if !value.is_finite() {
        return min;
    }
    value.round().clamp(f32::from(min), f32::from(max)) as u16
}

#[allow(clippy::cast_possible_truncation)]
const fn round_f32_to_i64(value: f32) -> i64 {
    value.round() as i64
}

#[allow(clippy::cast_precision_loss)]
const fn i32_to_f32(value: i32) -> f32 {
    value as f32
}

#[allow(clippy::cast_precision_loss)]
const fn i64_to_f32(value: i64) -> f32 {
    value as f32
}

fn quantize_need(value: f32) -> u16 {
    round_clamped_u16(value.clamp(0.0, 1.0) * NEED_SCALE, 0, 1000)
}

fn restore_need(value: u16) -> f32 {
    f32::from(value) / NEED_SCALE
}

fn player_body_record(body: PlayerBodyParts) -> PlayerBodyRecord {
    PlayerBodyRecord {
        head: player_body_part_record(body.head),
        torso: player_body_part_record(body.torso),
        left_arm: player_body_part_record(body.left_arm),
        right_arm: player_body_part_record(body.right_arm),
        left_leg: player_body_part_record(body.left_leg),
        right_leg: player_body_part_record(body.right_leg),
    }
}

fn player_body_part_record(part: BodyPartState) -> PlayerBodyPartRecord {
    PlayerBodyPartRecord {
        health: f32::from(part.health),
        material: part.material,
    }
}

fn restore_player_body(body: PlayerBodyRecord) -> PlayerBodyParts {
    PlayerBodyParts {
        head: restore_player_body_part(body.head),
        torso: restore_player_body_part(body.torso),
        left_arm: restore_player_body_part(body.left_arm),
        right_arm: restore_player_body_part(body.right_arm),
        left_leg: restore_player_body_part(body.left_leg),
        right_leg: restore_player_body_part(body.right_leg),
    }
}

fn restore_player_body_part(part: PlayerBodyPartRecord) -> BodyPartState {
    BodyPartState {
        health: round_clamped_u16(part.health, 0, u16::MAX),
        material: part.material,
    }
}

fn damage_body_part(body: &mut PlayerBodyParts, selector: usize) -> &mut BodyPartState {
    match selector {
        0 => &mut body.head,
        1 => &mut body.torso,
        2 => &mut body.left_arm,
        3 => &mut body.right_arm,
        4 => &mut body.left_leg,
        5 => &mut body.right_leg,
        unexpected => panic!("body part selector out of range: {unexpected}"),
    }
}

#[allow(clippy::cast_precision_loss)]
const fn world_pos_to_dvec3(pos: WorldPos) -> DVec3 {
    DVec3::new(pos.x as f64, pos.y as f64, pos.z as f64)
}

#[allow(clippy::cast_precision_loss)]
fn world_pos_center_dvec3(pos: WorldPos) -> DVec3 {
    DVec3::new(pos.x as f64 + 0.5, pos.y as f64 + 0.5, pos.z as f64 + 0.5)
}

#[allow(clippy::cast_possible_truncation)]
const fn dvec3_to_world_pos(pos: DVec3) -> WorldPos {
    WorldPos {
        x: pos.x.floor() as i64,
        y: pos.y.floor() as i64,
        z: pos.z.floor() as i64,
    }
}

#[cfg(test)]
mod tests {
    use crate::actors::ActorId;
    use crate::game_mode::GameMode;
    use cosmos_compiled_assets as compiled_assets;
    use cosmos_core::achievement::AchievementRegistry;
    use cosmos_core::biome::BiomeRegistry;
    use cosmos_core::coord::{LocalPos, WorldPos};
    use cosmos_core::direction::Direction;
    use cosmos_core::identity::IdentityCode;
    use cosmos_core::item::{ItemRegistry, ItemStack};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::poi::PoiRegistry;
    use cosmos_core::recipe::RecipeRegistry;
    use cosmos_core::script::{ComputeChip, ScriptLanguage};
    use cosmos_industry::{
        ChunkAgriData, CropState, LogisticsKind, LogisticsState, MachineRegistry, MachineStatus,
        MechanicalKind, MechanicalState, SignalVoxelState, SoilState,
    };
    use cosmos_net::{ClientPacket, PlayerId, PlayerPresence, ServerPacket, Tick};
    use cosmos_physics::KeplerOrbit;
    use cosmos_planet::{GameWorld, PlanetRegistry, SpawnArea, VegetationRegistry};
    use cosmos_script::{OrbitContextSample, SCRIPT_ACTION_RANGE, ThrusterSample};
    use rustc_hash::FxHashMap;
    use smallvec::smallvec;

    use super::{
        Blueprint, BlueprintVoxel, BuildBrush, ChatMessageKind, DEFAULT_SURVIVAL_VALUE,
        InGameSession, InteractionProbeResult, InteractionTarget, MachinePanelState, MirrorPlane,
        QUICKBAR_SIZE,
    };

    fn registry() -> PlanetRegistry {
        compiled_assets::planets()
    }

    fn materials() -> MaterialRegistry {
        compiled_assets::materials()
    }

    fn items() -> ItemRegistry {
        compiled_assets::items()
    }

    fn biomes() -> BiomeRegistry {
        compiled_assets::biomes()
    }

    fn vegetation() -> VegetationRegistry {
        compiled_assets::vegetation()
    }

    fn pois() -> PoiRegistry {
        compiled_assets::pois()
    }

    fn creatures() -> cosmos_core::creature::CreatureRegistry {
        compiled_assets::creatures()
    }

    fn behaviors() -> cosmos_core::behavior::BehaviorTreeRegistry {
        compiled_assets::behaviors()
    }

    fn achievements() -> AchievementRegistry {
        compiled_assets::achievements()
    }

    fn machines() -> MachineRegistry {
        compiled_assets::machines()
    }

    fn recipes() -> RecipeRegistry {
        compiled_assets::recipes()
    }

    fn item_id(items: &ItemRegistry, name: &str) -> u16 {
        items.get_by_name(name).expect("named item").0
    }

    fn offset(origin: WorldPos, dx: i64, dy: i64, dz: i64) -> WorldPos {
        WorldPos {
            x: origin.x + dx,
            y: origin.y + dy,
            z: origin.z + dz,
        }
    }

    fn wasm_terminal_script() -> &'static str {
        concat!(
            "(module\n",
            "  (import \"cosmos:processor/display@0.1.0\" \"print\" (func $display_print (param i32 i32)))\n",
            "  (memory (export \"memory\") 1)\n",
            "  (data (i32.const 0) \"wasm ok\")\n",
            "  (func (export \"tick\")\n",
            "    i32.const 0\n",
            "    i32.const 7\n",
            "    call $display_print)\n",
            ")\n",
        )
    }

    fn spawn_test_creature(session: &mut InGameSession) -> (ActorId, WorldPos) {
        let species_name = session
            .active_planet
            .biome_table
            .iter()
            .find_map(|biome_name| {
                session
                    .world
                    .biomes()
                    .get_by_name(biome_name)
                    .and_then(|biome| biome.creature_species.first())
                    .cloned()
            })
            .expect("starter planet biome creature species");
        let def = session.find_creature_def(&species_name);
        let pos = offset(session.player_position(), 2, 0, 0);
        let ground = offset(pos, 0, -1, 0);
        let surface_material = session.active_planet.surface_material;
        let _ = session
            .world_mut()
            .set_voxel_lazy(pos, cosmos_core::voxel::Voxel::VACUUM);
        let _ = session
            .world_mut()
            .set_voxel_lazy(ground, cosmos_core::voxel::Voxel::solid(surface_material));
        let before = session.creatures.keys().copied().collect::<Vec<_>>();
        session.spawn_creature(&def, pos);
        let id = *session
            .creatures
            .keys()
            .find(|id| !before.contains(id))
            .expect("spawned creature id");
        (id, pos)
    }

    fn world(registry: &PlanetRegistry) -> GameWorld {
        GameWorld::new(
            registry.clone(),
            biomes(),
            vegetation(),
            pois(),
            creatures(),
            behaviors(),
        )
    }

    fn python_script_record(id: u64, pos: WorldPos, source: &str) -> cosmos_storage::ScriptRecord {
        cosmos_storage::ScriptRecord {
            id,
            pos,
            chip: ComputeChip::SiliconControl,
            editor_buffer: source.as_bytes().to_vec(),
            program: cosmos_core::script::ScriptProgram::Python(
                cosmos_core::script::PythonSource {
                    source_text: source.to_owned(),
                },
            ),
            disk_pages: Vec::new(),
            running: true,
        }
    }

    fn survival_session() -> (cosmos_planet::PlanetDef, InGameSession) {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        (active_planet, session)
    }

    fn survival_session_with_processor() -> (InGameSession, WorldPos) {
        let (_, mut session) = survival_session();
        let processor_pos = offset(session.player_position(), 0, 2, 0);
        let processor_material = session.processor_material();
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        (session, processor_pos)
    }

    fn seed_agriculture_fixture(
        session: &mut InGameSession,
        crop_pos: WorldPos,
        plant_pos: Option<WorldPos>,
    ) -> (cosmos_core::coord::ChunkCoord, LocalPos, Option<LocalPos>) {
        let (coord, crop_local) = crop_pos.to_chunk_and_local();
        let mut soils = FxHashMap::from_iter([(
            crop_local,
            SoilState {
                moisture: 0.4,
                nutrient: 0.7,
            },
        )]);
        let plant_local = plant_pos.map(|pos| {
            // Give the wheat a clear sky even under a generated tree canopy.
            for step in 1..=cosmos_industry::AgricultureConfig::default().max_light_checks {
                let above = session
                    .active_planet
                    .habitat_offset(pos, 0, i64::from(step), 0);
                session
                    .world_mut()
                    .set_voxel_lazy(above, cosmos_core::voxel::Voxel::VACUUM);
            }
            let (_, local) = pos.to_chunk_and_local();
            soils.insert(
                local,
                SoilState {
                    moisture: 0.5,
                    nutrient: 0.2,
                },
            );
            local
        });
        session.agriculture.insert(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    crop_local,
                    CropState {
                        crop_id: 0,
                        resting_material: 3,
                        stage: 1,
                        progress: 0,
                        water_deficit: 0.0,
                        nutrient_deficit: 0.0,
                        harvestable: true,
                    },
                )]),
                soils,
            },
        );
        (coord, crop_local, plant_local)
    }

    fn seed_logistics_fixture(
        session: &mut InGameSession,
        processor_pos: WorldPos,
    ) -> (cosmos_core::voxel::MaterialId, WorldPos, WorldPos) {
        let ore_material = session.iron_ore_material();
        let ore_item = session
            .items
            .item_for_material(ore_material)
            .expect("ore material item");
        let container_pos = offset(processor_pos, 1, 0, 0);
        let belt_pos = offset(processor_pos, 2, 0, 0);
        let sorter_pos = offset(processor_pos, 3, 0, 0);
        session.logistics_blocks.insert(
            container_pos,
            LogisticsState {
                kind: LogisticsKind::Container { capacity: 10 },
                items: smallvec![ItemStack {
                    item: ore_item,
                    count: 5,
                    durability: None,
                }],
                powered: true,
            },
        );
        session.logistics_blocks.insert(
            belt_pos,
            LogisticsState {
                kind: LogisticsKind::Belt {
                    direction: Direction::PosX,
                    speed: 1.5,
                },
                items: smallvec![],
                powered: true,
            },
        );
        session.logistics_blocks.insert(
            sorter_pos,
            LogisticsState {
                kind: LogisticsKind::Sorter { filter: None },
                items: smallvec![],
                powered: true,
            },
        );
        (ore_material, container_pos, sorter_pos)
    }

    const fn vec3_from_xyz(x: i64, y: i64, z: i64) -> cosmos_net::Vec3Wire {
        cosmos_net::Vec3Wire::new(
            super::i64_to_f32(x),
            super::i64_to_f32(y),
            super::i64_to_f32(z),
        )
    }

    const fn vec3_from_pos(pos: WorldPos) -> cosmos_net::Vec3Wire {
        vec3_from_xyz(pos.x, pos.y, pos.z)
    }

    #[test]
    fn session_bootstraps_quickbar_and_inventory() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        assert_eq!(session.quickbar().len(), QUICKBAR_SIZE);
        assert_eq!(session.selected_material(), active_planet.surface_material);
        assert!(session.available_count(active_planet.surface_material) > 0);
    }

    #[test]
    fn fauna_steps_follow_gravity_and_fractional_speed() {
        use cosmos_engine::fauna::{movement_due, step_candidates, step_facing};
        let planets = registry();
        let planet = planets.get_by_name("start").expect("starter");
        let animals = creatures();
        let wolf = animals.get_by_name("wolf").expect("wolf");
        // 6.5 m/s over two seconds, independent of actor phase or tick rate.
        for hz in [20, 40] {
            let rate = std::num::NonZeroU32::new(hz).unwrap();
            for id in 1..=8 {
                assert_eq!(
                    (1..=2 * u64::from(hz))
                        .filter(|&tick| movement_due(wolf, id, tick, rate))
                        .count(),
                    13
                );
            }
        }
        for axis in 0..3 {
            for sign in [-1, 1] {
                let mut coords = [0; 3];
                coords[axis] = sign * planet.radius;
                let pos = WorldPos {
                    x: coords[0],
                    y: coords[1],
                    z: coords[2],
                };
                let target = planet.habitat_offset(pos, 1, 1, 0);
                assert_eq!(
                    step_candidates(planet, wolf, pos, target).next(),
                    Some(target)
                );
                let facing: [i32; 3] = step_facing(planet, pos, target).offset().into();
                assert_eq!(facing[axis], 0);
                assert_eq!(planet.altitude_m(target), planet.altitude_m(pos) + 1);
            }
        }
    }

    #[test]
    fn session_bootstraps_surface_fauna_for_new_worlds() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        assert!(
            session.creature_count() > 0,
            "new sessions must bootstrap at least one creature near the playable surface"
        );
        for creature in session.creatures.values() {
            let pos = creature.actor.pose.position;
            let site = cosmos_planet::generator::surface_habitat(
                session.active_planet(),
                session.world().biomes(),
                pos,
            );
            assert!(site.biome.creature_species.contains(&creature.species_name));
            let def = session.find_creature_def(&creature.species_name);
            let [min, max] = def.spawn_conditions.temperature_range;
            assert!((min..=max).contains(&site.temperature_k));
            let support = session.active_planet.habitat_offset(pos, 0, -1, 0);
            assert_ne!(session.world().voxels().get_voxel(support).material, 0);
            assert!(session.creature_id_at(support).is_none());
            let in_chunk = session
                .creatures
                .values()
                .filter(|other| {
                    other.species_name == creature.species_name
                        && other.actor.pose.position.to_chunk_and_local().0
                            == pos.to_chunk_and_local().0
                })
                .count();
            assert!(in_chunk <= usize::from(def.spawn_conditions.max_per_chunk));
        }
    }

    #[test]
    fn apply_probe_sets_target_from_gpu_result() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let origin = session.player_position();
        let hit = offset(origin, 0, 1, 0);
        let _ = session
            .world_mut()
            .set_voxel_lazy(hit, cosmos_core::voxel::Voxel::solid(5));
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit,
                place: offset(origin, 0, 2, 0),
                face: Direction::PosY,
                material: 1,
            }),
        });
        let target = session.target().expect("target from probe");
        assert_eq!(target.place.y, origin.y + 2);
        assert_eq!(target.material, 5);
    }

    #[test]
    fn breaking_surface_material_unlocks_lumberjack_event_pipeline() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let origin = session.player_position();
        let wood_hit = offset(origin, 0, 1, 0);
        let wood_place = offset(origin, 0, 2, 0);
        let _ = session.world_mut().set_voxel_lazy(
            wood_hit,
            cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
        );
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: wood_hit,
                place: wood_place,
                face: Direction::PosY,
                material: active_planet.surface_material,
            }),
        });
        let target = session.target().expect("initial target");
        let before = session.available_count(active_planet.surface_material);
        assert!(session.break_target());
        let bursts = session.take_break_effects();
        assert_eq!(bursts.len(), 1);
        assert_eq!(
            bursts[0].color[..3],
            session.materials()[target.material].optical.albedo
        );
        assert!(bursts[0].velocity_m_s[1] > 0.0);
        assert_eq!(
            session.take_break_effects(),
            [] as [cosmos_render::ParticleEmitterRequest; 0]
        );
        assert_eq!(
            session.world().voxels().get_voxel(target.hit).material,
            0,
            "broken voxel should become vacuum"
        );
        assert_eq!(
            session.available_count(active_planet.surface_material),
            before + 1
        );
        let toasts = session.drain_toasts();
        assert_eq!(toasts.len(), 1);
        assert_eq!(toasts[0].title, "Lumberjack");
        assert!(
            session
                .progress()
                .is_unlocked(&cosmos_core::achievement::AchievementId::new("lumberjack"))
        );
    }

    #[test]
    fn adventure_mode_cannot_break_natural_voxels() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Adventure,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let target_pos = offset(session.player_position(), 0, 1, 0);
        let _ = session.world_mut().set_voxel_lazy(
            target_pos,
            cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
        );
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: target_pos,
                place: offset(target_pos, 0, 1, 0),
                face: Direction::PosY,
                material: active_planet.surface_material,
            }),
        });

        assert!(!session.break_target());
        assert_eq!(
            session.take_break_effects(),
            [] as [cosmos_render::ParticleEmitterRequest; 0]
        );
        assert_eq!(
            session.world().voxels().get_voxel(target_pos).material,
            active_planet.surface_material
        );
    }

    #[test]
    fn adventure_mode_can_break_player_placed_voxels() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Adventure,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let support_pos = offset(session.player_position(), 0, 1, 0);
        let placed_pos = offset(session.player_position(), 1, 1, 0);
        let _ = session.world_mut().set_voxel_lazy(
            support_pos,
            cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
        );
        let _ = session
            .world_mut()
            .set_voxel_lazy(placed_pos, cosmos_core::voxel::Voxel::VACUUM);
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: support_pos,
                place: placed_pos,
                face: Direction::PosX,
                material: active_planet.surface_material,
            }),
        });
        assert!(session.place_selected());
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: placed_pos,
                place: offset(placed_pos, 1, 0, 0),
                face: Direction::PosX,
                material: session.selected_material(),
            }),
        });

        assert!(session.break_target());
        assert_eq!(session.world().voxels().get_voxel(placed_pos).material, 0);
    }

    #[test]
    fn placing_selected_material_consumes_inventory() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let origin = session.player_position();
        let _ = session.world_mut().set_voxel_lazy(
            offset(origin, 0, 1, 0),
            cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
        );
        let _ = session
            .world_mut()
            .set_voxel_lazy(offset(origin, 0, 2, 0), cosmos_core::voxel::Voxel::VACUUM);
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: offset(origin, 0, 1, 0),
                place: offset(origin, 0, 2, 0),
                face: Direction::PosY,
                material: active_planet.surface_material,
            }),
        });
        let target = session.target().expect("initial target");
        let before = session.available_count(session.selected_material());
        assert!(session.place_selected());
        assert_eq!(
            session.world().voxels().get_voxel(target.place).material,
            session.selected_material()
        );
        assert_eq!(
            session.available_count(session.selected_material()),
            before - 1
        );
    }

    #[test]
    fn line_brush_places_multiple_voxels_and_consumes_matching_inventory() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        session.set_build_brush(BuildBrush::line(3));
        let origin = session.player_position();
        let _ = session.world_mut().set_voxel_lazy(
            offset(origin, 0, 1, 0),
            cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
        );
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: offset(origin, 0, 1, 0),
                place: offset(origin, 1, 1, 0),
                face: Direction::PosX,
                material: active_planet.surface_material,
            }),
        });
        let before = session.available_count(session.selected_material());
        assert!(session.place_selected());
        assert_eq!(
            session
                .world()
                .voxels()
                .get_voxel(offset(origin, 1, 1, 0))
                .material,
            session.selected_material()
        );
        assert_eq!(
            session
                .world()
                .voxels()
                .get_voxel(offset(origin, 2, 1, 0))
                .material,
            session.selected_material()
        );
        assert_eq!(
            session
                .world()
                .voxels()
                .get_voxel(offset(origin, 3, 1, 0))
                .material,
            session.selected_material()
        );
        assert_eq!(
            session.available_count(session.selected_material()),
            before - 3
        );
    }

    #[test]
    fn symmetry_break_removes_mirrored_voxels() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let origin = session.player_position();
        let left = offset(origin, -1, 1, 0);
        let right = offset(origin, 1, 1, 0);
        for pos in [left, right] {
            let _ = session.world_mut().set_voxel_lazy(
                pos,
                cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
            );
        }
        session.set_build_symmetry(Some(MirrorPlane::X(origin.x)));
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: right,
                place: offset(right, 1, 0, 0),
                face: Direction::PosX,
                material: active_planet.surface_material,
            }),
        });
        let before = session.available_count(active_planet.surface_material);
        assert!(session.break_target());
        assert_eq!(session.world().voxels().get_voxel(left).material, 0);
        assert_eq!(session.world().voxels().get_voxel(right).material, 0);
        assert_eq!(
            session.available_count(active_planet.surface_material),
            before + 2
        );
    }

    #[test]
    fn blueprint_capture_records_non_air_voxels_with_local_offsets() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let origin = session.player_position();
        let first = offset(origin, 1, 1, 0);
        let second = offset(origin, 2, 1, 0);
        for pos in [first, second] {
            let _ = session.world_mut().set_voxel_lazy(
                pos,
                cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
            );
        }

        session.start_blueprint_selection(first);
        session.finish_blueprint_selection(second);
        assert!(session.capture_blueprint_selection());

        let blueprint = session.active_blueprint().expect("captured blueprint");
        assert_eq!(blueprint.size, [2, 1, 1]);
        assert_eq!(blueprint.voxels.len(), 2);
        assert_eq!(blueprint.voxels[0].local, LocalPos::new(0, 0, 0));
        assert_eq!(blueprint.voxels[1].local, LocalPos::new(1, 0, 0));
    }

    #[test]
    fn active_blueprint_stamp_places_multiple_voxels() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let origin = session.player_position();
        let _ = session.world_mut().set_voxel_lazy(
            offset(origin, 0, 1, 0),
            cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
        );
        session.set_active_blueprint(Blueprint::new(
            [2, 1, 1],
            vec![
                BlueprintVoxel {
                    local: LocalPos::new(0, 0, 0),
                    material: active_planet.surface_material,
                },
                BlueprintVoxel {
                    local: LocalPos::new(1, 0, 0),
                    material: active_planet.surface_material,
                },
            ],
        ));
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: offset(origin, 0, 1, 0),
                place: offset(origin, 1, 1, 0),
                face: Direction::PosX,
                material: active_planet.surface_material,
            }),
        });
        let before = session.available_count(active_planet.surface_material);

        assert!(session.stamp_active_blueprint());
        assert_eq!(
            session
                .world()
                .voxels()
                .get_voxel(offset(origin, 1, 1, 0))
                .material,
            active_planet.surface_material
        );
        assert_eq!(
            session
                .world()
                .voxels()
                .get_voxel(offset(origin, 2, 1, 0))
                .material,
            active_planet.surface_material
        );
        assert_eq!(
            session.available_count(active_planet.surface_material),
            before - 2
        );
    }

    #[test]
    fn breaking_voxels_spends_selected_tool_durability() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let item_registry = items();
        let pickaxe_item = item_id(&item_registry, "stone_pickaxe");
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            item_registry,
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let pickaxe_slot = session
            .inventory
            .slots()
            .iter()
            .position(|slot| slot.stack.map(|stack| stack.item) == Some(pickaxe_item))
            .expect("starter pickaxe slot");
        session.quickbar[pickaxe_slot] = pickaxe_slot;
        session.select_slot(pickaxe_slot);

        assert_eq!(
            session
                .selected_item()
                .expect("selected pickaxe")
                .durability,
            Some(96)
        );
        let target_pos = offset(session.player_position(), 0, 1, 0);
        let _ = session.world_mut().set_voxel_lazy(
            target_pos,
            cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
        );
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: target_pos,
                place: offset(session.player_position(), 0, 2, 0),
                face: Direction::PosY,
                material: active_planet.surface_material,
            }),
        });

        assert!(session.break_target());
        assert_eq!(
            session
                .selected_item()
                .expect("pickaxe after break")
                .durability,
            Some(95)
        );
    }

    #[test]
    fn selecting_slot_changes_material() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        session.select_slot(2);
        assert_eq!(session.selected_material(), active_planet.core_material);
    }

    #[test]
    fn probe_result_can_clear_target() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        session.apply_probe(InteractionProbeResult { hit: None });
        assert!(session.target().is_none());
    }

    #[test]
    fn signal_probe_reports_signal_snapshot_for_target() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let item_registry = items();
        let probe_item = item_id(&item_registry, "signal_probe");
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            item_registry,
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let probe_slot = session
            .inventory
            .slots()
            .iter()
            .position(|slot| slot.stack.map(|stack| stack.item) == Some(probe_item))
            .expect("signal probe slot");
        session.quickbar[8] = probe_slot;
        session.select_slot(8);
        let target_pos = offset(session.player_position(), 0, 2, 0);
        let _ = session.world_mut().set_voxel_lazy(
            target_pos,
            cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
        );
        session.signal_state.voxels.insert(
            target_pos,
            SignalVoxelState {
                channel: 3,
                strength: 12,
            },
        );
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: target_pos,
                place: offset(target_pos, 0, 1, 0),
                face: Direction::PosY,
                material: active_planet.surface_material,
            }),
        });

        let diagnostics = session
            .target_diagnostics_snapshot()
            .expect("signal probe diagnostics");
        let signal = diagnostics.signal.expect("signal snapshot");
        assert_eq!(signal.channel, 3);
        assert_eq!(signal.strength, 12);
    }

    #[test]
    fn signal_probe_reports_machine_snapshot_for_target() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let item_registry = items();
        let probe_item = item_id(&item_registry, "signal_probe");
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            item_registry,
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let probe_slot = session
            .inventory
            .slots()
            .iter()
            .position(|slot| slot.stack.map(|stack| stack.item) == Some(probe_item))
            .expect("signal probe slot");
        session.quickbar[8] = probe_slot;
        session.select_slot(8);
        let pump_material = session.materials.id_of("pump").expect("pump material");
        let machine_pos = offset(session.player_position(), 0, 2, 0);
        let _ = session
            .world_mut()
            .set_voxel_lazy(machine_pos, cosmos_core::voxel::Voxel::solid(pump_material));
        let mut machine = session.default_machine_state(machine_pos, pump_material);
        machine.state.powered = true;
        session.machine_blocks.insert(machine_pos, machine);
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: machine_pos,
                place: offset(machine_pos, 0, 1, 0),
                face: Direction::PosY,
                material: pump_material,
            }),
        });

        let diagnostics = session
            .target_diagnostics_snapshot()
            .expect("machine diagnostics");
        let machine = diagnostics.machine.expect("machine snapshot");
        assert_eq!(machine.status, MachineStatus::Idle);
        assert_eq!(machine.progress_percent, 0);
        assert_eq!(machine.power_percent, 100);
        assert_eq!(machine.power_supply_milliwatts, 12_000);
        assert_eq!(machine.power_demand_milliwatts, 12_000);
    }

    #[test]
    fn signal_probe_reports_logistics_snapshot_for_target() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let item_registry = items();
        let probe_item = item_id(&item_registry, "signal_probe");
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            item_registry,
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let probe_slot = session
            .inventory
            .slots()
            .iter()
            .position(|slot| slot.stack.map(|stack| stack.item) == Some(probe_item))
            .expect("signal probe slot");
        session.quickbar[8] = probe_slot;
        session.select_slot(8);
        let target_pos = offset(session.player_position(), 0, 2, 0);
        let ore_item = item_id(&session.items, "iron_ore_block");
        let _ = session.world_mut().set_voxel_lazy(
            target_pos,
            cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
        );
        session.logistics_blocks.insert(
            target_pos,
            LogisticsState {
                kind: LogisticsKind::Container { capacity: 12 },
                items: smallvec![ItemStack {
                    item: ore_item,
                    count: 4,
                    durability: None,
                }],
                powered: true,
            },
        );
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: target_pos,
                place: offset(target_pos, 0, 1, 0),
                face: Direction::PosY,
                material: active_planet.surface_material,
            }),
        });

        let diagnostics = session
            .target_diagnostics_snapshot()
            .expect("logistics diagnostics");
        let logistics = diagnostics.logistics.expect("logistics snapshot");
        assert_eq!(logistics.kind_name, "container");
        assert_eq!(logistics.capacity, Some(12));
        assert_eq!(logistics.stored_items, Some(4));
        assert!(logistics.powered);
    }

    #[test]
    fn mining_uses_the_visible_part_of_the_next_face_after_the_top_block_breaks() {
        use cosmos_core::voxel::Voxel;
        let (_, mut session) = survival_session();
        let feet = WorldPos {
            x: 0,
            y: 5006,
            z: 0,
        };
        let hit = offset(feet, 0, -2, -1);
        let place = offset(hit, 0, 1, 0);
        let material = session.materials.id_of("stone").unwrap();
        for y in 0..=1 {
            for z in -1..=0 {
                session
                    .world
                    .set_voxel_lazy(offset(feet, 0, y, z), Voxel::VACUUM);
            }
        }
        for cell in [hit, place, offset(feet, 0, -1, 0)] {
            session.world.set_voxel_lazy(cell, Voxel::solid(material));
        }
        session.sync_player_body(&crate::player::PlayerBody::spawn_at(feet));
        let target = InteractionTarget {
            hit,
            place,
            face: Direction::PosY,
            material,
        };
        let probe = || InteractionProbeResult { hit: Some(target) };
        let visible = [0.5, 1.0, 0.42];
        session.apply_probe_at(probe(), visible);
        assert!(
            session.target().is_none(),
            "top block still occludes the face"
        );
        session.world.set_voxel_lazy(place, Voxel::VACUUM);
        session.apply_probe_at(probe(), visible);
        assert_eq!(session.target(), Some(target));
        session.apply_probe_at(probe(), [0.5, 1.0, 0.95]);
        assert!(session.target().is_none(), "floor hides the near edge");
        session.world.set_voxel_lazy(hit, Voxel::VACUUM);
        session.apply_probe_at(probe(), visible);
        assert!(session.target().is_none(), "stale GPU hit after removal");
    }

    #[test]
    fn mining_prompt_and_required_tool_tier_agree() {
        use super::{MineOutcome, TargetActionPromptKind};
        use cosmos_core::voxel::Voxel;
        let (_, mut session) = survival_session();
        let feet = session.player_position();
        let hit = offset(feet, 0, 1, -1);
        for (name, prompt) in [
            ("steel", TargetActionPromptKind::StrongerTool),
            ("stone", TargetActionPromptKind::HoldToMine),
        ] {
            let material = session.materials.id_of(name).unwrap();
            session.world.set_voxel_lazy(hit, Voxel::solid(material));
            let target = InteractionTarget {
                hit,
                place: offset(hit, 0, 0, 1),
                face: Direction::PosZ,
                material,
            };
            session.apply_probe(InteractionProbeResult { hit: Some(target) });
            assert_eq!(session.target_break_action_kind(target), Some(prompt));
            let outcome = session.step_mining_target(0.01);
            if name == "steel" {
                assert!(matches!(
                    outcome,
                    MineOutcome::InsufficientTier {
                        required_tier: 1,
                        tool_tier: 0,
                        ..
                    }
                ));
                assert!(session.mining_session().target.is_none());
            } else {
                assert!(session.mining_session().progress_fraction() > 0.0);
            }
        }
    }

    #[test]
    fn survival_breathes_above_a_partly_filled_head_cell() {
        use cosmos_core::voxel::Voxel;
        let (_, mut session) = survival_session();
        let feet = session.player_position();
        let head = offset(feet, 0, 1, 0);
        let water = session.materials.id_of("water").unwrap();
        let air = session.materials.id_of("air").unwrap();
        let atmosphere = Voxel::new(0, air, 255, 293.0, 101_325.0);
        session
            .world
            .set_voxel_lazy(offset(head, 0, 1, 0), atmosphere);
        session.sync_player_body(&crate::player::PlayerBody::spawn_at(feet));
        let ice = session.materials.id_of("ice").unwrap();
        for (species, level, submerged) in [
            (water, 159, true),
            (water, 157, false),
            (ice, 159, true),
            (ice, 157, false),
        ] {
            session
                .world
                .set_voxel_lazy(head, Voxel::new(0, species, level, 293.0, 110_000.0));
            let env = session.survival_environment();
            assert_eq!(env.head_submerged, submerged);
            assert_eq!(env.breathable_gas, !submerged);
            if !submerged {
                assert!((env.ambient_pressure_pa - atmosphere.pressure_pascal()).abs() < 1.0);
            }
        }
    }

    #[test]
    fn survival_session_tracks_all_five_survival_axes() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let stats = session.stats();
        assert_eq!(stats.health.value(), DEFAULT_SURVIVAL_VALUE);
        assert_eq!(stats.hunger.value(), DEFAULT_SURVIVAL_VALUE);
        assert_eq!(stats.oxygen.value(), DEFAULT_SURVIVAL_VALUE);
        assert_eq!(stats.body_temperature.value(), DEFAULT_SURVIVAL_VALUE);
        assert_eq!(stats.radiation.value(), 0);
        let body = session.player_body_parts();
        assert_eq!(body.head.health, DEFAULT_SURVIVAL_VALUE);
        assert_eq!(body.torso.health, DEFAULT_SURVIVAL_VALUE);
    }

    #[test]
    fn applying_player_damage_marks_a_body_part() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );

        session.apply_player_damage(7.0);

        assert_eq!(session.stats().health.value(), 93);
        let body = session.player_body_parts();
        assert!(body.right_arm.health < DEFAULT_SURVIVAL_VALUE);
    }

    #[test]
    fn moving_player_updates_actor_position() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let before = session.player_position();
        assert!(session.move_player(Direction::PosX));
        assert_eq!(session.player_position().x, before.x + 1);
    }

    #[test]
    fn deployed_robot_moves_ore_into_machine_buffers() {
        let (active_planet, mut session) = survival_session();
        let item_registry = items();
        let robot_item = item_id(&item_registry, "service_robot_unit");
        let furnace_item = item_id(&item_registry, "furnace_block");
        let ore_material = session.iron_ore_material();
        assert!(
            session
                .inventory
                .insert_stack(
                    &item_registry,
                    ItemStack {
                        item: furnace_item,
                        count: 1,
                        durability: None,
                    },
                )
                .is_none()
        );
        let robot_slot = session
            .inventory
            .slots()
            .iter()
            .position(|slot| slot.stack.map(|stack| stack.item) == Some(robot_item))
            .expect("robot slot");
        let furnace_slot = session
            .inventory
            .slots()
            .iter()
            .position(|slot| slot.stack.map(|stack| stack.item) == Some(furnace_item))
            .expect("furnace slot");
        session.quickbar[5] = robot_slot;
        session.quickbar[6] = furnace_slot;
        let origin = session.player_position();
        let machine_pos = offset(origin, 0, 2, 0);
        let robot_pos = offset(origin, 1, 2, 0);
        let ore_pos = offset(origin, 4, 2, 0);
        for pos in [offset(origin, 0, 1, 0), offset(origin, 1, 1, 0)] {
            let _ = session.world_mut().set_voxel_lazy(
                pos,
                cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
            );
        }
        for pos in [
            machine_pos,
            robot_pos,
            offset(origin, 2, 2, 0),
            offset(origin, 3, 2, 0),
            ore_pos,
        ] {
            let _ = session
                .world_mut()
                .set_voxel_lazy(pos, cosmos_core::voxel::Voxel::VACUUM);
        }

        session.select_slot(6);
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: offset(origin, 0, 1, 0),
                place: machine_pos,
                face: Direction::PosY,
                material: active_planet.surface_material,
            }),
        });
        assert!(session.place_selected());

        session.select_slot(5);
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: offset(origin, 1, 1, 0),
                place: robot_pos,
                face: Direction::PosY,
                material: active_planet.surface_material,
            }),
        });
        assert!(session.place_selected());

        let _ = session
            .world_mut()
            .set_voxel_lazy(ore_pos, cosmos_core::voxel::Voxel::solid(ore_material));

        for _ in 0..4 {
            let _ = session.tick_world();
        }

        assert!(session.robot_id_at(robot_pos).is_none());
        let machine = session
            .machine_blocks
            .get(&machine_pos)
            .expect("machine block should exist");
        assert!(!machine.state.input_buffer.is_empty());
        let traveled_voxels = session
            .robots
            .values()
            .next()
            .expect("deployed robot should exist")
            .traveled_voxels;
        let robot_progress = session.progress().progress_of(
            &cosmos_core::achievement::AchievementId::new("robot_engineer"),
            session.achievements(),
        );
        assert!(robot_progress >= 1);
        assert_eq!(robot_progress, traveled_voxels);
    }

    #[test]
    fn furnace_loop_smelt_extract_and_unlocks_alchemist() {
        let (active_planet, mut session) = survival_session();
        let item_registry = items();
        let furnace_item = item_id(&item_registry, "furnace_block");
        let ore_item = item_id(&item_registry, "iron_ore_block");
        let fuel_item = item_id(&item_registry, "coal_chunk");
        let material_registry = materials();
        let iron_material = material_registry.id_of("iron").expect("iron material");
        let furnace_material = material_registry
            .id_of("furnace")
            .expect("furnace material");
        for item in [furnace_item, ore_item, fuel_item] {
            assert!(
                session
                    .inventory
                    .insert_stack(
                        &item_registry,
                        ItemStack {
                            item,
                            count: 1,
                            durability: None,
                        },
                    )
                    .is_none()
            );
        }
        let slot_of = |item| {
            session
                .inventory
                .slots()
                .iter()
                .position(|slot| slot.stack.map(|stack| stack.item) == Some(item))
                .expect("inserted item slot")
        };
        session.quickbar[5] = slot_of(furnace_item);
        session.quickbar[6] = slot_of(ore_item);
        session.quickbar[7] = slot_of(fuel_item);
        session.quickbar[8] = 8;
        let origin = session.player_position();
        let support_pos = offset(origin, 1, 0, 0);
        let furnace_pos = offset(origin, 1, 1, 0);
        let extraction_pos = offset(origin, 1, 2, 0);
        let solid_support = cosmos_core::voxel::Voxel::solid(active_planet.surface_material);
        let _ = session
            .world_mut()
            .set_voxel_lazy(support_pos, solid_support);
        let _ = session
            .world_mut()
            .set_voxel_lazy(furnace_pos, cosmos_core::voxel::Voxel::VACUUM);
        let _ = session
            .world_mut()
            .set_voxel_lazy(extraction_pos, cosmos_core::voxel::Voxel::VACUUM);

        session.select_slot(5);
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: support_pos,
                place: furnace_pos,
                face: Direction::PosY,
                material: active_planet.surface_material,
            }),
        });
        assert!(session.place_selected());
        assert_eq!(
            session.world().voxels().get_voxel(furnace_pos).material,
            furnace_material
        );

        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: furnace_pos,
                place: extraction_pos,
                face: Direction::PosY,
                material: furnace_material,
            }),
        });
        session.select_slot(6);
        assert!(session.interact_target());
        assert_eq!(
            session.machine_panel(),
            Some(MachinePanelState { pos: furnace_pos })
        );
        assert!(session.insert_selected_into_machine_panel());
        session.select_slot(7);
        assert!(session.insert_selected_into_machine_panel());

        for _ in 0..220 {
            let _ = session.tick_world();
        }

        session.select_slot(8);
        assert!(session.extract_from_machine_panel());
        assert!(session.available_count(iron_material) > 0);
        assert!(
            session
                .progress()
                .is_unlocked(&cosmos_core::achievement::AchievementId::new("alchemist"))
        );
    }

    #[test]
    fn processor_block_installs_chip_and_opens_editor() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let item_registry = items();
        let processor_item = item_id(&item_registry, "processor_block");
        let chip_item = item_id(&item_registry, "silicon_control_chip");
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            item_registry,
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let processor_slot = session
            .inventory
            .slots()
            .iter()
            .position(|slot| slot.stack.map(|stack| stack.item) == Some(processor_item))
            .expect("processor slot");
        let chip_slot = session
            .inventory
            .slots()
            .iter()
            .position(|slot| slot.stack.map(|stack| stack.item) == Some(chip_item))
            .expect("chip slot");
        session.quickbar[5] = processor_slot;
        session.quickbar[6] = chip_slot;
        let origin = session.player_position();
        let processor_pos = offset(origin, 1, 1, 0);
        let support_pos = offset(origin, 1, 0, 0);
        let _ = session.world_mut().set_voxel_lazy(
            support_pos,
            cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
        );
        let _ = session
            .world_mut()
            .set_voxel_lazy(processor_pos, cosmos_core::voxel::Voxel::VACUUM);

        session.select_slot(5);
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: support_pos,
                place: processor_pos,
                face: Direction::PosY,
                material: active_planet.surface_material,
            }),
        });
        assert!(session.place_selected());

        session.select_slot(6);
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: processor_pos,
                place: offset(origin, 1, 2, 0),
                face: Direction::PosY,
                material: session.processor_material(),
            }),
        });
        assert!(session.interact_target());

        session.select_slot(0);
        assert!(session.interact_target());
        let editor = session
            .script_editor()
            .expect("processor editor should open");
        assert_eq!(editor.pos, processor_pos);
        assert_eq!(editor.chip, ComputeChip::SiliconControl);
    }

    #[test]
    fn reset_script_editor_restores_default_source() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let processor_pos = offset(session.player_position(), 0, 2, 0);
        let processor_material = session.processor_material();
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = "def tick():\n    display.print('mutated')\n".to_owned();
        editor.running = true;

        assert!(session.reset_script_editor());

        let editor = session
            .script_editor()
            .expect("processor editor should remain open");
        assert_eq!(
            editor.editor_buffer,
            InGameSession::default_processor_source(ScriptLanguage::Python)
        );
        assert!(!editor.running);
        assert!(
            editor
                .terminal
                .iter()
                .any(|entry| entry.text == "reset editor buffer")
        );
    }

    #[test]
    fn wasm_script_editor_compiles_and_runs_module_text() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let processor_pos = offset(session.player_position(), 0, 2, 0);
        let processor_material = session.processor_material();
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        assert!(session.open_processor_editor(processor_pos));
        session.set_script_editor_language(ScriptLanguage::Wasm);
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = wasm_terminal_script().to_owned();

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let processor = session
            .processor_blocks
            .get(&processor_pos)
            .expect("processor block state");
        assert_eq!(processor.processor.language, ScriptLanguage::Wasm);
        assert!(processor.processor.wasm_bytes.is_some());
        let editor = session
            .script_editor()
            .expect("processor editor should remain open");
        assert!(editor.running);
        assert!(
            editor
                .terminal
                .iter()
                .any(|entry| entry.text.contains("wasm ok"))
        );
    }

    #[test]
    fn python_script_reads_creatures_through_singleplayer_tick() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let processor_pos = offset(session.player_position(), 0, 2, 0);
        let processor_material = session.processor_material();
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        let sensor_range = session
            .creatures
            .values()
            .map(|creature| {
                let pos = creature.actor.pose.position;
                (pos.x - processor_pos.x).abs()
                    + (pos.y - processor_pos.y).abs()
                    + (pos.z - processor_pos.z).abs()
            })
            .max()
            .expect("bootstrapped creature distance");
        let expected_count = session.creatures.len().to_string();
        let expected_first = session
            .creatures
            .iter()
            .min_by_key(|(id, _)| *id)
            .map(|(_, creature)| creature.species_name.clone())
            .expect("bootstrapped creature");

        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = format!(
            "def tick():\n    creatures = sensor.creatures({sensor_range}.0)\n    display.print(str(len(creatures)))\n    display.print(creatures[0].species)\n",
        );

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let terminal = &session
            .script_editor()
            .expect("processor editor should remain open")
            .terminal;
        assert!(terminal.iter().any(|entry| entry.text == expected_count));
        assert!(terminal.iter().any(|entry| entry.text == expected_first));
    }

    #[test]
    fn python_script_reads_distance_ahead_through_singleplayer_tick() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let processor_pos = offset(session.player_position(), 0, 2, 0);
        let processor_material = session.processor_material();
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        let obstacle_pos = offset(processor_pos, 0, 0, 2);
        let _ = session
            .world_mut()
            .set_voxel_lazy(obstacle_pos, cosmos_core::voxel::Voxel::solid(4));

        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer =
            "def tick():\n    display.print(f'{sensor.distance():.0f}')\n".to_owned();

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let terminal = &session
            .script_editor()
            .expect("processor editor should remain open")
            .terminal;
        assert!(terminal.iter().any(|entry| entry.text == "2"));
    }

    #[test]
    fn python_script_reads_agriculture_sensors_through_singleplayer_tick() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let processor_pos = offset(session.player_position(), 0, 2, 0);
        let processor_material = session.processor_material();
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        let crop_pos = offset(processor_pos, 1, 0, 0);
        let _ = session
            .world_mut()
            .set_voxel_lazy(crop_pos, cosmos_core::voxel::Voxel::solid(3));
        let (coord, local) = crop_pos.to_chunk_and_local();
        session.agriculture.insert(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    local,
                    CropState {
                        crop_id: 0,
                        resting_material: 3,
                        stage: 1,
                        progress: 0,
                        water_deficit: 0.0,
                        nutrient_deficit: 0.0,
                        harvestable: true,
                    },
                )]),
                soils: FxHashMap::from_iter([(
                    local,
                    SoilState {
                        moisture: 0.4,
                        nutrient: 0.7,
                    },
                )]),
            },
        );

        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = "def tick():\n    display.print(f'{agri.soil_moisture(1, 0, 0):.2f}')\n    display.print(f'{agri.soil_nutrient(1, 0, 0):.2f}')\n    display.print(str(agri.crop_stage(1, 0, 0)))\n    display.print(str(agri.crop_harvestable(1, 0, 0)))\n".to_owned();

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let terminal = &session
            .script_editor()
            .expect("processor editor should remain open")
            .terminal;
        assert!(terminal.iter().any(|entry| entry.text == "0.40"));
        assert!(terminal.iter().any(|entry| entry.text == "0.70"));
        assert!(terminal.iter().any(|entry| entry.text == "1"));
        assert!(terminal.iter().any(|entry| entry.text == "True"));
    }

    #[test]
    fn wasm_script_reads_agriculture_sensors_through_singleplayer_tick() {
        let (mut session, processor_pos) = survival_session_with_processor();
        let crop_pos = offset(processor_pos, 1, 0, 0);
        let _ = session
            .world_mut()
            .set_voxel_lazy(crop_pos, cosmos_core::voxel::Voxel::solid(3));
        let _ = seed_agriculture_fixture(&mut session, crop_pos, None);

        assert!(session.open_processor_editor(processor_pos));
        session.set_script_editor_language(ScriptLanguage::Wasm);
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = concat!(
            "(module\n",
            "  (import \"cosmos:processor/agri@0.1.0\" \"soil-moisture\" (func $soil_moisture (param i32 i32 i32) (result f32)))\n",
            "  (import \"cosmos:processor/agri@0.1.0\" \"soil-nutrient\" (func $soil_nutrient (param i32 i32 i32) (result f32)))\n",
            "  (import \"cosmos:processor/agri@0.1.0\" \"crop-stage\" (func $crop_stage (param i32 i32 i32) (result i32)))\n",
            "  (import \"cosmos:processor/agri@0.1.0\" \"crop-harvestable\" (func $crop_harvestable (param i32 i32 i32) (result i32)))\n",
            "  (import \"cosmos:processor/display@0.1.0\" \"print\" (func $display_print (param i32 i32)))\n",
            "  (memory (export \"memory\") 1)\n",
            "  (data (i32.const 0) \"agri-ok\")\n",
            "  (func (export \"tick\")\n",
            "    i32.const 1\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    call $soil_moisture\n",
            "    f32.const 0.4\n",
            "    f32.ne\n",
            "    if\n",
            "      unreachable\n",
            "    end\n",
            "    i32.const 1\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    call $soil_nutrient\n",
            "    f32.const 0.7\n",
            "    f32.ne\n",
            "    if\n",
            "      unreachable\n",
            "    end\n",
            "    i32.const 1\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    call $crop_stage\n",
            "    i32.const 1\n",
            "    i32.ne\n",
            "    if\n",
            "      unreachable\n",
            "    end\n",
            "    i32.const 1\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    call $crop_harvestable\n",
            "    i32.eqz\n",
            "    if\n",
            "      unreachable\n",
            "    end\n",
            "    i32.const 0\n",
            "    i32.const 7\n",
            "    call $display_print)\n",
            ")\n",
        )
        .to_owned();

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let editor = session
            .script_editor()
            .expect("processor editor should remain open");
        assert!(editor.running);
        assert!(editor.terminal.iter().any(|entry| entry.text == "agri-ok"));
    }

    #[test]
    fn python_script_controls_agriculture_through_singleplayer_tick() {
        let (mut session, processor_pos) = survival_session_with_processor();
        let harvest_pos = offset(processor_pos, 1, 0, 0);
        let plant_pos = offset(processor_pos, 2, 0, 0);
        let _ = session
            .world_mut()
            .set_voxel_lazy(harvest_pos, cosmos_core::voxel::Voxel::solid(4));
        let _ = session
            .world_mut()
            .set_voxel_lazy(plant_pos, cosmos_core::voxel::Voxel::solid(3));
        let (harvest_coord, harvest_local, plant_local) =
            seed_agriculture_fixture(&mut session, harvest_pos, Some(plant_pos));
        let plant_local = plant_local.expect("plant local pos");

        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = "def tick():\n    agri.harvest(1, 0, 0)\n    agri.plant(2, 0, 0, 3)\n    agri.fertilize(2, 0, 0)\n    display.print('agri-act')\n".to_owned();

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let editor = session
            .script_editor()
            .expect("processor editor should remain open");
        assert!(editor.running);
        assert!(editor.terminal.iter().any(|entry| entry.text == "agri-act"));
        assert_eq!(session.world_mut().get_voxel_lazy(harvest_pos).material, 3);
        assert_eq!(
            session.world_mut().get_voxel_lazy(plant_pos).material,
            3,
            "stage-0 wheat material should be applied"
        );
        let chunk = session
            .agriculture
            .get(&harvest_coord)
            .expect("agriculture chunk should exist");
        assert!(!chunk.crops.contains_key(&harvest_local));
        let planted = chunk
            .crops
            .get(&plant_local)
            .expect("plant action should create crop overlay");
        assert_eq!(planted.crop_id, 0);
        assert_eq!(planted.resting_material, 3);
        assert_eq!(planted.stage, 0);
        assert_eq!(planted.progress, 1);
        assert!(!planted.harvestable);
        assert_eq!(
            chunk
                .soils
                .get(&plant_local)
                .expect("plant soil should exist after fertilize")
                .nutrient,
            0.9
        );
    }

    #[test]
    fn wasm_script_controls_agriculture_through_singleplayer_tick() {
        let (mut session, processor_pos) = survival_session_with_processor();
        let harvest_pos = offset(processor_pos, 1, 0, 0);
        let plant_pos = offset(processor_pos, 2, 0, 0);
        let _ = session
            .world_mut()
            .set_voxel_lazy(harvest_pos, cosmos_core::voxel::Voxel::solid(4));
        let _ = session
            .world_mut()
            .set_voxel_lazy(plant_pos, cosmos_core::voxel::Voxel::solid(3));
        let (coord, harvest_local, plant_local) =
            seed_agriculture_fixture(&mut session, harvest_pos, Some(plant_pos));
        let plant_local = plant_local.expect("plant local pos");

        assert!(session.open_processor_editor(processor_pos));
        session.set_script_editor_language(ScriptLanguage::Wasm);
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = concat!(
            "(module\n",
            "  (import \"cosmos:processor/agri@0.1.0\" \"harvest\" (func $harvest (param i32 i32 i32)))\n",
            "  (import \"cosmos:processor/agri@0.1.0\" \"plant\" (func $plant (param i32 i32 i32 i32)))\n",
            "  (import \"cosmos:processor/agri@0.1.0\" \"fertilize\" (func $fertilize (param i32 i32 i32)))\n",
            "  (import \"cosmos:processor/display@0.1.0\" \"print\" (func $display_print (param i32 i32)))\n",
            "  (memory (export \"memory\") 1)\n",
            "  (data (i32.const 0) \"agri-act\")\n",
            "  (func (export \"tick\")\n",
            "    i32.const 1\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    call $harvest\n",
            "    i32.const 2\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    i32.const 3\n",
            "    call $plant\n",
            "    i32.const 2\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    call $fertilize\n",
            "    i32.const 0\n",
            "    i32.const 8\n",
            "    call $display_print)\n",
            ")\n",
        )
        .to_owned();

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let editor = session
            .script_editor()
            .expect("processor editor should remain open");
        assert!(editor.running);
        assert!(editor.terminal.iter().any(|entry| entry.text == "agri-act"));
        assert_eq!(session.world_mut().get_voxel_lazy(harvest_pos).material, 3);
        let chunk = session
            .agriculture
            .get(&coord)
            .expect("agriculture chunk should exist");
        assert!(!chunk.crops.contains_key(&harvest_local));
        let planted = chunk
            .crops
            .get(&plant_local)
            .expect("plant action should create crop overlay");
        assert_eq!(planted.crop_id, 0);
        assert_eq!(planted.resting_material, 3);
        assert_eq!(planted.stage, 0);
        assert_eq!(planted.progress, 1);
        assert_eq!(
            chunk
                .soils
                .get(&plant_local)
                .expect("plant soil should exist after fertilize")
                .nutrient,
            0.9
        );
    }

    #[test]
    fn python_script_controls_mechanical_blocks_through_singleplayer_tick() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let processor_pos = offset(session.player_position(), 0, 2, 0);
        let processor_material = session.processor_material();
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        let motor_pos = offset(processor_pos, 1, 0, 0);
        let piston_pos = offset(processor_pos, 2, 0, 0);
        session.mechanical_blocks.insert(
            motor_pos,
            MechanicalState {
                kind: MechanicalKind::Motor {
                    max_angular_velocity_rad_per_s: 60.0,
                },
                signal_input: 0,
                current_value: 0.0,
                target_value: 0.0,
            },
        );
        session.mechanical_blocks.insert(
            piston_pos,
            MechanicalState {
                kind: MechanicalKind::Piston { max_extension: 4 },
                signal_input: 0,
                current_value: 0.0,
                target_value: 0.0,
            },
        );

        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        let target_rad_per_s = 32.5_f32 * std::f32::consts::TAU / 60.0;
        editor.editor_buffer = format!(
            "def tick():\n    actuator.motor_set_angular_velocity(1, 0, 0, {target_rad_per_s})\n    actuator.piston_set_target(2, 0, 0, 3.0)\n    display.print('mech-ok')\n"
        );

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let editor = session
            .script_editor()
            .expect("processor editor should remain open");
        assert!(editor.running);
        assert!(editor.terminal.iter().any(|entry| entry.text == "mech-ok"));
        let motor_rad_per_s = session
            .mechanical_blocks
            .get(&motor_pos)
            .expect("motor state should exist")
            .target_value;
        assert!(
            (motor_rad_per_s - target_rad_per_s).abs() < 1e-4,
            "motor_rad_per_s={motor_rad_per_s}"
        );
        assert_eq!(
            session
                .mechanical_blocks
                .get(&piston_pos)
                .expect("piston state should exist")
                .target_value,
            3.0
        );
    }

    #[test]
    fn wasm_script_controls_mechanical_blocks_through_singleplayer_tick() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let processor_pos = offset(session.player_position(), 0, 2, 0);
        let processor_material = session.processor_material();
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        let motor_pos = offset(processor_pos, 1, 0, 0);
        let piston_pos = offset(processor_pos, 2, 0, 0);
        session.mechanical_blocks.insert(
            motor_pos,
            MechanicalState {
                kind: MechanicalKind::Motor {
                    max_angular_velocity_rad_per_s: 60.0,
                },
                signal_input: 0,
                current_value: 0.0,
                target_value: 0.0,
            },
        );
        session.mechanical_blocks.insert(
            piston_pos,
            MechanicalState {
                kind: MechanicalKind::Piston { max_extension: 4 },
                signal_input: 0,
                current_value: 0.0,
                target_value: 0.0,
            },
        );

        assert!(session.open_processor_editor(processor_pos));
        session.set_script_editor_language(ScriptLanguage::Wasm);
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        let target_rad_per_s = 32.5_f32 * std::f32::consts::TAU / 60.0;
        editor.editor_buffer = format!(
            concat!(
                "(module\n",
                "  (import \"cosmos:processor/actuator@0.1.0\" \"motor-set-angular-velocity\" (func $motor_set_speed (param i32 i32 i32 f32)))\n",
                "  (import \"cosmos:processor/actuator@0.1.0\" \"piston-set-target\" (func $piston_set_target (param i32 i32 i32 f32)))\n",
                "  (import \"cosmos:processor/display@0.1.0\" \"print\" (func $display_print (param i32 i32)))\n",
                "  (memory (export \"memory\") 1)\n",
                "  (data (i32.const 0) \"mech-ok\")\n",
                "  (func (export \"tick\")\n",
                "    i32.const 1\n",
                "    i32.const 0\n",
                "    i32.const 0\n",
                "    f32.const {target_rad_per_s}\n",
                "    call $motor_set_speed\n",
                "    i32.const 2\n",
                "    i32.const 0\n",
                "    i32.const 0\n",
                "    f32.const 3\n",
                "    call $piston_set_target\n",
                "    i32.const 0\n",
                "    i32.const 7\n",
                "    call $display_print)\n",
                ")\n",
            ),
            target_rad_per_s = target_rad_per_s,
        );

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let editor = session
            .script_editor()
            .expect("processor editor should remain open");
        assert!(editor.running);
        assert!(editor.terminal.iter().any(|entry| entry.text == "mech-ok"));
        let motor_rad_per_s = session
            .mechanical_blocks
            .get(&motor_pos)
            .expect("motor state should exist")
            .target_value;
        assert!(
            (motor_rad_per_s - target_rad_per_s).abs() < 1e-4,
            "motor_rad_per_s={motor_rad_per_s}"
        );
        assert_eq!(
            session
                .mechanical_blocks
                .get(&piston_pos)
                .expect("piston state should exist")
                .target_value,
            3.0
        );
    }

    #[test]
    fn python_script_controls_thruster_and_reads_orbit_through_singleplayer_tick() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let processor_pos = offset(session.player_position(), 0, 2, 0);
        let processor_material = session.processor_material();
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        session.processor_thrusters.insert(
            processor_pos,
            ThrusterSample {
                current_power: 0.0,
                target_power: 0.0,
            },
        );
        session.processor_orbits.insert(
            processor_pos,
            OrbitContextSample {
                orbit: KeplerOrbit {
                    semi_major_axis: 7000.0,
                    eccentricity: 0.1,
                    inclination: 0.2,
                    longitude_ascending: 0.3,
                    argument_periapsis: 0.4,
                    mean_anomaly_epoch: 0.5,
                },
                current_radius_m: 6800.0,
                mu: 398_600.441_8,
                body_radius_m: 0.0,
            },
        );

        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = "def tick():\n    current = orbit.current()\n    transfer = orbit.hohmann(12000.0)\n    display.print(f'{current.semi_major_axis_m:.1f}')\n    display.print(str(transfer.burn1_dv > 0.0))\n    display.print(f'{orbit.circularize():.3f}')\n    actuator.thruster_set_power(0.75)\n".to_owned();

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let terminal = &session
            .script_editor()
            .expect("processor editor should remain open")
            .terminal;
        assert!(terminal.iter().any(|entry| entry.text == "7000.0"));
        assert!(terminal.iter().any(|entry| entry.text == "True"));
        assert!(terminal.iter().any(|entry| entry.text != "0.000"));
        assert_eq!(
            session
                .processor_thrusters
                .get(&processor_pos)
                .expect("thruster state should exist")
                .target_power,
            0.75
        );
    }

    #[test]
    fn wasm_script_controls_thruster_and_reads_orbit_through_singleplayer_tick() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let processor_pos = offset(session.player_position(), 0, 2, 0);
        let processor_material = session.processor_material();
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        session.processor_thrusters.insert(
            processor_pos,
            ThrusterSample {
                current_power: 0.0,
                target_power: 0.0,
            },
        );
        session.processor_orbits.insert(
            processor_pos,
            OrbitContextSample {
                orbit: KeplerOrbit {
                    semi_major_axis: 7000.0,
                    eccentricity: 0.1,
                    inclination: 0.2,
                    longitude_ascending: 0.3,
                    argument_periapsis: 0.4,
                    mean_anomaly_epoch: 0.5,
                },
                current_radius_m: 6800.0,
                mu: 398_600.441_8,
                body_radius_m: 0.0,
            },
        );

        assert!(session.open_processor_editor(processor_pos));
        session.set_script_editor_language(ScriptLanguage::Wasm);
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = concat!(
            "(module\n",
            "  (import \"cosmos:processor/actuator@0.1.0\" \"thruster-set-power\" (func $thruster_set_power (param f32)))\n",
            "  (import \"cosmos:processor/orbit@0.1.0\" \"current\" (func $orbit_current (param i32)))\n",
            "  (import \"cosmos:processor/orbit@0.1.0\" \"hohmann\" (func $orbit_hohmann (param f64 i32)))\n",
            "  (import \"cosmos:processor/orbit@0.1.0\" \"circularize\" (func $orbit_circularize (result f64)))\n",
            "  (import \"cosmos:processor/display@0.1.0\" \"print\" (func $display_print (param i32 i32)))\n",
            "  (memory (export \"memory\") 1)\n",
            "  (data (i32.const 0) \"orbit-ok\")\n",
            "  (func (export \"tick\")\n",
            "    f32.const 0.75\n",
            "    call $thruster_set_power\n",
            "    i32.const 16\n",
            "    call $orbit_current\n",
            "    f64.const 12000\n",
            "    i32.const 64\n",
            "    call $orbit_hohmann\n",
            "    call $orbit_circularize\n",
            "    f64.const 0\n",
            "    f64.eq\n",
            "    if\n",
            "      unreachable\n",
            "    end\n",
            "    i32.const 0\n",
            "    i32.const 8\n",
            "    call $display_print)\n",
            ")\n",
        )
        .to_owned();

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let terminal = &session
            .script_editor()
            .expect("processor editor should remain open")
            .terminal;
        assert!(terminal.iter().any(|entry| entry.text == "orbit-ok"));
        assert_eq!(
            session
                .processor_thrusters
                .get(&processor_pos)
                .expect("thruster state should exist")
                .target_power,
            0.75
        );
    }

    #[test]
    fn python_script_controls_logistics_through_singleplayer_tick() {
        let (mut session, processor_pos) = survival_session_with_processor();
        let (ore_material, container_pos, sorter_pos) =
            seed_logistics_fixture(&mut session, processor_pos);

        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = format!(
            "def tick():\n    items = logistics_io.container_list(1, 0, 0)\n    display.print(str(len(items)))\n    display.print(str(items[0][0]))\n    display.print(str(items[0][1]))\n    display.print(f'{{logistics_io.belt_speed(2, 0, 0):.1f}}')\n    display.print(str(logistics_io.container_insert(1, 0, 0, {ore_material}, 2)))\n    display.print(str(logistics_io.container_extract(1, 0, 0, {ore_material}, 3)))\n    logistics_io.sorter_set_filter(3, 0, 0, {ore_material})\n",
        );

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let terminal = &session
            .script_editor()
            .expect("processor editor should remain open")
            .terminal;
        assert!(terminal.iter().any(|entry| entry.text == "1"));
        assert!(
            terminal
                .iter()
                .any(|entry| entry.text == ore_material.to_string())
        );
        assert!(terminal.iter().any(|entry| entry.text == "5"));
        assert!(terminal.iter().any(|entry| entry.text == "1.5"));
        assert!(terminal.iter().any(|entry| entry.text == "2"));
        assert!(terminal.iter().any(|entry| entry.text == "3"));

        let container = session
            .logistics_blocks
            .get(&container_pos)
            .expect("container logistics state");
        assert_eq!(
            container.container_material_items(&session.items),
            Some(vec![(ore_material, 4)])
        );
        let sorter = session
            .logistics_blocks
            .get(&sorter_pos)
            .expect("sorter logistics state");
        assert!(matches!(
            sorter.kind,
            LogisticsKind::Sorter {
                filter: Some(filter)
            } if filter == ore_material
        ));
    }

    const WASM_LOGISTICS_PREAMBLE: &str = concat!(
        "(module\n",
        "  (import \"cosmos:processor/logistics-io@0.1.0\" \"container-list\" ",
        "(func $container_list (param i32 i32 i32 i32)))\n",
        "  (import \"cosmos:processor/logistics-io@0.1.0\" \"container-insert\" ",
        "(func $container_insert (param i32 i32 i32 i32 i32) (result i32)))\n",
        "  (import \"cosmos:processor/logistics-io@0.1.0\" \"container-extract\" ",
        "(func $container_extract (param i32 i32 i32 i32 i32) (result i32)))\n",
        "  (import \"cosmos:processor/logistics-io@0.1.0\" \"belt-speed\" ",
        "(func $belt_speed (param i32 i32 i32) (result f32)))\n",
        "  (import \"cosmos:processor/logistics-io@0.1.0\" \"sorter-set-filter\" ",
        "(func $sorter_set_filter (param i32 i32 i32 i32)))\n",
        "  (import \"cosmos:processor/display@0.1.0\" \"print\" (func $display_print (param i32 i32)))\n",
        "  (memory (export \"memory\") 1)\n",
        "  (data (i32.const 0) \"logi-ok\")\n",
        "  (global $heap (mut i32) (i32.const 32))\n",
        "  (func (export \"cabi_realloc\") (param i32 i32 i32 i32) (result i32)\n",
        "    (local $ptr i32)\n",
        "    global.get $heap\n",
        "    local.set $ptr\n",
        "    local.get $ptr\n",
        "    local.get 3\n",
        "    i32.add\n",
        "    global.set $heap\n",
        "    local.get $ptr)\n",
    );

    fn wasm_logistics_script(ore_material: cosmos_core::voxel::MaterialId) -> String {
        format!(
            concat!(
                "{preamble}",
                "  (func (export \"tick\")\n",
                "    (local $items_ptr i32)\n",
                "    (local $items_len i32)\n",
                "    i32.const 1\n",
                "    i32.const 0\n",
                "    i32.const 0\n",
                "    i32.const 16\n",
                "    call $container_list\n",
                "    i32.const 16\n",
                "    i32.load\n",
                "    local.set $items_ptr\n",
                "    i32.const 20\n",
                "    i32.load\n",
                "    local.set $items_len\n",
                "    local.get $items_len\n",
                "    i32.const 1\n",
                "    i32.ne\n",
                "    if\n",
                "      unreachable\n",
                "    end\n",
                "    local.get $items_ptr\n",
                "    i32.load16_u\n",
                "    i32.const {ore_material}\n",
                "    i32.ne\n",
                "    if\n",
                "      unreachable\n",
                "    end\n",
                "    local.get $items_ptr\n",
                "    i32.load16_u offset=2\n",
                "    i32.const 5\n",
                "    i32.ne\n",
                "    if\n",
                "      unreachable\n",
                "    end\n",
                "    i32.const 1\n",
                "    i32.const 0\n",
                "    i32.const 0\n",
                "    i32.const {ore_material}\n",
                "    i32.const 2\n",
                "    call $container_insert\n",
                "    i32.eqz\n",
                "    if\n",
                "      unreachable\n",
                "    end\n",
                "    i32.const 1\n",
                "    i32.const 0\n",
                "    i32.const 0\n",
                "    i32.const {ore_material}\n",
                "    i32.const 3\n",
                "    call $container_extract\n",
                "    i32.const 3\n",
                "    i32.ne\n",
                "    if\n",
                "      unreachable\n",
                "    end\n",
                "    i32.const 2\n",
                "    i32.const 0\n",
                "    i32.const 0\n",
                "    call $belt_speed\n",
                "    f32.const 1.5\n",
                "    f32.ne\n",
                "    if\n",
                "      unreachable\n",
                "    end\n",
                "    i32.const 3\n",
                "    i32.const 0\n",
                "    i32.const 0\n",
                "    i32.const {ore_material}\n",
                "    call $sorter_set_filter\n",
                "    i32.const 0\n",
                "    i32.const 7\n",
                "    call $display_print)\n",
                ")\n",
            ),
            preamble = WASM_LOGISTICS_PREAMBLE,
            ore_material = ore_material,
        )
    }

    #[test]
    fn wasm_script_controls_logistics_through_singleplayer_tick() {
        let (mut session, processor_pos) = survival_session_with_processor();
        let (ore_material, container_pos, sorter_pos) =
            seed_logistics_fixture(&mut session, processor_pos);

        assert!(session.open_processor_editor(processor_pos));
        session.set_script_editor_language(ScriptLanguage::Wasm);
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = wasm_logistics_script(ore_material);

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let editor = session
            .script_editor()
            .expect("processor editor should remain open");
        assert!(editor.running);
        let terminal_entries = editor
            .terminal
            .iter()
            .map(|entry| entry.text.as_str())
            .collect::<Vec<_>>();
        assert!(
            terminal_entries.contains(&"logi-ok"),
            "terminal entries: {terminal_entries:?}"
        );

        let container = session
            .logistics_blocks
            .get(&container_pos)
            .expect("container logistics state");
        assert_eq!(
            container.container_material_items(&session.items),
            Some(vec![(ore_material, 4)])
        );
        let sorter = session
            .logistics_blocks
            .get(&sorter_pos)
            .expect("sorter logistics state");
        assert!(matches!(
            sorter.kind,
            LogisticsKind::Sorter {
                filter: Some(filter)
            } if filter == ore_material
        ));
    }

    #[test]
    fn python_script_targets_nearest_creature_through_singleplayer_tick() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let processor_pos = offset(session.player_position(), 0, 2, 0);
        let processor_material = session.processor_material();
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        let sensor_range = session
            .creatures
            .values()
            .map(|creature| {
                let pos = creature.actor.pose.position;
                (pos.x - processor_pos.x).abs()
                    + (pos.y - processor_pos.y).abs()
                    + (pos.z - processor_pos.z).abs()
            })
            .max()
            .expect("bootstrapped creature distance");
        let expected_target = session
            .creatures
            .iter()
            .min_by_key(|(_, creature)| {
                let pos = creature.actor.pose.position;
                let dx = pos.x - processor_pos.x;
                let dy = pos.y - processor_pos.y;
                let dz = pos.z - processor_pos.z;
                dx * dx + dy * dy + dz * dz
            })
            .map(|(id, _)| *id)
            .expect("bootstrapped creature");

        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer =
            format!("def tick():\n    actuator.weapon_target_nearest_creature({sensor_range}.0)\n");

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let processor = session
            .processor_blocks
            .get(&processor_pos)
            .expect("processor block state");
        assert_eq!(processor.target_creature, Some(expected_target));
    }

    #[test]
    fn python_script_fires_weapon_through_singleplayer_tick() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        // Site the processor next to the creature it is going to shoot.
        //
        // This used to sit two voxels above the player and assume the seeded
        // fauna happened to land within weapon range of it — which held only
        // while the surface under the spawn point happened to be within a
        // couple of metres of the spawn altitude. Rescaling the planet moved
        // the noise input and the assumption stopped holding. The subject here
        // is a script firing a weapon, not where fauna spawn.
        let (target_id, target_pos) = session
            .creatures
            .iter()
            .map(|(id, creature)| (*id, creature.actor.pose.position))
            .min_by_key(|(id, _)| *id)
            .expect("bootstrapped creature");
        let processor_pos = offset(target_pos, 2, 1, 0);
        let processor_material = session.processor_material();
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        let distance_sq = {
            let dx = target_pos.x - processor_pos.x;
            let dy = target_pos.y - processor_pos.y;
            let dz = target_pos.z - processor_pos.z;
            dx * dx + dy * dy + dz * dz
        };
        assert!(
            distance_sq <= i64::from(SCRIPT_ACTION_RANGE) * i64::from(SCRIPT_ACTION_RANGE),
            "the processor must be sited within weapon range of its target"
        );

        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = format!(
            "def tick():\n    actuator.weapon_target_creature({target_id})\n    actuator.weapon_fire()\n"
        );

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();
        let packets = session.drain_packets();

        assert!(!session.creatures.contains_key(&target_id));
        let processor = session
            .processor_blocks
            .get(&processor_pos)
            .expect("processor block state");
        assert_eq!(processor.target_creature, None);
        assert!(packets.iter().any(|packet| matches!(
            packet,
            ServerPacket::CreatureDeath(death) if death.creature_id == target_id
        )));
    }

    #[test]
    fn python_script_sets_machine_recipe_through_singleplayer_tick() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let processor_pos = offset(session.player_position(), 0, 2, 0);
        let processor_material = session.processor_material();
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        let furnace_material = session
            .materials
            .id_of("furnace")
            .expect("furnace material");
        let machine_pos = offset(processor_pos, 1, 0, 0);
        let _ = session.world_mut().set_voxel_lazy(
            machine_pos,
            cosmos_core::voxel::Voxel::solid(furnace_material),
        );
        let mut machine = session.default_machine_state(machine_pos, furnace_material);
        machine.state.set_recipe(None);
        session.machine_blocks.insert(machine_pos, machine);

        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = "def tick():\n    machine_io.set_recipe(1, 0, 0, 'iron_ingot')\n    display.print(machine_io.status(1, 0, 0))\n".to_owned();

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();
        let _ = session.tick_world();

        let machine = session
            .machine_blocks
            .get(&machine_pos)
            .expect("machine block state");
        assert_eq!(
            machine.state.recipe_name(&session.recipes),
            Some("iron_ingot")
        );
        let terminal = &session
            .script_editor()
            .expect("processor editor should remain open")
            .terminal;
        assert!(
            terminal
                .iter()
                .any(|entry| entry.text == "idle" || entry.text == "unpowered")
        );
    }

    #[test]
    fn spawning_creature_queues_creature_spawn_packet() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let _ = session.drain_packets();
        let (creature_id, pos) = spawn_test_creature(&mut session);
        let packets = session.drain_packets();
        assert!(packets.iter().any(|packet| matches!(
            packet,
            ServerPacket::CreatureSpawn(spawn)
                if spawn.creature_id == creature_id && spawn.pose.position == pos
        )));
    }

    #[test]
    fn moving_creature_actor_queues_creature_update_packet() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let _ = session.drain_packets();
        let (creature_id, origin) = spawn_test_creature(&mut session);
        let _ = session.drain_packets();
        let target = offset(origin, 1, 0, 0);
        let _ = session
            .world_mut()
            .set_voxel_lazy(target, cosmos_core::voxel::Voxel::VACUUM);

        assert!(session.move_creature_actor(creature_id, target));
        let packets = session.drain_packets();
        assert!(packets.iter().any(|packet| matches!(
            packet,
            ServerPacket::CreatureUpdate(update)
                if update.creature_id == creature_id && update.pose.position == target
        )));
    }

    #[test]
    fn harvesting_creature_queues_creature_death_packet() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let _ = session.drain_packets();
        let (creature_id, pos) = spawn_test_creature(&mut session);
        let _ = session.drain_packets();

        assert!(session.harvest_creature(pos));
        for material_name in ["flesh", "bone", "chitin"] {
            let material_id = session
                .materials()
                .id_of(material_name)
                .expect("creature drop material should exist");
            assert!(
                session.items().item_for_material(material_id).is_some(),
                "missing backing item for creature drop material {material_name}"
            );
        }
        let packets = session.drain_packets();
        assert!(packets.iter().any(|packet| matches!(
            packet,
            ServerPacket::CreatureDeath(death)
                if death.creature_id == creature_id && death.pose.position == pos
        )));
    }

    #[test]
    fn mute_and_unmute_commands_update_chat_state() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );

        session.chat_mut().draft_mut().push_str("/mute lex");
        assert!(session.submit_chat("player-local"));
        assert!(session.chat().is_muted("lex"));
        assert!(matches!(
            session.chat().history().last(),
            Some(entry)
                if entry.kind == ChatMessageKind::System && entry.content == "Muted lex"
        ));

        session.chat_mut().push(crate::interaction::ChatEntry {
            sender: "lex".into(),
            content: "hidden".into(),
            kind: ChatMessageKind::Player,
        });
        assert!(
            session
                .chat()
                .history()
                .iter()
                .all(|entry| entry.content != "hidden")
        );

        session.chat_mut().draft_mut().push_str("/unmute lex");
        assert!(session.submit_chat("player-local"));
        assert!(!session.chat().is_muted("lex"));
    }

    #[test]
    fn singleplayer_admin_commands_update_local_session_state() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let wood = item_id(&session.items, "wood_block");
        let initial_wood = session.inventory().count_item(wood);

        session
            .chat_mut()
            .draft_mut()
            .push_str("/tp player-local 9 8 7");
        assert!(session.submit_chat("player-local"));
        assert_eq!(session.player_position(), WorldPos { x: 9, y: 8, z: 7 });

        session
            .chat_mut()
            .draft_mut()
            .push_str("/give player-local wood_block 2");
        assert!(session.submit_chat("player-local"));
        assert_eq!(session.inventory().count_item(wood), initial_wood + 2);

        session
            .chat_mut()
            .draft_mut()
            .push_str("/gamemode player-local creative");
        assert!(session.submit_chat("player-local"));
        assert_eq!(session.game_mode(), GameMode::Creative);

        session.chat_mut().draft_mut().push_str("/time 345");
        assert!(session.submit_chat("player-local"));
        assert_eq!(session.world_tick(), 345);
    }

    #[test]
    fn unsupported_singleplayer_admin_command_reports_system_error() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );

        session.chat_mut().draft_mut().push_str("/weather storm");
        assert!(session.submit_chat("player-local"));
        assert!(matches!(
            session.chat().history().last(),
            Some(entry)
                if entry.kind == ChatMessageKind::System
                    && entry.content == "singleplayer does not support /weather"
        ));
    }

    #[test]
    fn applying_social_packets_updates_chat_and_roster() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let lex = PlayerPresence {
            player: PlayerId(7),
            identity_code: IdentityCode::from_bytes([7; 8]),
            display_name: "lex".into(),
        };
        let ally = PlayerPresence {
            player: PlayerId(8),
            identity_code: IdentityCode::from_bytes([8; 8]),
            display_name: "ally".into(),
        };

        session.apply_server_packet(&ServerPacket::PlayerRoster {
            players: vec![lex.clone()],
        });
        assert_eq!(session.player_roster(), vec![lex.clone()]);

        session.apply_server_packet(&ServerPacket::PlayerJoined {
            player: ally.clone(),
        });
        assert!(matches!(
            session.chat().history().last(),
            Some(entry)
                if entry.sender == "system"
                    && entry.content == "ally joined"
                    && entry.kind == ChatMessageKind::PlayerJoined
        ));

        session.apply_server_packet(&ServerPacket::ChatBroadcast {
            sender_name: "lex".into(),
            content: "hello".into(),
        });
        assert!(matches!(
            session.chat().history().last(),
            Some(entry)
                if entry.sender == "lex"
                    && entry.content == "hello"
                    && entry.kind == ChatMessageKind::Player
        ));

        session.apply_server_packet(&ServerPacket::PlayerLeft { player: ally });
        assert_eq!(session.player_roster(), vec![lex]);
        assert!(matches!(
            session.chat().history().last(),
            Some(entry)
                if entry.sender == "system"
                    && entry.content == "ally left"
                    && entry.kind == ChatMessageKind::PlayerLeft
        ));
    }

    #[test]
    fn remote_chat_submission_queues_client_packet() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );

        session.configure_as_remote_client(IdentityCode::from_bytes([9; 8]));
        session.chat_mut().draft_mut().push_str("hello remote");

        assert!(session.submit_chat("player-local"));
        assert_eq!(session.drain_packets(), []);
        assert_eq!(
            session.drain_client_packets(),
            vec![ClientPacket::chat("hello remote")]
        );
    }

    #[test]
    fn remote_move_player_predicts_position_and_queues_directional_input() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        session.configure_as_remote_client(IdentityCode::from_bytes([2; 8]));
        session.set_world_tick(41);
        let before = session.player_position();

        assert!(session.move_player(Direction::PosX));
        assert_eq!(session.player_position().x, before.x + 1);
        assert_eq!(
            session.drain_client_packets(),
            vec![ClientPacket::Input {
                tick: cosmos_net::Tick(42),
                direction: Direction::PosX,
            }]
        );
    }

    #[test]
    fn remote_entity_update_replays_unconfirmed_inputs_after_correction() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let self_code = IdentityCode::from_bytes([6; 8]);
        let self_presence = PlayerPresence {
            player: PlayerId(21),
            identity_code: self_code,
            display_name: "self".into(),
        };
        session.configure_as_remote_client(self_code);
        session.apply_server_packet(&ServerPacket::PlayerRoster {
            players: vec![self_presence],
        });
        session.set_world_tick(10);
        let before = session.player_position();

        assert!(session.move_player(Direction::PosX));
        assert!(session.move_player(Direction::PosX));
        assert_eq!(session.player_position().x, before.x + 2);

        session.apply_server_packet(&ServerPacket::Ack { tick: Tick(11) });
        session.apply_server_packet(&ServerPacket::EntityUpdate {
            player: PlayerId(21),
            position: vec3_from_pos(before),
        });
        session.finalize_remote_frame();

        assert_eq!(session.player_position().x, before.x + 1);
    }

    #[test]
    fn remote_entity_updates_consume_authoritative_ticks_in_order() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let self_code = IdentityCode::from_bytes([7; 8]);
        let self_presence = PlayerPresence {
            player: PlayerId(22),
            identity_code: self_code,
            display_name: "self".into(),
        };
        session.configure_as_remote_client(self_code);
        session.apply_server_packet(&ServerPacket::PlayerRoster {
            players: vec![self_presence],
        });
        session.set_world_tick(30);
        let before = session.player_position();

        assert!(session.move_player(Direction::PosX));
        assert!(session.move_player(Direction::PosX));
        assert_eq!(session.player_position().x, before.x + 2);

        session.apply_server_packet(&ServerPacket::Ack { tick: Tick(31) });
        session.apply_server_packet(&ServerPacket::Ack { tick: Tick(32) });
        session.apply_server_packet(&ServerPacket::EntityUpdate {
            player: PlayerId(22),
            position: vec3_from_pos(before),
        });
        session.apply_server_packet(&ServerPacket::EntityUpdate {
            player: PlayerId(22),
            position: vec3_from_xyz(before.x + 1, before.y, before.z),
        });
        session.finalize_remote_frame();

        assert_eq!(session.player_position().x, before.x + 1);
    }

    #[test]
    fn remote_break_target_queues_remove_voxel_packet() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let target_pos = offset(session.player_position(), 0, 1, 0);
        let _ = session.world_mut().set_voxel_lazy(
            target_pos,
            cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
        );

        session.configure_as_remote_client(IdentityCode::from_bytes([3; 8]));
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: target_pos,
                place: offset(target_pos, 0, 1, 0),
                face: Direction::PosY,
                material: active_planet.surface_material,
            }),
        });

        assert!(session.break_target());
        assert_eq!(
            session.world().voxels().get_voxel(target_pos).material,
            active_planet.surface_material
        );
        assert_eq!(session.drain_packets(), []);
        assert_eq!(
            session.drain_client_packets(),
            vec![ClientPacket::RemoveVoxel { pos: target_pos }]
        );
        assert_eq!(
            session.take_break_effects(),
            [] as [cosmos_render::ParticleEmitterRequest; 0]
        );
        session.target = None;
        session.apply_remote_voxel_change(target_pos, 0);
        session.apply_remote_voxel_change(target_pos, 0);
        assert_eq!(session.take_break_effects().len(), 1);
    }

    #[test]
    fn remote_place_selected_queues_place_voxel_packet() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let target_pos = offset(session.player_position(), 0, 1, 0);
        let place_pos = offset(target_pos, 0, 1, 0);
        let _ = session.world_mut().set_voxel_lazy(
            target_pos,
            cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
        );
        let _ = session
            .world_mut()
            .set_voxel_lazy(place_pos, cosmos_core::voxel::Voxel::VACUUM);
        let material = session.selected_material();
        let before = session.available_count(material);

        session.configure_as_remote_client(IdentityCode::from_bytes([4; 8]));
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: target_pos,
                place: place_pos,
                face: Direction::PosY,
                material: active_planet.surface_material,
            }),
        });

        assert!(session.place_selected());
        assert_eq!(session.world().voxels().get_voxel(place_pos).material, 0);
        assert_eq!(session.available_count(material), before);
        assert_eq!(session.drain_packets(), []);
        assert_eq!(
            session.drain_client_packets(),
            vec![ClientPacket::PlaceVoxel {
                pos: place_pos,
                material,
            }]
        );
    }

    #[test]
    fn remote_script_editor_actions_queue_client_packets() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let processor_pos = offset(session.player_position(), 0, 2, 0);
        let processor_material = session.processor_material();
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        session.configure_as_remote_client(IdentityCode::from_bytes([5; 8]));
        assert!(session.open_processor_editor(processor_pos));
        let source = "def tick():\n    display.print('queued')\n";
        session
            .script_editor_mut()
            .expect("processor editor should remain open")
            .editor_buffer = source.to_owned();

        assert!(session.save_script_editor());
        let processor_id = session
            .processor_blocks
            .get(&processor_pos)
            .expect("remote processor state created")
            .processor
            .id;
        assert_eq!(
            session.drain_client_packets(),
            vec![ClientPacket::ScriptSave {
                id: processor_id,
                pos: processor_pos,
                editor_buffer: source.to_owned(),
                program: cosmos_core::script::ScriptProgram::Python(
                    cosmos_core::script::PythonSource {
                        source_text: source.to_owned(),
                    },
                ),
            }]
        );

        assert!(session.start_script_editor());
        assert_eq!(
            session.drain_client_packets(),
            vec![
                ClientPacket::ScriptSave {
                    id: processor_id,
                    pos: processor_pos,
                    editor_buffer: source.to_owned(),
                    program: cosmos_core::script::ScriptProgram::Python(
                        cosmos_core::script::PythonSource {
                            source_text: source.to_owned(),
                        },
                    ),
                },
                ClientPacket::ScriptRun { pos: processor_pos },
            ]
        );
        assert!(
            !session
                .script_editor()
                .expect("processor editor should remain open")
                .running
        );

        assert!(session.stop_script_editor());
        assert_eq!(
            session.drain_client_packets(),
            vec![ClientPacket::ScriptStop { pos: processor_pos }]
        );
        assert_eq!(session.drain_packets(), []);
    }

    #[test]
    fn remote_entity_updates_follow_local_identity() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let self_code = IdentityCode::from_bytes([7; 8]);
        let self_presence = PlayerPresence {
            player: PlayerId(17),
            identity_code: self_code,
            display_name: "self".into(),
        };

        session.configure_as_remote_client(self_code);
        session.apply_server_packet(&ServerPacket::PlayerRoster {
            players: vec![self_presence],
        });
        session.apply_server_packet(&ServerPacket::EntityUpdate {
            player: PlayerId(17),
            position: cosmos_net::Vec3Wire::new(11.0, 12.0, 13.0),
        });

        assert_eq!(
            session.player_position(),
            WorldPos {
                x: 11,
                y: 12,
                z: 13
            }
        );
        assert!(!session.tick_world());
    }

    #[test]
    fn applying_error_packet_surfaces_system_chat_message() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );

        session.apply_server_packet(&ServerPacket::error("admin command unavailable"));

        assert!(matches!(
            session.chat().history().last(),
            Some(entry)
                if entry.sender == "system"
                    && entry.content == "admin command unavailable"
                    && entry.kind == ChatMessageKind::System
        ));
    }

    #[test]
    fn applying_world_sync_packets_updates_chunk_and_voxel_state() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let (coord, _) = active_planet
            .spawn_point
            .expect("spawn point")
            .to_chunk_and_local();
        let local = LocalPos::new(2, 3, 4);
        let target = coord.to_world_pos(local);
        let mut chunk = cosmos_voxel::ChunkData::new(coord);
        chunk.set(
            local,
            cosmos_core::voxel::Voxel::solid(9).with_temperature_kelvin(333.0),
        );

        session.apply_server_packet(&ServerPacket::ChunkData(
            cosmos_net::ChunkDataPacket::encode_chunk(&chunk).expect("encode remote chunk"),
        ));
        assert_eq!(session.world().voxels().get_voxel(target).material, 9);

        session.apply_server_packet(&ServerPacket::VoxelChange(cosmos_net::VoxelChange {
            pos: target,
            material: 12,
        }));
        let gas_voxel = session.world().voxels().get_voxel(target);
        assert_eq!(gas_voxel.material, 0);
        assert_eq!(gas_voxel.fluid_type, 12);
        assert_eq!(gas_voxel.fluid_level, u8::MAX);

        session.apply_server_packet(&ServerPacket::VoxelChange(cosmos_net::VoxelChange {
            pos: target,
            material: 0,
        }));
        let cleared = session.world().voxels().get_voxel(target);
        assert_eq!(cleared.material, 0);
        assert_eq!(cleared.fluid_level, 0);
    }

    #[test]
    fn applying_creature_sync_packets_updates_world_and_creature_state() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let species_name = session
            .world()
            .biomes()
            .get_by_name(
                active_planet
                    .biome_table
                    .first()
                    .expect("starter biome entry must exist"),
            )
            .and_then(|biome| biome.creature_species.first())
            .expect("starter biome creature species")
            .clone();
        let def = session.find_creature_def(&species_name);
        let spawn_pos = offset(session.player_position(), 4, 0, 0);
        let moved_pos = offset(spawn_pos, 1, 0, 0);
        let _ = session
            .world_mut()
            .set_voxel_lazy(spawn_pos, cosmos_core::voxel::Voxel::VACUUM);
        let _ = session
            .world_mut()
            .set_voxel_lazy(moved_pos, cosmos_core::voxel::Voxel::VACUUM);
        let material = cosmos_core::creature::creature_display_material_runtime(
            &def,
            active_planet.surface_material,
        );

        session.apply_server_packet(&ServerPacket::CreatureSpawn(cosmos_net::CreatureSpawn {
            creature_id: 88,
            species_name: species_name.clone(),
            pose: cosmos_core::actor::ActorPose {
                position: spawn_pos,
                facing: Direction::PosX,
                eye_height: 1.0,
            },
            material,
            variation: def.body_plan.variation,
            health: 17.0,
        }));
        assert_eq!(
            session.world().voxels().get_voxel(spawn_pos).material,
            material
        );
        assert_eq!(
            session
                .creatures
                .get(&88)
                .expect("remote creature inserted")
                .species_name,
            species_name
        );

        session.apply_server_packet(&ServerPacket::CreatureUpdate(cosmos_net::CreatureUpdate {
            creature_id: 88,
            pose: cosmos_core::actor::ActorPose {
                position: moved_pos,
                facing: Direction::NegZ,
                eye_height: 1.0,
            },
            health: 15.0,
            hunger: 0.4,
            fear: 0.2,
            fatigue: 0.1,
        }));
        let creature = session.creatures.get(&88).expect("remote creature updated");
        assert_eq!(creature.actor.pose.position, moved_pos);
        assert_eq!(creature.health, 15.0);
        assert_eq!(session.world().voxels().get_voxel(spawn_pos).material, 0);
        assert_eq!(
            session.world().voxels().get_voxel(moved_pos).material,
            material
        );
        let death_pose = creature.actor.pose;

        session.apply_server_packet(&ServerPacket::CreatureDeath(cosmos_net::CreatureDeath {
            creature_id: 88,
            pose: death_pose,
            drops: def.drops,
        }));
        assert!(!session.creatures.contains_key(&88));
        assert_eq!(session.world().voxels().get_voxel(moved_pos).material, 0);
    }

    #[test]
    fn applying_script_sync_packets_updates_processor_state_and_terminal() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let pos = offset(session.player_position(), 0, 2, 0);

        session.apply_server_packet(&ServerPacket::ScriptData {
            script: cosmos_net::ScriptData {
                pos,
                chip: ComputeChip::SiliconControl,
                running: true,
                editor_buffer: "def tick():\n    display.print('hi')\n".into(),
                program: cosmos_core::script::ScriptProgram::Python(
                    cosmos_core::script::PythonSource {
                        source_text: "def tick():\n    display.print('hi')\n".into(),
                    },
                ),
            },
        });
        let processor = session
            .processor_blocks
            .get(&pos)
            .expect("remote processor inserted");
        let processor_id = processor.processor.id;
        assert_eq!(processor.processor.chip, ComputeChip::SiliconControl);
        assert_eq!(processor.processor.language, ScriptLanguage::Python);
        assert!(processor.processor.running);
        assert_eq!(
            session.world().voxels().get_voxel(pos).material,
            session.processor_material()
        );

        assert!(session.open_processor_editor(pos));
        session.apply_server_packet(&ServerPacket::ScriptOutput {
            pos,
            text: "hi".into(),
        });
        session.apply_server_packet(&ServerPacket::ScriptSaved {
            id: processor_id,
            tick: cosmos_net::Tick(42),
        });
        session.apply_server_packet(&ServerPacket::ScriptError {
            pos,
            error: "boom".into(),
        });
        let editor = session
            .script_editor()
            .expect("processor editor remains open");
        assert!(!editor.running);
        assert!(editor.terminal.iter().any(|entry| entry.text == "hi"));
        assert!(
            editor
                .terminal
                .iter()
                .any(|entry| entry.text == "saved processor script at tick 42")
        );
        assert!(editor.terminal.iter().any(|entry| entry.text == "boom"));
        assert!(
            !session
                .processor_blocks
                .get(&pos)
                .expect("processor remains tracked")
                .processor
                .running
        );
    }

    #[test]
    fn applying_remote_achievement_unlock_updates_progress_and_feedback() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let _ = session.drain_packets();
        let _ = session.drain_toasts();

        session.apply_server_packet(&ServerPacket::AchievementUnlock {
            achievement_id: "lumberjack".into(),
        });

        assert!(
            session
                .progress()
                .is_unlocked(&cosmos_core::achievement::AchievementId::new("lumberjack"))
        );
        assert_eq!(session.drain_toasts().len(), 1);
        assert!(matches!(
            session.chat().history().last(),
            Some(entry) if entry.kind == ChatMessageKind::AchievementUnlock
        ));
        assert_eq!(session.drain_packets(), []);
    }

    #[test]
    fn python_scripts_exchange_radio_messages_across_ticks() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let spawn = active_planet.spawn_point.expect("spawn point");
        let sender_pos = WorldPos {
            x: spawn.x,
            y: spawn.y + 2,
            z: spawn.z,
        };
        let receiver_pos = WorldPos {
            x: spawn.x + 1,
            y: spawn.y + 2,
            z: spawn.z,
        };

        session.restore_script_records(&[
            python_script_record(101, sender_pos, "def tick():\n    radio.send(4, b'ping')\n"),
            python_script_record(
                102,
                receiver_pos,
                "def tick():\n    data = radio.recv(4)\n    if data == b'ping':\n        display.print('ping')\n",
            ),
        ]);

        let _ = session.tick_world();
        assert!(!session.drain_packets().iter().any(|packet| {
            matches!(
                packet,
                ServerPacket::ScriptOutput { pos, text } if *pos == receiver_pos && text == "ping"
            )
        }));

        let _ = session.tick_world();
        let packets = session.drain_packets();
        assert!(packets.iter().any(|packet| {
            matches!(
                packet,
                ServerPacket::ScriptOutput { pos, text } if *pos == receiver_pos && text == "ping"
            )
        }));
    }

    #[test]
    fn python_script_writes_disk_and_reads_it_on_next_tick() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let spawn = active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x,
            y: spawn.y + 2,
            z: spawn.z,
        };

        session.restore_script_records(&[python_script_record(
            103,
            processor_pos,
            "def tick():\n    data = disk.read(9)\n    if data == b'ore':\n        display.print('ore')\n    disk.write(9, b'ore')\n",
        )]);

        let _ = session.tick_world();
        let first_snapshot = session.snapshot_script_records();
        let persisted = first_snapshot
            .iter()
            .find(|record| record.pos == processor_pos)
            .expect("persisted processor snapshot");
        assert_eq!(
            persisted.disk_pages,
            vec![cosmos_storage::ScriptDiskPageRecord {
                addr: 9,
                data: b"ore".to_vec(),
            }]
        );
        assert!(!session.drain_packets().iter().any(|packet| {
            matches!(
                packet,
                ServerPacket::ScriptOutput { pos, text } if *pos == processor_pos && text == "ore"
            )
        }));

        let _ = session.tick_world();
        let packets = session.drain_packets();
        assert!(packets.iter().any(|packet| {
            matches!(
                packet,
                ServerPacket::ScriptOutput { pos, text } if *pos == processor_pos && text == "ore"
            )
        }));
    }

    #[test]
    fn apply_probe_rejects_vacuum_voxel_target() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let origin = session.player_position();
        let hit = offset(origin, 0, 1, -1);
        let _ = session
            .world_mut()
            .set_voxel_lazy(hit, cosmos_core::voxel::Voxel::VACUUM);
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit,
                place: offset(hit, 0, 0, 1),
                face: Direction::PosZ,
                material: 32,
            }),
        });
        assert!(
            session.target().is_none(),
            "stale probe hitting a now-vacuum voxel must clear target instead of showing Vacuum"
        );
    }

    #[test]
    fn chasing_creatures_never_lift_player_into_space_or_fly_when_walking() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let start_pos = session.player_position();
        let mut body = crate::player::PlayerBody::spawn_on_surface(
            session.world().voxels(),
            session.materials(),
            start_pos,
        );
        let settled_y = body.voxel().y;

        for _ in 0..80 {
            let _ = session.tick_world();
            body.step(
                session.world().voxels(),
                session.materials(),
                crate::player::MoveIntent::default(),
                0.05,
            );
            session.set_player_voxel(body.voxel());
            let player_pos = session.player_position();
            for creature in session.creatures.values() {
                let cpos = creature.actor.pose.position;
                assert!(
                    !(cpos.x == player_pos.x
                        && cpos.z == player_pos.z
                        && (cpos.y == player_pos.y || cpos.y == player_pos.y + 1)),
                    "creature {cpos:?} overlapped player body {player_pos:?}"
                );
            }
            assert!(
                (player_pos.y - settled_y).abs() <= 4,
                "player drifted vertically from y={settled_y} to y={}",
                player_pos.y
            );
        }
    }

    #[test]
    fn every_solid_and_liquid_material_has_an_item_definition() {
        let material_registry = materials();
        let item_registry = items();
        for (id, name, props) in material_registry.iter() {
            if matches!(
                props.phase_at_293k,
                cosmos_core::material::Phase::Solid | cosmos_core::material::Phase::Liquid
            ) {
                assert!(
                    item_registry.item_for_material(id).is_some(),
                    "material {id} ({name}) is {:?} and must have a matching item in assets/items.toml",
                    props.phase_at_293k
                );
            }
        }
    }

    #[test]
    fn breaking_every_surface_material_succeeds_without_panicking() {
        let (_, mut session) = survival_session();
        let origin = session.player_position();
        let target_pos = offset(origin, 1, 1, 0);
        let place_pos = offset(origin, 1, 2, 0);
        let mat_reg = materials();
        for name in [
            "leaves",
            "grass",
            "sand",
            "gravel",
            "clay",
            "farmland",
            "ice",
            "snow",
            "glass",
            "ash",
            "coal",
            "copper_ore",
            "copper",
            "steel",
            "bioluminescent_fungi",
            "lava",
            "oil",
            "acid",
        ] {
            let mat_id = mat_reg
                .id_of(name)
                .unwrap_or_else(|| panic!("missing material {name}"));
            let _ = session
                .world_mut()
                .set_voxel_lazy(target_pos, cosmos_core::voxel::Voxel::solid(mat_id));
            session.apply_probe(InteractionProbeResult {
                hit: Some(InteractionTarget {
                    hit: target_pos,
                    place: place_pos,
                    face: Direction::PosY,
                    material: mat_id,
                }),
            });
            let has_free_slot = session.inventory.slots().iter().any(|s| s.stack.is_none());
            let before = session.available_count(mat_id);
            assert!(session.break_target(), "failed to break material {name}");
            assert_eq!(
                session.world().voxels().get_voxel(target_pos).material,
                0,
                "broken voxel for {name} should be cleared"
            );
            if has_free_slot || before > 0 {
                assert!(
                    session.available_count(mat_id) > before,
                    "breaking {name} should add its item to inventory when space is available"
                );
            }
        }
    }

    #[test]
    fn survival_temperature_samples_voxel_field_drifts_and_recovers() {
        let (_, mut session) = survival_session();
        let pos = session.player_position();
        let head = WorldPos {
            x: pos.x,
            y: pos.y + 1,
            z: pos.z,
        };
        let air_id = session.materials.id_of("air").expect("air material");

        // Place breathable freezing air (240 K) directly around the player and verify
        // environment_temperature_kelvin reads the real voxel temperature rather than ground ID.
        let cold_air = cosmos_core::voxel::Voxel::new(0, air_id, 255, 240.0, 101_325.0);
        let _ = session.world_mut().set_voxel_lazy(pos, cold_air);
        let _ = session.world_mut().set_voxel_lazy(head, cold_air);
        assert!(
            (session.environment_temperature_kelvin() - 240.0).abs() < 0.5,
            "ambient temperature must reflect actual voxel temperature"
        );
        assert!((session.body_temperature_kelvin() - super::CORE_TEMP_NORM_K).abs() < 1e-3);

        // Step 200 ticks (10 seconds) in cold air: core temperature must cool noticeably,
        // and stepping further into hypothermia must drain health.
        for _ in 0..200 {
            let _ = session.world_mut().set_voxel_lazy(pos, cold_air);
            let _ = session.world_mut().set_voxel_lazy(head, cold_air);
            session.tick_world();
        }
        let chilled_temp = session.body_temperature_kelvin();
        assert!(
            chilled_temp < 308.0,
            "10 s in 240 K air must cool core below 308 K safe band, got {chilled_temp} K"
        );
        assert!(
            session.player_stats().health < 100.0,
            "hypothermia below 308 K must apply thermal damage"
        );

        // Returning to temperate breathable air (293 K) warms core temperature back toward 310.15 K.
        let warm_air = cosmos_core::voxel::Voxel::new(0, air_id, 255, 293.0, 101_325.0);
        for _ in 0..100 {
            let _ = session.world_mut().set_voxel_lazy(pos, warm_air);
            let _ = session.world_mut().set_voxel_lazy(head, warm_air);
            session.tick_world();
        }
        assert!(
            session.body_temperature_kelvin() > chilled_temp,
            "warm ambient air must recover core temperature"
        );

        // SI persistence round-trip preserves exact kelvin core temperature without 0..=100 truncation.
        let saved_temp = session.body_temperature_kelvin();
        let record = session.snapshot_player_record();
        assert!((record.stats.body_temperature_k - saved_temp).abs() < 1e-3);
        let (_, mut restored) = survival_session();
        restored.restore_player_record(record);
        assert!((restored.body_temperature_kelvin() - saved_temp).abs() < 1e-3);
    }

    #[test]
    fn creative_mode_does_not_freeze_or_drain_survival_stats() {
        let reg = registry();
        let active_planet = reg.get_by_name("start").expect("start planet").clone();
        let mut game_world = world(&reg);
        game_world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            game_world,
            active_planet,
            GameMode::Creative,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let pos = session.player_position();
        let air_id = session.materials.id_of("air").expect("air material");
        let cold_air = cosmos_core::voxel::Voxel::new(0, air_id, 255, 200.0, 101_325.0);
        let _ = session.world_mut().set_voxel_lazy(pos, cold_air);
        for _ in 0..40 {
            session.tick_world();
        }
        assert!((session.body_temperature_kelvin() - super::CORE_TEMP_NORM_K).abs() < 1e-3);
        assert!((session.player_stats().health - 100.0).abs() < 1e-3);

        // Placing blocks in Creative mode must not consume inventory stacks.
        let selected_before = session
            .selected_item()
            .expect("creative starter quickbar has selected block");
        let place_pos = WorldPos {
            x: pos.x + 1,
            y: pos.y + 1,
            z: pos.z,
        };
        let _ = session.world_mut().set_voxel_lazy(
            place_pos,
            cosmos_core::voxel::Voxel::new(0, air_id, 255, 293.15, 101_325.0),
        );
        assert!(session.place_materials(&[(place_pos, session.selected_material())]));
        assert_eq!(
            session.selected_item().map(|s| s.count),
            Some(selected_before.count),
            "Creative placement must not decrement inventory count"
        );
    }

    #[test]
    fn placed_water_flows_downward_and_spreads_laterally_in_atmosphere() {
        let reg = registry();
        let active_planet = reg.get_by_name("start").expect("start planet").clone();
        let mut game_world = world(&reg);
        game_world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            game_world,
            active_planet,
            GameMode::Creative,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let water_id = session.materials.id_of("water").expect("water material");
        let stone_id = session.materials.id_of("stone").expect("stone material");
        let air_id = session.materials.id_of("air").expect("air material");

        let origin = session.player_position();
        let base_y = origin.y + 4;
        // Build a flat stone platform with ambient air above so water has space to fall & spread.
        for dz in -3..=3 {
            for dx in -3..=3 {
                let floor_pos = WorldPos {
                    x: origin.x + dx,
                    y: base_y,
                    z: origin.z + dz,
                };
                let _ = session
                    .world_mut()
                    .set_voxel_lazy(floor_pos, cosmos_core::voxel::Voxel::solid(stone_id));
                for dy in 1..=5 {
                    let air_pos = WorldPos {
                        x: origin.x + dx,
                        y: base_y + dy,
                        z: origin.z + dz,
                    };
                    let _ = session.world_mut().set_voxel_lazy(
                        air_pos,
                        cosmos_core::voxel::Voxel::new(0, air_id, u8::MAX, 293.15, 101_325.0),
                    );
                }
            }
        }

        // Place a 2-voxel water column above the platform using the player placement path.
        let top = WorldPos {
            x: origin.x,
            y: base_y + 3,
            z: origin.z,
        };
        let mid = WorldPos {
            x: origin.x,
            y: base_y + 2,
            z: origin.z,
        };
        assert!(session.place_materials(&[(mid, water_id), (top, water_id)]));
        let placed_top = session.world().voxels().get_voxel(top);
        assert_eq!(placed_top.material, 0, "water must not be stored as solid");
        assert_eq!(placed_top.fluid_type, water_id);
        assert_eq!(placed_top.fluid_level, u8::MAX);

        for _ in 0..80 {
            session.tick_world();
        }

        let top_after = session.world().voxels().get_voxel(top);
        let mid_after = session.world().voxels().get_voxel(mid);
        let floor_center = WorldPos {
            x: origin.x,
            y: base_y + 1,
            z: origin.z,
        };
        let floor_neighbor = WorldPos {
            x: origin.x + 1,
            y: base_y + 1,
            z: origin.z,
        };
        let center_after = session.world().voxels().get_voxel(floor_center);
        let side_after = session.world().voxels().get_voxel(floor_neighbor);
        assert_ne!(
            top_after.fluid_type, water_id,
            "placed water column must flow down out of mid-air (top={top_after:?}, mid={mid_after:?}, center={center_after:?}, side={side_after:?}, origin={origin:?})"
        );
        assert_eq!(center_after.fluid_type, water_id);
        assert_eq!(
            side_after.fluid_type, water_id,
            "placed water must spread horizontally across the floor"
        );
    }

    #[test]
    fn breaking_wood_activates_zero_sim_chunks_and_settled_water_sleeps() {
        let (_, mut session) = survival_session();
        let wood_id = session.materials.id_of("wood").expect("wood material");
        let stone_id = session.materials.id_of("stone").expect("stone material");
        let water_id = session.materials.id_of("water").expect("water material");
        let air_id = session.materials.id_of("air").expect("air material");

        let origin = session.player_position();
        let base_y = origin.y + 4;
        // Build a flat stone test basin in open temperate air.
        for dz in -3..=3 {
            for dx in -3..=3 {
                let floor_pos = WorldPos {
                    x: origin.x + dx,
                    y: base_y,
                    z: origin.z + dz,
                };
                let _ = session
                    .world_mut()
                    .set_voxel_lazy(floor_pos, cosmos_core::voxel::Voxel::solid(stone_id));
                let is_rim = dx.abs() == 3 || dz.abs() == 3;
                for dy in 1..=3 {
                    let pos = WorldPos {
                        x: origin.x + dx,
                        y: base_y + dy,
                        z: origin.z + dz,
                    };
                    let voxel = if is_rim && dy == 1 {
                        cosmos_core::voxel::Voxel::solid(stone_id)
                    } else {
                        cosmos_core::voxel::Voxel::new(0, air_id, 128, 293.15, 101_325.0)
                    };
                    let _ = session.world_mut().set_voxel_lazy(pos, voxel);
                }
            }
        }

        // 1. Place and break a room-temperature wood block: must activate 0 sim chunks.
        let wood_pos = WorldPos {
            x: origin.x,
            y: base_y + 1,
            z: origin.z,
        };
        let _ = session
            .world_mut()
            .set_voxel_lazy(wood_pos, cosmos_core::voxel::Voxel::solid(wood_id));
        assert!(session.remove_world_actor_or_voxel(wood_pos).is_some());
        let total_active: usize = cosmos_simulate::SimKind::iter()
            .map(|kind| session.simulation.active_chunks.len(kind))
            .sum();
        assert_eq!(
            total_active, 0,
            "breaking temperate wood in open air must not wake any simulation chunk"
        );

        // 2. Place water inside the basin: wakes Fluid only, flows, and goes back to sleep.
        let drop_pos = WorldPos {
            x: origin.x,
            y: base_y + 2,
            z: origin.z,
        };
        assert!(session.place_materials(&[(drop_pos, water_id)]));
        assert!(
            session
                .simulation
                .active_chunks
                .len(cosmos_simulate::SimKind::Fluid)
                >= 1
        );
        assert_eq!(
            session
                .simulation
                .active_chunks
                .len(cosmos_simulate::SimKind::Thermal),
            0,
            "ambient-temperature water placement must not wake Thermal simulation"
        );

        for _ in 0..160 {
            session.tick_world();
        }
        let remaining_fluid_chunks: Vec<_> = session
            .simulation
            .active_chunks
            .sorted_morton(cosmos_simulate::SimKind::Fluid);
        if !remaining_fluid_chunks.is_empty() {
            let fluid_cfg = cosmos_simulate::FluidStepConfig {
                gravity: cosmos_engine::AuthoritativeSimulation::planetary_gravity_field(
                    &session.active_planet,
                    &session.sim_config,
                ),
                world_seed: session.active_planet.seed,
                ..session.sim_config.fluid
            };
            let (probe_stats, probe_wakes) = cosmos_simulate::step_fluid_with_wakes(
                session.world.voxels_mut(),
                &remaining_fluid_chunks,
                &session.materials,
                fluid_cfg,
                999,
            );
            panic!(
                "settled water basin must sleep its active fluid chunks: remaining={remaining_fluid_chunks:?}, probe_stats={probe_stats:?}, probe_wakes={probe_wakes:?}"
            );
        }
    }

    #[test]
    fn start_spawn_is_temperate_with_starter_clothing_and_multiple_creatures() {
        let (_, mut session) = survival_session();
        let ambient_k = session.environment_temperature_kelvin();
        assert!(
            (278.0..=308.0).contains(&ambient_k),
            "starter planet spawn must be temperate, not polar, got {ambient_k} K"
        );
        assert!(
            session.equipment.total_insulation_k() >= 10.0,
            "new survival player must wear starter thermal clothing"
        );
        assert!(
            session.creature_render_snapshots().len() >= 3,
            "starting area must populate visible wildlife creatures, got {}",
            session.creature_render_snapshots().len()
        );
        // Standing at spawn for 20 seconds (400 ticks) must never cause hypothermia.
        for _ in 0..400 {
            session.tick_world();
        }
        assert!(
            session.body_temperature_kelvin() >= 309.5,
            "player at temperate starter spawn must stay warm, got {} K",
            session.body_temperature_kelvin()
        );
        assert!(!session.is_dead());
    }

    #[test]
    fn hypothermia_death_enters_animated_death_state_and_respawns_cleanly() {
        let (_, mut session) = survival_session();
        let pos = session.player_position();
        let head = WorldPos {
            x: pos.x,
            y: pos.y + 1,
            z: pos.z,
        };
        let air_id = session.materials.id_of("air").expect("air material");
        // Extreme cryo exposure (120 K) until health reaches zero.
        let cryo_air = cosmos_core::voxel::Voxel::new(0, air_id, 255, 120.0, 101_325.0);
        for _ in 0..800 {
            if session.is_dead() {
                break;
            }
            let _ = session.world_mut().set_voxel_lazy(pos, cryo_air);
            let _ = session.world_mut().set_voxel_lazy(head, cryo_air);
            session.tick_world();
        }
        let death = session
            .death_state()
            .expect("extreme hypothermia must enter DeathState instead of instant teleport");
        assert_eq!(death.cause, super::DeathCause::Hypothermia);
        assert_eq!(death.death_count, 1);

        session.advance_death_animation(0.75);
        assert!(
            session
                .death_state()
                .expect("still awaiting respawn")
                .elapsed_seconds
                >= 0.74
        );

        assert!(session.respawn_after_death());
        assert!(!session.is_dead());
        assert!(session.respawn_fade_progress() > 0.9);
        assert!((session.body_temperature_kelvin() - super::CORE_TEMP_NORM_K).abs() < 1e-3);
        assert!((session.player_stats().health - 100.0).abs() < 1e-3);
        assert!(session.take_respawn_position().is_some());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn four_block_ships_assemble_fueled_and_lift_off_under_throttle_and_boost() {
        for horizontal in [false, true] {
            let (_, mut session) = survival_session();
            let base = session.player_position();
            let pad = WorldPos {
                x: base.x + 4,
                y: base.y + 4,
                z: base.z + 4,
            };
            // Clear a generous 5x5x8 air pocket above the pad so terrain never blocks assembly.
            for dx in -2..=2 {
                for dy in 0..=8 {
                    for dz in -2..=2 {
                        let _ = session.world_mut().set_voxel_lazy(
                            WorldPos {
                                x: pad.x + dx,
                                y: pad.y + dy,
                                z: pad.z + dz,
                            },
                            cosmos_core::voxel::Voxel::VACUUM,
                        );
                    }
                }
            }
            let seat_mat = session.materials.id_of("control_seat").expect("seat");
            let thruster_mat = session.materials.id_of("thruster_block").expect("thruster");
            let tank_mat = session.materials.id_of("fuel_tank").expect("fuel_tank");
            let hull_mat = session.materials.id_of("hull_block").expect("hull");

            let seat_pos = if horizontal {
                // Horizontal 4-block ship: Hull -> Fuel Tank -> Thruster -> Control Seat.
                let _ = session.world_mut().set_voxel_lazy(
                    WorldPos {
                        x: pad.x - 1,
                        y: pad.y,
                        z: pad.z,
                    },
                    cosmos_core::voxel::Voxel::solid(hull_mat),
                );
                let _ = session
                    .world_mut()
                    .set_voxel_lazy(pad, cosmos_core::voxel::Voxel::solid(tank_mat));
                let _ = session.world_mut().set_voxel_lazy(
                    WorldPos {
                        x: pad.x + 1,
                        y: pad.y,
                        z: pad.z,
                    },
                    cosmos_core::voxel::Voxel::solid(thruster_mat),
                );
                let seat = WorldPos {
                    x: pad.x + 2,
                    y: pad.y,
                    z: pad.z,
                };
                let _ = session
                    .world_mut()
                    .set_voxel_lazy(seat, cosmos_core::voxel::Voxel::solid(seat_mat));
                seat
            } else {
                // Vertical 4-block rocket: Thruster -> Fuel Tank -> Hull -> Control Seat.
                let _ = session
                    .world_mut()
                    .set_voxel_lazy(pad, cosmos_core::voxel::Voxel::solid(thruster_mat));
                let _ = session.world_mut().set_voxel_lazy(
                    WorldPos {
                        x: pad.x,
                        y: pad.y + 1,
                        z: pad.z,
                    },
                    cosmos_core::voxel::Voxel::solid(tank_mat),
                );
                let _ = session.world_mut().set_voxel_lazy(
                    WorldPos {
                        x: pad.x,
                        y: pad.y + 2,
                        z: pad.z,
                    },
                    cosmos_core::voxel::Voxel::solid(hull_mat),
                );
                let seat = WorldPos {
                    x: pad.x,
                    y: pad.y + 3,
                    z: pad.z,
                };
                let _ = session
                    .world_mut()
                    .set_voxel_lazy(seat, cosmos_core::voxel::Voxel::solid(seat_mat));
                seat
            };

            session
                .assemble_and_board_ship(seat_pos)
                .expect("4-block ship must assemble and board cleanly");
            let initial_hud = session.pilot_hud_bundle().expect("pilot HUD active");
            assert!(
                initial_hud.view_model.telemetry.fuel_percent > 99.0,
                "assembled 4-block ship (horizontal={horizontal}) must start fully fueled, got {}%",
                initial_hud.view_model.telemetry.fuel_percent
            );

            let liftoff_input = cosmos_physics::FlightControlInput {
                heave: 1.0,
                throttle_delta: 0.85,
                boost: true,
                ..cosmos_physics::FlightControlInput::default()
            };
            for _ in 0..45 {
                let _ = session.step_active_ships(&liftoff_input, 1.0 / 30.0);
            }
            let liftoff_hud = session.pilot_hud_bundle().expect("pilot HUD active");
            assert!(
                liftoff_hud.view_model.telemetry.throttle_percent > 50.0,
                "holding Shift/Space (horizontal={horizontal}) must visibly ramp throttle, got {}%",
                liftoff_hud.view_model.telemetry.throttle_percent
            );
            assert!(
                liftoff_hud.vertical_speed_m_s > 2.0,
                "holding Shift/Space (horizontal={horizontal}) must produce positive upward liftoff, got {} m/s",
                liftoff_hud.vertical_speed_m_s
            );
        }
    }
}
