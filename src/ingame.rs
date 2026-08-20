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
use cosmos_core::item::{HOTBAR_SIZE, Inventory, ItemRegistry, ItemStack};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::recipe::{RecipeId, RecipeRegistry};
use cosmos_core::script::{ComputeChip, ScriptLanguage};
use cosmos_core::voxel::MaterialId;
use cosmos_industry::agriculture::{fertilize_crop, harvest_crop, plant_crop};
use cosmos_industry::mechanical::{set_motor_speed, set_piston_target};
use cosmos_industry::{
    AgricultureConfig, ChunkAgriData, LogisticsKind, LogisticsState, MachineRegistry, MachineState,
    MachineStatus, MechanicalKind, MechanicalState, SignalNetworkState, SignalVoxelState,
    machine_power_demand_milliwatts, power_satisfaction_milli, step_agriculture,
};
use cosmos_net::{
    ClientPacket, PlayerId, PlayerPresence, PredictedInput, PredictedState, PredictionHistory,
    ScriptId, ServerPacket, Tick,
};
use cosmos_planet::{
    GameWorld, PlanetDef, extract_stack, gather_event_for_material, insert_stack,
    place_voxel_for_player, remove_voxel_for_player, starter_inventory, starter_quickbar,
};
use cosmos_script::runtime::{
    ContainerItemSample, MechanicalSample, MechanicalSampleKind, OrbitContextSample, ThrusterSample,
};
use cosmos_script::{
    CellOffset, CreatureSensorSample, GlobalScriptBudget, SCRIPT_ACTION_RANGE, SCRIPT_SENSOR_RANGE,
    ScriptEffect, ScriptRuntime, ScriptTickContext, ScriptTickResult, ScriptValidator,
    SignalSampleKey, sensor_distance_ahead,
};
use cosmos_storage::{
    ChatRecord, CreatureNeedsRecord, CreatureRecord, MachineRecord, PlayerAchievementRecord,
    PlayerBodyPartRecord, PlayerBodyRecord, PlayerRecord, PlayerStatsRecord, ScriptDiskPageRecord,
    ScriptRecord,
};
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::actors::{
    ActorId, BodyPartState, CreatureActorState, MachineActorState, PlayerActorState,
    PlayerBodyParts, RobotActorState, RobotMode, step_actor_towards,
};
use crate::game_mode::GameMode;
use crate::interaction::{
    AchievementToastViewModel, Blueprint, BlueprintVoxel, BrushShape, BuildBrush, ChatCommand,
    ChatEntry, ChatMessageKind, ChatState, MirrorPlane,
};
use crate::scripting::{
    ScriptEditorState, ScriptMessageKind, ScriptProcessorState, compile_wasm_program,
};

pub const QUICKBAR_SIZE: usize = HOTBAR_SIZE;
pub const DEFAULT_SURVIVAL_VALUE: u16 = 100;
const MAX_BUILD_BRUSH_DIMENSION: u8 = 8;
const MAX_BLUEPRINT_DIMENSION: u16 = CHUNK_SIZE as u16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InteractionTarget {
    pub hit: WorldPos,
    pub place: WorldPos,
    pub face: Direction,
    pub material: MaterialId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetActionTrigger {
    LeftMouse,
    RightMouse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetActionPromptKind {
    Break,
    Harvest,
    Place,
    Open,
    Program,
    InstallChip,
    ToggleMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetActionPrompt {
    pub trigger: TargetActionTrigger,
    pub kind: TargetActionPromptKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurvivalMeter(u16);

impl SurvivalMeter {
    pub const MAX: u16 = DEFAULT_SURVIVAL_VALUE;

    #[must_use]
    pub const fn new(value: u16) -> Self {
        assert!(value <= Self::MAX, "survival meter exceeded maximum");
        Self(value)
    }

    #[must_use]
    pub const fn full() -> Self {
        Self(Self::MAX)
    }

    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[must_use]
    pub const fn value(self) -> u16 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurvivalStats {
    pub health: SurvivalMeter,
    pub hunger: SurvivalMeter,
    pub oxygen: SurvivalMeter,
    pub body_temperature: SurvivalMeter,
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

fn move_materialized_actor<A: WorldActor>(
    actor: &mut A,
    world: &mut GameWorld,
    pending_packets: &mut Vec<ServerPacket>,
    material: MaterialId,
    target: WorldPos,
) -> Option<WorldPos> {
    let origin = actor.pose().position;
    match step_actor_towards(actor, world, target) {
        MoveOutcome::Moved(next) => {
            let _ = world.set_voxel_lazy(origin, cosmos_core::voxel::Voxel::VACUUM);
            let _ = world.set_voxel_lazy(
                next,
                cosmos_core::voxel::Voxel {
                    material,
                    temperature: 293,
                    ..cosmos_core::voxel::Voxel::VACUUM
                },
            );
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

#[derive(Debug)]
pub struct InGameSession {
    world: GameWorld,
    active_planet: PlanetDef,
    game_mode: GameMode,
    items: ItemRegistry,
    materials: MaterialRegistry,
    machines: MachineRegistry,
    recipes: RecipeRegistry,
    crops: CropRegistry,
    player: PlayerActorState,
    next_actor_id: ActorId,
    machine_blocks: FxHashMap<WorldPos, MachineBlockState>,
    mechanical_blocks: FxHashMap<WorldPos, MechanicalState>,
    processor_thrusters: FxHashMap<WorldPos, ThrusterSample>,
    processor_orbits: FxHashMap<WorldPos, OrbitContextSample>,
    processor_radios: FxHashMap<WorldPos, FxHashMap<u8, VecDeque<Vec<u8>>>>,
    processor_disks: FxHashMap<WorldPos, FxHashMap<u64, Vec<u8>>>,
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
    pending_client_packets: Vec<ClientPacket>,
    session_mode: SessionMode,
    stats: SurvivalStats,
    scent_trail: VecDeque<WorldPos>,
    machine_panel: Option<MachinePanelState>,
    world_tick: u64,
    remote_input_tick: u64,
    remote_prediction: PredictionHistory,
    pending_remote_authoritative_ticks: VecDeque<Tick>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionMode {
    Local,
    Remote,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InteractionProbeResult {
    pub hit: Option<InteractionTarget>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MachinePanelState {
    pub pos: WorldPos,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildToolState {
    pub brush: BuildBrush,
    pub symmetry: Option<MirrorPlane>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlueprintSelection {
    pub start: WorldPos,
    pub end: WorldPos,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlueprintSelectionSnapshot {
    pub start: WorldPos,
    pub end: WorldPos,
    pub size: [u16; 3],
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachinePanelRecipeSnapshot {
    pub id: RecipeId,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachinePanelBufferEntrySnapshot {
    pub name: String,
    pub count: u16,
    pub durability_percent: Option<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachinePanelSnapshot {
    pub pos: WorldPos,
    pub machine_name: String,
    pub status: MachineStatus,
    pub recipe: Option<RecipeId>,
    pub recipes: Vec<MachinePanelRecipeSnapshot>,
    pub progress_percent: u8,
    pub power_percent: u8,
    pub temperature_kelvin: u16,
    pub input_buffer: Vec<MachinePanelBufferEntrySnapshot>,
    pub output_buffer: Vec<MachinePanelBufferEntrySnapshot>,
    pub selected_item_name: String,
    pub can_insert_selected: bool,
    pub can_extract_output: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetSignalSnapshot {
    pub channel: u8,
    pub strength: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetMachineDiagnosticsSnapshot {
    pub status: MachineStatus,
    pub recipe_name: String,
    pub progress_percent: u8,
    pub power_percent: u8,
    pub power_supply_milliwatts: u32,
    pub power_demand_milliwatts: u32,
    pub temperature_kelvin: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetLogisticsDiagnosticsSnapshot {
    pub kind_name: &'static str,
    pub direction: Option<Direction>,
    pub speed_tenths: Option<u16>,
    pub filter_name: Option<String>,
    pub capacity: Option<u16>,
    pub stored_items: Option<u16>,
    pub powered: bool,
    pub fluid_only: Option<bool>,
    pub rate_tenths: Option<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetDiagnosticsSnapshot {
    pub pos: WorldPos,
    pub signal: Option<TargetSignalSnapshot>,
    pub machine: Option<TargetMachineDiagnosticsSnapshot>,
    pub logistics: Option<TargetLogisticsDiagnosticsSnapshot>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DebugOverlaySnapshot {
    pub player_position: WorldPos,
    pub biome_name: String,
    pub light_level: f32,
    pub temperature_kelvin: f32,
    pub entity_count: usize,
}

impl InGameSession {
    #[must_use]
    pub fn new(
        world: GameWorld,
        active_planet: PlanetDef,
        game_mode: GameMode,
        items: ItemRegistry,
        materials: MaterialRegistry,
        machines: MachineRegistry,
        recipes: RecipeRegistry,
        achievements: AchievementRegistry,
    ) -> Self {
        let quickbar = starter_quickbar();
        let mut inventory = starter_inventory(&items, &materials, &active_planet);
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
        let crops = cosmos_compiled_assets::crops();
        let script_validator = ScriptValidator::new().expect("create local script validator");
        let script_runtime = ScriptRuntime::new(script_validator.engine().clone());
        let mut session = Self {
            world,
            active_planet,
            game_mode,
            items,
            materials,
            machines,
            recipes,
            crops,
            player: PlayerActorState::new(spawn),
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
            pending_client_packets: Vec::new(),
            session_mode: SessionMode::Local,
            stats: Self::initial_stats(game_mode),
            scent_trail: VecDeque::new(),
            machine_panel: None,
            world_tick: crate::world_time::NEW_WORLD_TICK,
            remote_input_tick: 0,
            remote_prediction: PredictionHistory::new(),
            pending_remote_authoritative_ticks: VecDeque::new(),
        };
        session.record_player_scent(spawn);
        session.bootstrap_creatures();
        if session.creatures.is_empty() {
            session.seed_starting_fauna();
        }
        assert!(
            !session.creatures.is_empty(),
            "in-game session failed to spawn any starting fauna on planet {}",
            session.active_planet.name
        );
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
    pub fn world(&self) -> &GameWorld {
        &self.world
    }

    #[must_use]
    pub fn world_mut(&mut self) -> &mut GameWorld {
        &mut self.world
    }

    #[must_use]
    pub fn active_planet(&self) -> &PlanetDef {
        &self.active_planet
    }

    #[must_use]
    pub fn game_mode(&self) -> GameMode {
        self.game_mode
    }

    pub fn set_game_mode(&mut self, game_mode: GameMode) {
        self.game_mode = game_mode;
        self.stats = Self::initial_stats(game_mode);
    }

    #[must_use]
    pub fn materials(&self) -> &MaterialRegistry {
        &self.materials
    }

    #[must_use]
    pub fn items(&self) -> &ItemRegistry {
        &self.items
    }

    #[must_use]
    pub fn quickbar(&self) -> &[usize; QUICKBAR_SIZE] {
        &self.quickbar
    }

    #[must_use]
    pub fn selected_slot(&self) -> usize {
        self.quickbar_index
    }

    #[must_use]
    pub fn selected_material(&self) -> MaterialId {
        self.selected_item()
            .and_then(|stack| self.items.material_of(stack.item))
            .unwrap_or(0)
    }

    #[must_use]
    pub fn selected_item(&self) -> Option<ItemStack> {
        let slot = self.quickbar[self.quickbar_index];
        self.inventory
            .slots()
            .get(slot)
            .and_then(|entry| entry.stack)
    }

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

    #[must_use]
    pub fn selected_item_stack_count(&self) -> u16 {
        self.selected_item().map(|stack| stack.count).unwrap_or(0)
    }

    #[must_use]
    pub fn script_editor(&self) -> Option<&ScriptEditorState> {
        self.script_editor.as_ref()
    }

    #[must_use]
    pub fn script_editor_mut(&mut self) -> Option<&mut ScriptEditorState> {
        self.script_editor.as_mut()
    }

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

    #[must_use]
    pub fn inventory(&self) -> &Inventory {
        &self.inventory
    }

    #[must_use]
    pub fn machine_panel(&self) -> Option<MachinePanelState> {
        self.machine_panel
    }

    pub fn close_machine_panel(&mut self) {
        self.machine_panel = None;
    }

    pub fn open_machine_panel(&mut self, pos: WorldPos) -> bool {
        let world_material = self.world.get_voxel_lazy(pos).material;
        if self.machines.get_by_material(world_material).is_none() {
            return false;
        }
        if !self.machine_blocks.contains_key(&pos) {
            let state = self.default_machine_state(pos, world_material);
            self.machine_blocks.insert(pos, state);
        }
        self.machine_panel = Some(MachinePanelState { pos });
        true
    }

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
        let machine_def = self
            .machines
            .get_by_material(machine.actor.material)
            .expect("open machine panel must point to a known machine material");
        let machine_name = self
            .materials
            .name_of(machine.actor.material)
            .unwrap_or_else(|| panic!("missing machine material name {}", machine.actor.material))
            .to_owned();
        let recipes = self
            .recipes
            .for_machine_material(machine.actor.material)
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
        Some(MachinePanelSnapshot {
            pos: panel.pos,
            machine_name,
            status: machine.state.status(),
            recipe: machine.state.recipe,
            recipes,
            progress_percent: (machine.state.progress_fraction(&self.recipes) * 100.0)
                .round()
                .clamp(0.0, 100.0) as u8,
            power_percent: (power_satisfaction_milli(machine.state.powered) / 10) as u8,
            temperature_kelvin: machine.state.temperature,
            input_buffer,
            output_buffer,
            selected_item_name: self.selected_item_name().to_owned(),
            can_insert_selected: self.selected_item().is_some_and(|selected| {
                matches!(
                    self.items[selected.item].kind,
                    cosmos_core::item::ItemKind::Fuel { .. }
                ) || machine.state.input_buffer.len() < usize::from(machine_def.max_input_slots)
            }),
            can_extract_output: !machine.state.output_buffer.is_empty(),
        })
    }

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
            let power_percent = (power_satisfaction_milli(machine.state.powered) / 10) as u8;
            let power_supply_milliwatts = power_demand_milliwatts * u32::from(power_percent) / 100;
            TargetMachineDiagnosticsSnapshot {
                status: machine.state.status(),
                recipe_name: machine
                    .state
                    .recipe_name(&self.recipes)
                    .unwrap_or_default()
                    .to_owned(),
                progress_percent: (machine.state.progress_fraction(&self.recipes) * 100.0)
                    .round()
                    .clamp(0.0, 100.0) as u8,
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
                        Some((speed * 10.0).round().clamp(0.0, u16::MAX as f32) as u16)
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
                        Some((rate * 10.0).round().clamp(0.0, u16::MAX as f32) as u16)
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

    pub fn insert_selected_into_machine_panel(&mut self) -> bool {
        let Some(panel) = self.machine_panel else {
            return false;
        };
        self.insert_selected_into_machine(panel.pos)
    }

    pub fn extract_from_machine_panel(&mut self) -> bool {
        let Some(panel) = self.machine_panel else {
            return false;
        };
        self.extract_from_machine(panel.pos)
    }

    /// Whether this session's world is owned by a remote server.
    #[must_use]
    pub fn is_remote(&self) -> bool {
        self.session_mode == SessionMode::Remote
    }

    /// Place the player at `position`, for the client-side body to drive.
    ///
    /// The body integrates a continuous position; gameplay works in whole
    /// voxels, so once a frame the body reports which voxel it now occupies and
    /// the actor pose follows. Local sessions only: a remote session's position
    /// is the server's to decide, and goes through the prediction path instead.
    pub fn set_player_voxel(&mut self, position: WorldPos) {
        assert!(
            !self.is_remote(),
            "remote player position is server-authoritative"
        );
        if self.player.pose.position == position {
            return;
        }
        self.player.pose.position = position;
        self.record_player_scent(position);
    }

    pub fn player_position(&self) -> WorldPos {
        self.player.pose().position
    }

    pub fn teleport_player_to(&mut self, position: WorldPos) {
        let pose = self.player.pose();
        self.player.set_pose(ActorPose { position, ..pose });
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

    #[must_use]
    pub fn player_body_parts(&self) -> crate::actors::PlayerBodyParts {
        self.player.body
    }

    #[must_use]
    pub fn world_tick(&self) -> u64 {
        self.world_tick
    }

    pub fn set_world_tick(&mut self, ticks: u64) {
        self.world_tick = ticks;
        self.remote_input_tick = self.remote_input_tick.max(ticks);
    }

    pub fn finalize_remote_frame(&self) {
        assert!(
            self.pending_remote_authoritative_ticks.is_empty(),
            "unmatched remote authoritative ticks remained after frame processing"
        );
    }

    #[must_use]
    pub fn snapshot_player_record(&self) -> PlayerRecord {
        let (unlocked, progress) = self.progress.snapshot();
        PlayerRecord {
            position: self.player_position(),
            inventory: self.inventory.clone(),
            selected_slot: self.quickbar_index,
            stats: PlayerStatsRecord {
                health: self.stats.health.value(),
                hunger: self.stats.hunger.value(),
                oxygen: self.stats.oxygen.value(),
                body_temperature: self.stats.body_temperature.value(),
                radiation: self.stats.radiation.value(),
            },
            body: player_body_record(self.player.body),
            achievements: PlayerAchievementRecord { unlocked, progress },
        }
    }

    #[must_use]
    pub fn snapshot_placed_voxels(&self) -> Vec<WorldPos> {
        let mut positions = self.placed_voxels.iter().copied().collect::<Vec<_>>();
        positions.sort_unstable_by_key(|pos| (pos.x, pos.y, pos.z));
        positions
    }

    pub fn restore_player_record(&mut self, record: PlayerRecord) {
        let pose = self.player.pose();
        self.player.set_pose(ActorPose {
            position: record.position,
            ..pose
        });
        self.inventory = record.inventory;
        assert!(
            record.selected_slot < QUICKBAR_SIZE,
            "saved quickbar index {} exceeds {} slots",
            record.selected_slot,
            QUICKBAR_SIZE
        );
        self.quickbar_index = record.selected_slot;
        self.stats = SurvivalStats {
            health: SurvivalMeter::new(record.stats.health),
            hunger: SurvivalMeter::new(record.stats.hunger),
            oxygen: SurvivalMeter::new(record.stats.oxygen),
            body_temperature: SurvivalMeter::new(record.stats.body_temperature),
            radiation: SurvivalMeter::new(record.stats.radiation),
        };
        self.player.body = restore_player_body(record.body);
        self.progress = PlayerAchievements::from_snapshot(
            record.achievements.unlocked,
            record.achievements.progress,
        );
        self.record_player_scent(record.position);
    }

    pub fn restore_placed_voxels(&mut self, positions: &[WorldPos]) {
        self.placed_voxels = positions.iter().copied().collect();
    }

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
                cosmos_core::voxel::Voxel {
                    material: record.material,
                    temperature: 293,
                    ..cosmos_core::voxel::Voxel::VACUUM
                },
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

    pub fn restore_chat_records(&mut self, records: &[ChatRecord]) {
        self.chat = ChatState::new();
        for record in records {
            self.chat.push(ChatEntry {
                sender: record.sender.clone(),
                content: record.content.clone(),
                kind: ChatMessageKind::Player,
            });
        }
    }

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
                compiled_cache: processor.processor.compiled_cache.clone(),
                disk_pages: self.serialized_disk_pages(processor.processor.pos),
                running: processor.processor.running,
            })
            .collect()
    }

    pub fn restore_script_records(&mut self, records: &[ScriptRecord]) {
        self.processor_blocks.clear();
        self.processor_radios.clear();
        self.processor_disks.clear();
        let processor_material = self.processor_material();
        for record in records {
            let replaced = self.world.set_voxel_lazy(
                record.pos,
                cosmos_core::voxel::Voxel {
                    material: processor_material,
                    temperature: 293,
                    ..cosmos_core::voxel::Voxel::VACUUM
                },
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
            state.processor.compiled_cache = record.compiled_cache.clone();
            state.processor.running = record.running;
            self.next_script_id = self.next_script_id.max(record.id + 1);
            self.machine_blocks
                .insert(record.pos, state.machine.clone());
            let cache = state.processor.compiled_cache.as_deref();
            let compiled_cache = self
                .script_runtime
                .validate_and_upsert_with_cache(
                    &self.script_validator,
                    state.processor.as_instance(),
                    cache,
                )
                .unwrap_or_else(|error| {
                    panic!("restore processor runtime at {:?}: {error}", record.pos)
                });
            state.processor.compiled_cache = compiled_cache;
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
                    .map(|page| (page.addr, page.data.clone()))
                    .collect(),
            );
            self.processor_blocks.insert(record.pos, state);
        }
    }

    #[must_use]
    pub fn target(&self) -> Option<InteractionTarget> {
        self.target
    }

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

    #[must_use]
    pub fn build_tool_state(&self) -> BuildToolState {
        self.build_tool
    }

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

    #[must_use]
    pub fn active_blueprint(&self) -> Option<&Blueprint> {
        self.active_blueprint.as_ref()
    }

    #[must_use]
    pub fn blueprint_name(&self) -> &str {
        &self.blueprint_name
    }

    pub fn blueprint_name_mut(&mut self) -> &mut String {
        &mut self.blueprint_name
    }

    pub fn apply_probe(&mut self, probe: InteractionProbeResult) {
        self.target = probe.hit.and_then(|mut target| {
            target.material = self.world.get_voxel_lazy(target.hit).material;
            if can_see_target(&self.player, &self.world, target.hit).visible
                && can_interact_with(&self.player, target.hit)
            {
                Some(target)
            } else {
                None
            }
        });
    }

    #[must_use]
    pub fn chat(&self) -> &ChatState {
        &self.chat
    }

    #[must_use]
    pub fn chat_mut(&mut self) -> &mut ChatState {
        &mut self.chat
    }

    pub fn open_chat(&mut self) {
        self.chat.open();
    }

    pub fn close_chat(&mut self) {
        self.chat.close();
    }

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

    pub fn submit_chat(&mut self, sender: &str) -> bool {
        let Some(command) = self.chat.take_submission() else {
            return false;
        };
        match command {
            ChatCommand::Say { content } => match self.session_mode {
                SessionMode::Local => {
                    self.chat.push(ChatEntry {
                        sender: sender.to_owned(),
                        content: content.clone(),
                        kind: ChatMessageKind::Player,
                    });
                    self.pending_packets
                        .push(ServerPacket::chat_broadcast(sender, content));
                }
                SessionMode::Remote => {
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

    pub fn push_system_message(&mut self, content: impl Into<String>) {
        self.chat.push(ChatEntry {
            sender: "system".into(),
            content: content.into(),
            kind: ChatMessageKind::System,
        });
    }

    #[must_use]
    pub fn progress(&self) -> &PlayerAchievements {
        &self.progress
    }

    #[must_use]
    pub fn achievements(&self) -> &AchievementRegistry {
        &self.achievements
    }

    #[must_use]
    pub fn stats(&self) -> SurvivalStats {
        self.stats
    }

    pub fn environment_temperature_kelvin(&mut self) -> f32 {
        self.approximate_temperature(self.player_position())
    }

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

    pub fn select_slot(&mut self, slot: usize) {
        assert!(slot < QUICKBAR_SIZE, "quickbar slot out of range");
        self.quickbar_index = slot;
    }

    pub fn set_build_brush(&mut self, brush: BuildBrush) {
        self.build_tool.set_brush(brush);
    }

    pub fn set_build_brush_shape(&mut self, shape: BrushShape) {
        let mut brush = self.build_tool.brush;
        brush.shape = shape;
        self.build_tool.set_brush(brush);
    }

    pub fn set_build_symmetry(&mut self, symmetry: Option<MirrorPlane>) {
        self.build_tool.symmetry = symmetry;
    }

    pub fn start_blueprint_selection(&mut self, pos: WorldPos) {
        self.blueprint_selection = Some(BlueprintSelection {
            start: pos,
            end: pos,
        });
    }

    pub fn finish_blueprint_selection(&mut self, pos: WorldPos) {
        let Some(selection) = self.blueprint_selection.as_mut() else {
            self.start_blueprint_selection(pos);
            return;
        };
        selection.end = pos;
    }

    pub fn clear_blueprint_selection(&mut self) {
        self.blueprint_selection = None;
    }

    pub fn capture_blueprint_selection(&mut self) -> bool {
        let Some(selection) = self.blueprint_selection else {
            return false;
        };
        let size = blueprint_selection_size(selection);
        assert!(
            size.into_iter()
                .all(|extent| extent <= MAX_BLUEPRINT_DIMENSION),
            "blueprint selection exceeds supported {}x{}x{} volume",
            MAX_BLUEPRINT_DIMENSION,
            MAX_BLUEPRINT_DIMENSION,
            MAX_BLUEPRINT_DIMENSION
        );
        self.active_blueprint = Some(self.capture_blueprint(selection));
        true
    }

    pub fn set_active_blueprint(&mut self, blueprint: Blueprint) {
        self.active_blueprint = Some(blueprint);
    }

    pub fn stamp_active_blueprint(&mut self) -> bool {
        let Some(target) = self.target else {
            return false;
        };
        let Some(blueprint) = self.active_blueprint.clone() else {
            return false;
        };
        self.place_blueprint(target.place, &blueprint)
    }

    pub fn cycle_slot(&mut self, delta: i32) {
        let size = i32::try_from(QUICKBAR_SIZE).expect("quickbar size overflowed i32");
        let next = (self.quickbar_index as i32 + delta).rem_euclid(size);
        self.quickbar_index = usize::try_from(next).expect("next quickbar index overflowed usize");
    }

    #[must_use]
    pub fn available_count(&self, material: MaterialId) -> u16 {
        self.inventory.count_material(&self.items, material)
    }

    #[must_use]
    pub fn creature_count(&self) -> usize {
        self.creatures.len()
    }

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

    pub fn move_player(&mut self, direction: Direction) -> bool {
        let remote_tick = if self.session_mode == SessionMode::Remote {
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

    pub fn break_target(&mut self) -> bool {
        let Some(target) = self.target else {
            return false;
        };
        if self.session_mode == SessionMode::Remote {
            let mut queued = false;
            for pos in self.build_target_positions(target.hit, target.face) {
                if !can_interact_with(&self.player, pos) {
                    continue;
                }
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
            let Some(material) = self.remove_world_actor_or_voxel(pos) else {
                continue;
            };
            self.close_machine_panel_at(pos);
            self.machine_blocks.remove(&pos);
            self.mechanical_blocks.remove(&pos);
            let item = self
                .items
                .item_for_material(material)
                .unwrap_or_else(|| panic!("missing item for material {material}"));
            insert_stack(
                &mut self.inventory,
                &self.items,
                ItemStack {
                    item,
                    count: 1,
                    durability: self.items[item].default_durability(),
                },
            );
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

    pub fn place_selected(&mut self) -> bool {
        let Some(target) = self.target else {
            return false;
        };
        let material = self.selected_material();
        if material == 0 {
            return false;
        }
        if self.session_mode == SessionMode::Remote {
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

    pub fn interact_target(&mut self) -> bool {
        let Some(target) = self.target else {
            return false;
        };
        if !can_interact_with(&self.player, target.hit) {
            return false;
        }
        if self.session_mode == SessionMode::Remote {
            if target.material == self.processor_material() {
                if self.selected_chip().is_some() {
                    return false;
                }
                return self.open_processor_editor(target.hit);
            }
            if self.machines.get_by_material(target.material).is_some() {
                return self.open_machine_panel(target.hit);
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
        if self.machines.get_by_material(target.material).is_some() {
            return self.open_machine_panel(target.hit);
        }
        self.place_selected()
    }

    pub fn tick_world(&mut self) -> bool {
        if self.session_mode == SessionMode::Remote {
            return false;
        }
        self.world_tick = self.world_tick.wrapping_add(1);
        self.maintain_creature_population();
        let creature_changed = self.tick_creatures();
        self.tick_robots();
        self.tick_scripts();
        self.tick_agriculture();
        let positions = self.machine_blocks.keys().copied().collect::<Vec<_>>();
        let mut smelted_iron = 0u64;
        for pos in positions {
            let Some(machine) = self.machine_blocks.get_mut(&pos) else {
                continue;
            };
            let result = machine.state.tick(&self.recipes, &self.items);
            if result.produced_outputs
                && machine
                    .state
                    .output_buffer
                    .iter()
                    .any(|stack| self.items.material_of(stack.item) == Some(3))
            {
                smelted_iron += 1;
            }
        }
        if smelted_iron > 0 {
            self.apply_event("smelt_ingot", smelted_iron);
        }
        creature_changed || !self.pending_packets.is_empty()
    }

    #[must_use]
    pub fn queued_toasts(&self) -> Vec<AchievementToastViewModel> {
        self.toasts.iter().cloned().collect()
    }

    pub fn drain_toasts(&mut self) -> Vec<AchievementToastViewModel> {
        self.toasts.drain(..).collect()
    }

    pub fn drain_packets(&mut self) -> Vec<ServerPacket> {
        std::mem::take(&mut self.pending_packets)
    }

    fn clear_remote_block_state(&mut self, pos: WorldPos) {
        self.close_machine_panel_at(pos);
        self.machine_blocks.remove(&pos);
        self.mechanical_blocks.remove(&pos);
        self.logistics_blocks.remove(&pos);
    }

    fn apply_remote_voxel_change(&mut self, pos: WorldPos, material: MaterialId) {
        let previous = self.world.get_voxel_lazy(pos);
        let processor_material = self.processor_material();
        if previous.material == processor_material && material != processor_material {
            self.remove_processor_block(pos);
        } else if previous.material != material {
            self.clear_remote_block_state(pos);
        }
        let voxel = if material == 0 {
            cosmos_core::voxel::Voxel::VACUUM
        } else {
            cosmos_core::voxel::Voxel {
                material,
                temperature: previous.temperature.max(293),
                pressure: previous.pressure,
                fluid_type: previous.fluid_type,
                fluid_level: previous.fluid_level,
            }
        };
        let _ = self.world.set_voxel_lazy(pos, voxel);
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
            cosmos_core::voxel::Voxel {
                material: spawn.material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
                cosmos_core::voxel::Voxel {
                    material: creature.actor.material,
                    temperature: 293,
                    ..cosmos_core::voxel::Voxel::VACUUM
                },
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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
        state.processor.editor_buffer = script.editor_buffer.clone();
        state.processor.wasm_bytes = match &script.program {
            cosmos_core::script::ScriptProgram::Python(_) => None,
            cosmos_core::script::ScriptProgram::Wasm(component) => {
                Some(component.component_bytes.clone())
            }
        };
        state.processor.compiled_cache = None;
        state.processor.running = script.running;
        self.machine_blocks
            .insert(script.pos, state.machine.clone());
        let _ = self.processor_radios.entry(script.pos).or_default();
        let _ = self.processor_disks.entry(script.pos).or_default();
        if let Some(editor) = &mut self.script_editor
            && editor.pos == script.pos
        {
            editor.language = state.processor.language;
            editor.editor_buffer = state.processor.editor_buffer.clone();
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
            ServerPacket::PlayerRoster { players } => {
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
            ServerPacket::PlayerJoined { player } => {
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
            ServerPacket::PlayerLeft { player } => {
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
                if let Some(processor) = self.processor_blocks.get_mut(pos) {
                    processor.processor.running = false;
                }
                if let Some(editor) = &mut self.script_editor
                    && editor.pos == *pos
                {
                    editor.running = false;
                    editor.push_terminal(ScriptMessageKind::RuntimeError, error.clone());
                }
            }
            ServerPacket::AchievementUnlock { achievement_id } => {
                self.apply_remote_achievement_unlock(achievement_id);
            }
            ServerPacket::ScriptData { script } => self.apply_remote_script_data(script),
            ServerPacket::Ack { tick } => {
                self.pending_remote_authoritative_ticks.push_back(*tick);
            }
            ServerPacket::EntityUpdate { player, position } => {
                if self.session_mode == SessionMode::Remote
                    && self.remote_player_id == Some(*player)
                {
                    let authoritative_position = WorldPos {
                        x: position.x.round() as i64,
                        y: position.y.round() as i64,
                        z: position.z.round() as i64,
                    };
                    if let Some(tick) = self.pending_remote_authoritative_ticks.pop_front() {
                        self.reconcile_remote_player_position(tick, authoritative_position);
                    } else {
                        self.teleport_player_to(authoritative_position);
                    }
                }
            }
            ServerPacket::Welcome { .. }
            | ServerPacket::AuthChallenge { .. }
            | ServerPacket::Pong { .. }
            | ServerPacket::VoiceFrame { .. } => {}
        }
    }

    #[must_use]
    pub fn player_roster(&self) -> Vec<PlayerPresence> {
        self.player_roster.values().cloned().collect()
    }

    pub fn close_script_editor(&mut self) {
        self.script_editor = None;
    }

    pub fn script_editor_append(&mut self, text: &str) {
        let Some(editor) = &mut self.script_editor else {
            return;
        };
        editor.editor_buffer.push_str(text);
    }

    pub fn script_editor_backspace(&mut self) {
        let Some(editor) = &mut self.script_editor else {
            return;
        };
        let _ = editor.editor_buffer.pop();
    }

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
            editor.editor_buffer = Self::default_processor_source(language).to_owned();
        }
        editor.push_terminal(
            ScriptMessageKind::Info,
            format!("switched runtime target to {}", language.as_str()),
        );
    }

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
        if self.session_mode == SessionMode::Remote {
            self.ensure_processor_block(editor.pos);
            let processor = self
                .processor_blocks
                .get_mut(&editor.pos)
                .unwrap_or_else(|| panic!("missing processor block state at {:?}", editor.pos));
            processor.processor.language = editor.language;
            processor.processor.editor_buffer = editor.editor_buffer.clone();
            processor.processor.wasm_bytes = wasm.clone();
            processor.processor.compiled_cache = None;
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
        processor.processor.editor_buffer = editor.editor_buffer.clone();
        processor.processor.wasm_bytes = wasm;
        processor.processor.compiled_cache = None;
        processor.processor.running = false;
        let compiled_cache = match self.script_runtime.validate_and_upsert_with_cache(
            &self.script_validator,
            processor.processor.as_instance(),
            None,
        ) {
            Ok(compiled_cache) => compiled_cache,
            Err(error) => {
                self.script_editor
                    .as_mut()
                    .expect("script editor should still be open")
                    .push_terminal(
                        ScriptMessageKind::ValidationError,
                        anyhow::Error::to_string(&error),
                    );
                return false;
            }
        };
        processor.processor.compiled_cache = compiled_cache;
        let editor_state = self
            .script_editor
            .as_mut()
            .expect("script editor should still be open");
        editor_state.running = false;
        editor_state.push_terminal(ScriptMessageKind::Info, "saved processor script");
        true
    }

    pub fn start_script_editor(&mut self) -> bool {
        let Some(editor) = self.script_editor.clone() else {
            return false;
        };
        if self.session_mode == SessionMode::Remote {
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

    pub fn stop_script_editor(&mut self) -> bool {
        let Some(editor) = self.script_editor.clone() else {
            return false;
        };
        if self.session_mode == SessionMode::Remote {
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
        editor_state.editor_buffer = Self::default_processor_source(editor.language).to_owned();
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
            ((durability.min(max_durability) * 100) / max_durability.max(1)) as u8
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
                    .map(|machine| machine.base_power_watts <= 0.0)
                    .unwrap_or(false),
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
                compiled_cache: None,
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
        processor.processor.compiled_cache = None;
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

    pub fn configure_as_remote_client(&mut self, identity_code: IdentityCode) {
        self.session_mode = SessionMode::Remote;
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
        self.script_editor = None;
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

    pub fn drain_client_packets(&mut self) -> Vec<ClientPacket> {
        std::mem::take(&mut self.pending_client_packets)
    }

    fn insert_selected_into_machine(&mut self, pos: WorldPos) -> bool {
        let world_material = self.world_mut().get_voxel_lazy(pos).material;
        if self.machines.get_by_material(world_material).is_none() {
            return false;
        }
        if !self.machine_blocks.contains_key(&pos) {
            let state = self.default_machine_state(pos, world_material);
            self.machine_blocks.insert(pos, state);
        }
        let Some(selected) = self.selected_item() else {
            return false;
        };
        let item_def = &self.items[selected.item];
        if let cosmos_core::item::ItemKind::Fuel { energy_per_unit } = item_def.kind {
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
                .saturating_add(energy_per_unit.round().clamp(1.0, 2000.0) as u16);
            machine.state.powered = true;
            return true;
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
        insert_stack(&mut self.inventory, &self.items, stack);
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

    fn default_processor_source(language: ScriptLanguage) -> &'static str {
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
        let _ = self.world.set_voxel_lazy(
            pos,
            cosmos_core::voxel::Voxel {
                material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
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
        let removed = remove_voxel_for_player(&mut self.world, pos);
        if removed == Some(self.processor_material()) {
            self.remove_processor_block(pos);
        }
        if removed.is_some() {
            self.placed_voxels.remove(&pos);
        }
        removed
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
        if self.session_mode == SessionMode::Local
            && can_interact_with(&self.player, target.hit)
            && self.creature_id_at(target.hit).is_some()
        {
            return Some(TargetActionPromptKind::Harvest);
        }
        self.build_target_positions(target.hit, target.face)
            .into_iter()
            .any(|pos| self.can_break_target_position(pos, target.hit))
            .then_some(TargetActionPromptKind::Break)
    }

    fn can_break_target_position(&self, pos: WorldPos, direct_hit: WorldPos) -> bool {
        if !can_interact_with(&self.player, pos) {
            return false;
        }
        if self.session_mode == SessionMode::Remote {
            return true;
        }
        if pos == direct_hit && self.creature_id_at(pos).is_some() {
            return true;
        }
        (self.robot_id_at(pos).is_some() || self.world.voxels().get_voxel(pos).material != 0)
            && self.can_break_placed_voxel(pos)
    }

    fn target_use_action_kind(&self, target: InteractionTarget) -> Option<TargetActionPromptKind> {
        if !can_interact_with(&self.player, target.hit) {
            return None;
        }
        match self.session_mode {
            SessionMode::Remote => {
                if target.material == self.processor_material() {
                    return (self.selected_chip().is_none())
                        .then_some(TargetActionPromptKind::Program);
                }
                if self.machines.get_by_material(target.material).is_some() {
                    return Some(TargetActionPromptKind::Open);
                }
            }
            SessionMode::Local => {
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
                if self.machines.get_by_material(target.material).is_some() {
                    return Some(TargetActionPromptKind::Open);
                }
            }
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
        let built_shelter = place_voxel_for_player(&mut self.world, &self.materials, pos, material);
        self.placed_voxels.insert(pos);
        if material == self.processor_material() {
            let state = self.default_processor_state(pos, material);
            self.machine_blocks.insert(pos, state.machine.clone());
            self.processor_radios.insert(pos, FxHashMap::default());
            self.processor_disks.insert(pos, FxHashMap::default());
            self.processor_blocks.insert(pos, state);
        } else if self.machines.get_by_material(material).is_some() {
            let state = self.default_machine_state(pos, material);
            self.machine_blocks.entry(pos).or_insert(state);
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

    fn sample_script_context(&mut self, pos: WorldPos) -> ScriptTickContext {
        let facing = self
            .processor_blocks
            .get(&pos)
            .map(|processor| processor.machine.actor.pose.facing)
            .unwrap_or_else(|| panic!("missing processor block state at {pos:?}"));
        let creature_samples = self
            .creatures
            .iter()
            .map(|(id, creature)| {
                let def = self.find_creature_def(&creature.species_name);
                let max_health = def.stats.max_health;
                let hostile = behavior_tree_can_attack(
                    self.world
                        .behaviors()
                        .get(&def.behavior)
                        .unwrap_or_else(|| panic!("missing behavior tree {}", def.behavior)),
                );
                CreatureSensorSample {
                    id: *id,
                    species_name: creature.species_name.clone(),
                    pos: creature.actor.pose().position,
                    health_percent: ((creature.health / max_health) * 100.0).round() as i32,
                    hostile,
                }
            })
            .collect();
        let mut sensed_voxels = FxHashMap::default();
        let mut signal_values = FxHashMap::default();
        let mut machine_status_codes = FxHashMap::default();
        let mut machine_recipe_names = FxHashMap::default();
        let mut machine_progress_milli = FxHashMap::default();
        let mut power_supply_milliwatts = FxHashMap::default();
        let mut power_demand_milliwatts = FxHashMap::default();
        let mut power_satisfaction_levels_milli = FxHashMap::default();
        let mut soil_moisture = FxHashMap::default();
        let mut soil_nutrient = FxHashMap::default();
        let mut crop_stage = FxHashMap::default();
        let mut crop_harvestable = FxHashMap::default();
        let mut container_items = FxHashMap::default();
        let mut container_capacities = FxHashMap::default();
        let mut belt_speeds = FxHashMap::default();
        let mut mechanical_samples = FxHashMap::default();
        for dz in -SCRIPT_SENSOR_RANGE..=SCRIPT_SENSOR_RANGE {
            for dy in -SCRIPT_SENSOR_RANGE..=SCRIPT_SENSOR_RANGE {
                for dx in -SCRIPT_SENSOR_RANGE..=SCRIPT_SENSOR_RANGE {
                    let offset = CellOffset::new(dx, dy, dz);
                    let target = Self::offset_world_pos(pos, offset);
                    let (coord, local) = target.to_chunk_and_local();
                    sensed_voxels.insert(offset, self.world.get_voxel_lazy(target).material);
                    if let Some(signal) = self.signal_state.voxels.get(&target) {
                        signal_values.insert(
                            SignalSampleKey {
                                offset,
                                channel: signal.channel,
                            },
                            signal.strength,
                        );
                    }
                    if let Some(machine) = self.machine_blocks.get(&target) {
                        machine_status_codes.insert(offset, machine.state.status().code());
                        machine_recipe_names.insert(
                            offset,
                            machine
                                .state
                                .recipe_name(&self.recipes)
                                .unwrap_or_default()
                                .to_owned(),
                        );
                        machine_progress_milli.insert(
                            offset,
                            (machine.state.progress_fraction(&self.recipes) * 1000.0)
                                .round()
                                .clamp(0.0, 1000.0) as u16,
                        );
                        let demand_milli = machine_power_demand_milliwatts(
                            self.machines.get_by_material(machine.actor.material),
                        );
                        let satisfaction_milli = power_satisfaction_milli(machine.state.powered);
                        power_supply_milliwatts
                            .insert(offset, demand_milli * i32::from(satisfaction_milli) / 1000);
                        power_demand_milliwatts.insert(offset, demand_milli);
                        power_satisfaction_levels_milli.insert(offset, satisfaction_milli);
                    }
                    if let Some(chunk_agri) = self.agriculture.get(&coord) {
                        if let Some(soil) = chunk_agri.soils.get(&local) {
                            soil_moisture.insert(offset, soil.moisture);
                            soil_nutrient.insert(offset, soil.nutrient);
                        }
                        if let Some(crop) = chunk_agri.crops.get(&local) {
                            crop_stage.insert(offset, crop.stage);
                            crop_harvestable.insert(offset, crop.harvestable);
                        }
                    }
                    if let Some(logistics) = self.logistics_blocks.get(&target) {
                        if let Some(items) = logistics.container_material_items(&self.items) {
                            container_items.insert(
                                offset,
                                items
                                    .into_iter()
                                    .map(|(material, count)| ContainerItemSample {
                                        material,
                                        count,
                                    })
                                    .collect(),
                            );
                            container_capacities.insert(
                                offset,
                                logistics
                                    .container_capacity()
                                    .expect("container items require container capacity"),
                            );
                        }
                        if let Some(speed) = logistics.belt_speed() {
                            belt_speeds.insert(offset, speed);
                        }
                    }
                    if let Some(mechanical) = self.mechanical_blocks.get(&target) {
                        let kind = match &mechanical.kind {
                            MechanicalKind::Piston { .. } => MechanicalSampleKind::Piston,
                            MechanicalKind::Motor { .. } => MechanicalSampleKind::Motor,
                            MechanicalKind::Hinge { .. } => MechanicalSampleKind::Hinge,
                            MechanicalKind::Rotator => MechanicalSampleKind::Rotator,
                        };
                        mechanical_samples.insert(
                            offset,
                            MechanicalSample {
                                kind,
                                current_value: mechanical.current_value,
                                target_value: mechanical.target_value,
                            },
                        );
                    }
                }
            }
        }
        ScriptTickContext {
            tick: self.world_tick,
            sensor_distance: sensor_distance_ahead(pos, facing, SCRIPT_SENSOR_RANGE, |target| {
                self.world.get_voxel_lazy(target).material
            }),
            soil_moisture,
            soil_nutrient,
            crop_stage,
            crop_harvestable,
            container_items,
            container_capacities,
            belt_speeds,
            mechanical_samples,
            thruster_sample: self.processor_thrusters.get(&pos).copied(),
            orbit_sample: self.processor_orbits.get(&pos).copied(),
            processor_temperature_kelvin: i32::from(self.world.get_voxel_lazy(pos).temperature),
            creature_samples,
            sensed_voxels,
            signal_values,
            machine_status_codes,
            machine_recipe_names,
            machine_progress_milli,
            power_supply_milliwatts,
            power_demand_milliwatts,
            power_satisfaction_milli: power_satisfaction_levels_milli,
            radio_messages: self
                .processor_radios
                .get(&pos)
                .cloned()
                .unwrap_or_else(FxHashMap::default),
            disk_pages: self
                .processor_disks
                .get(&pos)
                .cloned()
                .unwrap_or_else(FxHashMap::default),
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
            ScriptEffect::PlaceVoxel { offset, material } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                if self.world.get_voxel_lazy(target).material != 0 {
                    return Err(format!("script place target {:?} is occupied", target));
                }
                let _ = self.world.set_voxel_lazy(
                    target,
                    cosmos_core::voxel::Voxel {
                        material,
                        temperature: 293,
                        ..cosmos_core::voxel::Voxel::VACUUM
                    },
                );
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
                    return Err(format!("script remove target {:?} is empty", target));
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
            ScriptEffect::MoveRobot { target } => {
                let world_target = Self::offset_world_pos(processor_pos, target);
                let Some(robot_id) = self.robot_id_at(world_target).or_else(|| {
                    self.robots
                        .iter()
                        .min_by_key(|(_, robot)| {
                            let pos = robot.pose().position;
                            (pos.x - processor_pos.x).abs()
                                + (pos.y - processor_pos.y).abs()
                                + (pos.z - processor_pos.z).abs()
                        })
                        .map(|(id, _)| *id)
                }) else {
                    return Err("processor has no robot to control".into());
                };
                if self.move_robot_actor(robot_id, world_target) {
                    Ok(())
                } else {
                    Err(format!("robot could not move toward {:?}", world_target))
                }
            }
            ScriptEffect::TargetCreature { id } => {
                if !self.creatures.contains_key(&id) {
                    return Err(format!("script target creature {id} is missing"));
                }
                let Some(processor) = self.processor_blocks.get_mut(&processor_pos) else {
                    panic!("missing processor block state at {:?}", processor_pos);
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
                        "script weapon target creature {target_id} is out of range from {:?}",
                        processor_pos
                    ));
                }
                let Some(creature) = self.remove_creature_by_id(target_id) else {
                    return Err(format!(
                        "script weapon target creature {target_id} is missing"
                    ));
                };
                let def = self.find_creature_def(&creature.species_name).clone();
                self.queue_creature_death(target_id, &creature, &def);
                Ok(())
            }
            ScriptEffect::SetMachineRecipe {
                offset,
                recipe_name,
            } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                let Some(machine) = self.machine_blocks.get_mut(&target) else {
                    return Err(format!(
                        "script machine set_recipe target {:?} is missing",
                        target
                    ));
                };
                let Some((recipe_id, _)) = self.recipes.iter().enumerate().find(|(_, recipe)| {
                    recipe.name.as_ref() == recipe_name
                        && recipe.machine_material == machine.actor.material
                }) else {
                    return Err(format!(
                        "script machine set_recipe unknown recipe {} for material {}",
                        recipe_name, machine.actor.material
                    ));
                };
                let recipe_id = u16::try_from(recipe_id)
                    .expect("recipe registry index must fit within RecipeId");
                machine.state.set_recipe(Some(recipe_id));
                Ok(())
            }
            ScriptEffect::AgricultureHarvest { offset } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                harvest_crop(
                    self.world.voxels_mut(),
                    &mut self.agriculture,
                    &self.crops,
                    target,
                )
                .map_err(|error| {
                    format!("script agri.harvest target {:?} failed: {}", target, error)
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
                .map_err(|error| {
                    format!("script agri.plant target {:?} failed: {}", target, error)
                })?;
                self.placed_voxels.insert(target);
                Ok(())
            }
            ScriptEffect::AgricultureFertilize { offset } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                fertilize_crop(&mut self.agriculture, target).map_err(|error| {
                    format!(
                        "script agri.fertilize target {:?} failed: {}",
                        target, error
                    )
                })
            }
            ScriptEffect::SetMotorSpeed { offset, rpm } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                set_motor_speed(&mut self.mechanical_blocks, target, rpm).map_err(|error| {
                    format!(
                        "script motor.set_speed target {:?} failed: {}",
                        target, error
                    )
                })
            }
            ScriptEffect::SetPistonTarget { offset, position } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                set_piston_target(&mut self.mechanical_blocks, target, position).map_err(|error| {
                    format!(
                        "script piston.set_target target {:?} failed: {}",
                        target, error
                    )
                })
            }
            ScriptEffect::SetThrusterPower { power } => {
                let Some(thruster) = self.processor_thrusters.get_mut(&processor_pos) else {
                    return Err(format!(
                        "script thruster.set_power processor {:?} is missing thruster state",
                        processor_pos
                    ));
                };
                thruster.target_power = power;
                Ok(())
            }
            ScriptEffect::RadioSend { channel, data } => {
                for queues in self.processor_radios.values_mut() {
                    queues
                        .entry(channel)
                        .or_insert_with(VecDeque::new)
                        .push_back(data.clone());
                }
                Ok(())
            }
            ScriptEffect::RadioConsume { channel } => {
                let Some(queues) = self.processor_radios.get_mut(&processor_pos) else {
                    return Err(format!(
                        "script radio consume missing processor queues at {:?}",
                        processor_pos
                    ));
                };
                let Some(queue) = queues.get_mut(&channel) else {
                    return Err(format!(
                        "script radio consume missing channel {} at {:?}",
                        channel, processor_pos
                    ));
                };
                let Some(_) = queue.pop_front() else {
                    return Err(format!(
                        "script radio consume found empty channel {} at {:?}",
                        channel, processor_pos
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
            ScriptEffect::ContainerInsert {
                offset,
                material,
                count,
            } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                let Some(logistics) = self.logistics_blocks.get_mut(&target) else {
                    return Err(format!(
                        "script container insert target {:?} is missing",
                        target
                    ));
                };
                let Some(item) = self.items.item_for_material(material) else {
                    return Err(format!(
                        "script container insert material {} has no backing item",
                        material
                    ));
                };
                if logistics.container_insert(ItemStack {
                    item,
                    count,
                    durability: None,
                }) {
                    Ok(())
                } else {
                    Err(format!(
                        "script container insert target {:?} is full",
                        target
                    ))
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
                        "script container extract target {:?} is missing",
                        target
                    ));
                };
                let Some(item) = self.items.item_for_material(material) else {
                    return Err(format!(
                        "script container extract material {} has no backing item",
                        material
                    ));
                };
                let extracted = logistics.container_extract(item, count);
                if extracted == count {
                    Ok(())
                } else {
                    Err(format!(
                        "script container extract target {:?} expected {} but removed {}",
                        target, count, extracted
                    ))
                }
            }
            ScriptEffect::SorterSetFilter { offset, material } => {
                let target = Self::offset_world_pos(processor_pos, offset);
                let Some(logistics) = self.logistics_blocks.get_mut(&target) else {
                    return Err(format!(
                        "script sorter set_filter target {:?} is missing",
                        target
                    ));
                };
                logistics.set_sorter_filter(Some(material));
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
                ScriptTickResult::Output(output) | ScriptTickResult::Pending(output) => {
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
                    processor.processor.running = false;
                    processor.processor.compiled_cache = self
                        .script_runtime
                        .serialize_compiled_module(trap.processor)
                        .expect("serialize trapped processor module");
                    if let Some(editor) = &mut self.script_editor
                        && editor.pos == trap.pos
                    {
                        editor.running = false;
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
                addr: *addr,
                data: data.clone(),
            })
            .collect::<Vec<_>>();
        pages.sort_by_key(|page| page.addr);
        pages
    }

    fn tick_agriculture(&mut self) {
        let active = self.agriculture.keys().copied().collect::<Vec<_>>();
        if active.is_empty() {
            return;
        }
        let _ = step_agriculture(
            self.world.voxels_mut(),
            &mut self.agriculture,
            &active,
            &self.crops,
            &self.materials,
            AgricultureConfig::default(),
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

    fn bootstrap_creatures(&mut self) {
        let species = self.planet_species();
        let anchor = self.ecology_anchor(self.player_position());
        for species_name in species {
            let _ = self.ensure_species_presence(&species_name, anchor);
        }
    }

    fn planet_species(&self) -> FxHashSet<String> {
        let mut species = FxHashSet::default();
        for biome_name in &self.active_planet.biome_table {
            let biome = self
                .world
                .biomes()
                .get_by_name(biome_name)
                .unwrap_or_else(|| panic!("active planet references missing biome {biome_name}"));
            for species_name in &biome.creature_species {
                species.insert(species_name.clone());
            }
        }
        for poi in self.world.pois().iter() {
            for spawn in &poi.creature_spawns {
                species.insert(spawn.species.clone());
            }
        }
        species
    }

    fn seed_starting_fauna(&mut self) {
        let anchor = self.ecology_anchor(self.player_position());
        for species_name in self.planet_species() {
            if self.ensure_species_presence(&species_name, anchor) {
                return;
            }
        }
        let species_name = self
            .active_planet
            .biome_table
            .iter()
            .find_map(|biome_name| {
                self.world
                    .biomes()
                    .get_by_name(biome_name)
                    .and_then(|biome| biome.creature_species.first())
                    .cloned()
            })
            .expect("active planet requires at least one creature species");
        let def = self.find_creature_def(&species_name);
        let pos = WorldPos {
            x: anchor.x + 4,
            y: anchor.y,
            z: anchor.z + 4,
        };
        let ground = WorldPos {
            x: pos.x,
            y: pos.y - 1,
            z: pos.z,
        };
        let _ = self.world.set_voxel_lazy(
            ground,
            cosmos_core::voxel::Voxel {
                material: self.active_planet.surface_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let _ = self
            .world
            .set_voxel_lazy(pos, cosmos_core::voxel::Voxel::VACUUM);
        self.spawn_creature(&def, pos);
    }

    fn ensure_species_presence(&mut self, species_name: &str, anchor: WorldPos) -> bool {
        let def = self.find_creature_def(species_name);
        if !spawn_allows_planet_type_runtime(
            &def.spawn_conditions,
            self.active_planet.planet_kind.tag(),
        ) {
            return false;
        }
        if self.spawn_species_near_anchor(species_name, anchor, 1) > 0 {
            return true;
        }
        self.seed_species_habitat(&def, anchor)
    }

    fn seed_species_habitat(&mut self, def: &CreatureDef, anchor: WorldPos) -> bool {
        for radius in 2_i64..=8 {
            for (dx, dz) in spiral_ring(radius) {
                let base = self
                    .find_surface_in_column(anchor.x + dx, anchor.z + dz)
                    .unwrap_or(WorldPos {
                        x: anchor.x + dx,
                        y: anchor.y,
                        z: anchor.z + dz,
                    });
                if base == self.player_position() {
                    continue;
                }
                match def.locomotion {
                    LocomotionType::Walking { .. } | LocomotionType::Climbing { .. } => {
                        let ground = WorldPos {
                            x: base.x,
                            y: base.y - 1,
                            z: base.z,
                        };
                        let _ = self.world.set_voxel_lazy(
                            ground,
                            cosmos_core::voxel::Voxel {
                                material: self.active_planet.surface_material,
                                temperature: 293,
                                ..cosmos_core::voxel::Voxel::VACUUM
                            },
                        );
                        let _ = self
                            .world
                            .set_voxel_lazy(base, cosmos_core::voxel::Voxel::VACUUM);
                        self.spawn_creature(def, base);
                        return true;
                    }
                    LocomotionType::Flying { .. } => {
                        let pos = WorldPos {
                            x: base.x,
                            y: base.y + 3,
                            z: base.z,
                        };
                        let _ = self
                            .world
                            .set_voxel_lazy(pos, cosmos_core::voxel::Voxel::VACUUM);
                        self.spawn_creature(def, pos);
                        return true;
                    }
                    LocomotionType::Burrowing { .. } => {
                        let pos = WorldPos {
                            x: base.x,
                            y: base.y - 1,
                            z: base.z,
                        };
                        let _ = self.world.set_voxel_lazy(
                            pos,
                            cosmos_core::voxel::Voxel {
                                material: self.active_planet.subsurface_material,
                                temperature: 293,
                                ..cosmos_core::voxel::Voxel::VACUUM
                            },
                        );
                        self.spawn_creature(def, pos);
                        return true;
                    }
                    LocomotionType::Aquatic { .. } => {
                        if self.active_planet.sea_material == 0 {
                            continue;
                        }
                        let pos = WorldPos {
                            x: base.x,
                            y: base.y - 1,
                            z: base.z,
                        };
                        let _ = self.world.set_voxel_lazy(
                            pos,
                            cosmos_core::voxel::Voxel {
                                material: self.active_planet.sea_material,
                                temperature: 293,
                                ..cosmos_core::voxel::Voxel::VACUUM
                            },
                        );
                        self.spawn_creature(def, pos);
                        return true;
                    }
                }
            }
        }
        false
    }

    fn maintain_creature_population(&mut self) {
        if !self.world_tick.is_multiple_of(180) {
            return;
        }
        let mut species = FxHashSet::default();
        for biome_name in &self.active_planet.biome_table {
            let biome = self
                .world
                .biomes()
                .get_by_name(biome_name)
                .unwrap_or_else(|| panic!("active planet references missing biome {biome_name}"));
            for species_name in &biome.creature_species {
                species.insert(species_name.clone());
            }
        }
        let anchor = self.ecology_anchor(self.player_position());
        for species_name in species {
            if self.count_species(&species_name) == 0 {
                let _ = self.ensure_species_presence(&species_name, anchor);
            }
        }
    }

    fn ecology_anchor(&mut self, origin: WorldPos) -> WorldPos {
        self.find_surface_anchor(origin)
            .or_else(|| {
                self.find_surface_anchor(
                    self.active_planet
                        .spawn_point
                        .expect("active planet requires spawn point"),
                )
            })
            .unwrap_or_else(|| {
                panic!(
                    "failed to find a walkable surface anchor on planet {} near {:?}",
                    self.active_planet.name, origin
                )
            })
    }

    fn find_surface_anchor(&mut self, origin: WorldPos) -> Option<WorldPos> {
        for radius in 0_i64..=3 {
            for (dx, dz) in spiral_ring(radius) {
                if let Some(surface) = self.find_surface_in_column(origin.x + dx, origin.z + dz) {
                    return Some(surface);
                }
            }
        }
        None
    }

    fn find_surface_in_column(&mut self, x: i64, z: i64) -> Option<WorldPos> {
        let spawn_y = self
            .active_planet
            .spawn_point
            .expect("active planet requires spawn point")
            .y;
        let top = spawn_y + self.active_planet.atmosphere_height + 32;
        let bottom = (spawn_y - self.active_planet.radius - 32).max(self.active_planet.center.y);
        for y in (bottom..=top).rev() {
            let air = WorldPos { x, y, z };
            let ground = WorldPos { x, y: y - 1, z };
            if self.world.get_voxel_lazy(air).material == 0
                && self.world.get_voxel_lazy(ground).material != 0
            {
                return Some(air);
            }
        }
        None
    }

    fn count_species(&self, species_name: &str) -> usize {
        self.creatures
            .values()
            .filter(|creature| creature.species_name == species_name)
            .count()
    }

    fn find_creature_def(&self, species_name: &str) -> CreatureDef {
        self.world
            .creatures()
            .get_by_name(species_name)
            .unwrap_or_else(|| panic!("missing creature species {species_name}"))
            .clone()
    }

    fn spawn_species_near_anchor(
        &mut self,
        species_name: &str,
        anchor: WorldPos,
        desired_count: usize,
    ) -> usize {
        let current = self.count_species(species_name);
        let def = self.find_creature_def(species_name);
        let capacity = usize::from(def.spawn_conditions.max_per_chunk);
        if current >= capacity {
            return 0;
        }
        let target = desired_count.min(capacity - current);
        let mut spawned = 0;
        for ordinal in 0..target {
            if let Some(pos) = self.candidate_spawn_position(&def, anchor, ordinal) {
                self.spawn_creature(&def, pos);
                spawned += 1;
            }
        }
        spawned
    }

    fn candidate_spawn_position(
        &mut self,
        def: &CreatureDef,
        anchor: WorldPos,
        ordinal: usize,
    ) -> Option<WorldPos> {
        let mut offset_seed = i64::try_from(ordinal).expect("spawn ordinal overflowed i64") * 7
            + (self.world_tick as i64 % 5);
        for radius in [4_i64, 8, 12, 16, 20] {
            for dy in -4_i64..=6 {
                for step in 0_i64..16 {
                    let dx = (step * 3 + offset_seed).rem_euclid(radius * 2 + 1) - radius;
                    let dz = (step * 5 + offset_seed * 2).rem_euclid(radius * 2 + 1) - radius;
                    if dx.abs() != radius && dz.abs() != radius {
                        continue;
                    }
                    let pos = WorldPos {
                        x: anchor.x + dx,
                        y: anchor.y + dy,
                        z: anchor.z + dz,
                    };
                    if self.can_spawn_species_at(def, pos) {
                        return Some(pos);
                    }
                }
                offset_seed += 1;
            }
        }
        None
    }

    fn can_spawn_species_at(&mut self, def: &CreatureDef, pos: WorldPos) -> bool {
        if !spawn_allows_planet_type_runtime(
            &def.spawn_conditions,
            self.active_planet.planet_kind.tag(),
        ) {
            return false;
        }
        let spawn_y = self
            .active_planet
            .spawn_point
            .expect("active planet requires spawn point")
            .y;
        let altitude = pos.y - spawn_y;
        if altitude < def.spawn_conditions.altitude_range[0]
            || altitude > def.spawn_conditions.altitude_range[1]
        {
            return false;
        }
        let light = self.estimate_light_level(pos);
        if light < def.spawn_conditions.light_range[0]
            || light > def.spawn_conditions.light_range[1]
        {
            return false;
        }
        let temperature = self.approximate_temperature(pos);
        if temperature < def.spawn_conditions.temperature_range[0]
            || temperature > def.spawn_conditions.temperature_range[1]
        {
            return false;
        }

        match def.locomotion {
            LocomotionType::Walking { .. } | LocomotionType::Climbing { .. } => {
                self.world.get_voxel_lazy(pos).material == 0
                    && self
                        .world
                        .get_voxel_lazy(WorldPos {
                            x: pos.x,
                            y: pos.y - 1,
                            z: pos.z,
                        })
                        .material
                        != 0
            }
            LocomotionType::Flying { .. } => {
                self.world.get_voxel_lazy(pos).material == 0
                    && self
                        .world
                        .get_voxel_lazy(WorldPos {
                            x: pos.x,
                            y: pos.y - 1,
                            z: pos.z,
                        })
                        .material
                        == 0
            }
            LocomotionType::Burrowing { max_hardness } => {
                let voxel = self.world.get_voxel_lazy(pos);
                voxel.material != 0 && self.materials[voxel.material].hardness <= max_hardness
            }
            LocomotionType::Aquatic { .. } => {
                self.world.get_voxel_lazy(pos).material == self.active_planet.sea_material
            }
        }
    }

    fn estimate_light_level(&mut self, pos: WorldPos) -> f32 {
        let mut occlusion = 0_u32;
        for step in 1_i64..=16 {
            if self
                .world
                .get_voxel_lazy(WorldPos {
                    x: pos.x,
                    y: pos.y + step,
                    z: pos.z,
                })
                .material
                != 0
            {
                occlusion += 1;
            }
        }
        (1.0 - (occlusion as f32 / 16.0)).clamp(0.0, 1.0)
    }

    fn approximate_temperature(&mut self, pos: WorldPos) -> f32 {
        let ground = self
            .world
            .get_voxel_lazy(WorldPos {
                x: pos.x,
                y: pos.y - 1,
                z: pos.z,
            })
            .material;
        for biome_name in &self.active_planet.biome_table {
            let biome = self
                .world
                .biomes()
                .get_by_name(biome_name)
                .unwrap_or_else(|| panic!("active planet references missing biome {biome_name}"));
            if biome.surface_material == ground {
                return biome.base_temperature;
            }
        }
        self.world
            .biomes()
            .get_by_name(
                self.active_planet
                    .biome_table
                    .first()
                    .expect("active planet must reference at least one biome"),
            )
            .expect("first planet biome must exist")
            .base_temperature
    }

    fn spawn_creature(&mut self, def: &CreatureDef, pos: WorldPos) {
        let material = creature_display_material_runtime(def, self.active_planet.surface_material);
        let replaced = self.world.set_voxel_lazy(
            pos,
            cosmos_core::voxel::Voxel {
                material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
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
                    < (drop.chance * 100.0) as u64;
            if !passes {
                continue;
            }
            let item = self
                .items
                .item_for_material(drop.material)
                .unwrap_or_else(|| panic!("missing item for material {}", drop.material));
            for _ in 0..drop.count {
                insert_stack(
                    &mut self.inventory,
                    &self.items,
                    ItemStack {
                        item,
                        count: 1,
                        durability: self.items[item].default_durability(),
                    },
                );
            }
            self.apply_material_event(drop.material, u64::from(drop.count));
        }
        true
    }

    fn nearest_material_voxel(
        &mut self,
        origin: WorldPos,
        radius: i64,
        material: MaterialId,
    ) -> Option<WorldPos> {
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
                    if self.world.get_voxel_lazy(pos).material != material {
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

    fn call_nearby_allies(&mut self, species_name: &str, origin: WorldPos, radius: f32) {
        let radius_sq = radius * radius;
        for ally in self.creatures.values_mut() {
            if ally.species_name != species_name {
                continue;
            }
            let dx = (ally.actor.pose().position.x - origin.x) as f32;
            let dy = (ally.actor.pose().position.y - origin.y) as f32;
            let dz = (ally.actor.pose().position.z - origin.z) as f32;
            if dx * dx + dy * dy + dz * dz <= radius_sq {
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
                distance as f32 <= def.senses.hearing_range
            }
            BehaviorNode::CanSmellTrail => self.scent_trail.iter().any(|scent| {
                let pos = creature.actor.pose().position;
                let distance =
                    (scent.x - pos.x).abs() + (scent.y - pos.y).abs() + (scent.z - pos.z).abs();
                distance as f32 <= def.senses.smell_range
            }),
            BehaviorNode::HealthBelow(threshold) => {
                creature.health / def.stats.max_health < *threshold
            }
            BehaviorNode::HungerAbove(threshold) => creature.needs.hunger > *threshold,
            BehaviorNode::IsNighttime => self.world_tick % 24_000 >= 18_000,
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
                        BehaviorEval::Success => continue,
                        BehaviorEval::Failure => return BehaviorEval::Failure,
                        BehaviorEval::Action(action) => return BehaviorEval::Action(action),
                    }
                }
                BehaviorEval::Success
            }
            BehaviorNode::Selector(children) => {
                for child in children {
                    match self.evaluate_behavior_node(creature, def, child) {
                        BehaviorEval::Failure => continue,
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
        let damage_points = damage.round().clamp(1.0, 100.0) as u16;
        let next = self.stats.health.value().saturating_sub(damage_points);
        self.stats.health = SurvivalMeter::new(next);
        let target = damage_body_part(&mut self.player.body, usize::from(next % 6));
        target.health = target.health.saturating_sub(damage_points);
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
                let stride = radius.max(2.0).round() as i64;
                let sign = if (self.world_tick + id).is_multiple_of(2) {
                    1
                } else {
                    -1
                };
                let target = WorldPos {
                    x: creature.home.x + stride * sign,
                    y: creature.home.y,
                    z: creature.home.z - stride * sign,
                };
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
                    y: pos.y,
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
                    distance as f32 <= range
                } {
                    self.apply_player_damage(damage * (1.0 - def.stats.armor.clamp(0.0, 0.9)));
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
                if distance as f32 <= range {
                    self.apply_player_damage(def.stats.damage * 0.5);
                    true
                } else {
                    self.move_creature_actor(id, self.player_position())
                }
            }
            BehaviorNode::ReturnToNest { pos } => self.move_creature_actor(id, pos),
            BehaviorNode::Eat { target_material } => {
                let pos = creature.actor.pose().position;
                if let Some(food_pos) = self.nearest_material_voxel(pos, 8, target_material) {
                    if can_interact_with(&creature.actor, food_pos) {
                        let _ = remove_voxel_for_player(&mut self.world, food_pos);
                        if let Some(state) = self.creatures.get_mut(&id) {
                            state.needs.hunger = (state.needs.hunger - 0.45).max(0.0);
                        }
                        self.pending_packets.push(ServerPacket::VoxelChange(
                            cosmos_net::VoxelChange {
                                pos: food_pos,
                                material: 0,
                            },
                        ));
                        true
                    } else {
                        self.move_creature_actor(id, food_pos)
                    }
                } else {
                    false
                }
            }
            BehaviorNode::Drink => {
                let pos = creature.actor.pose().position;
                if let Some(water_pos) =
                    self.nearest_material_voxel(pos, 6, self.active_planet.sea_material)
                {
                    if can_interact_with(&creature.actor, water_pos) {
                        if let Some(state) = self.creatures.get_mut(&id) {
                            state.needs.thirst = (state.needs.thirst - 0.6).max(0.0);
                        }
                        true
                    } else {
                        self.move_creature_actor(id, water_pos)
                    }
                } else {
                    false
                }
            }
            BehaviorNode::Dig { direction } => {
                let pos = creature.actor.pose().position;
                let target = match direction {
                    Direction::PosX => WorldPos {
                        x: pos.x + 1,
                        y: pos.y,
                        z: pos.z,
                    },
                    Direction::NegX => WorldPos {
                        x: pos.x - 1,
                        y: pos.y,
                        z: pos.z,
                    },
                    Direction::PosY => WorldPos {
                        x: pos.x,
                        y: pos.y + 1,
                        z: pos.z,
                    },
                    Direction::NegY => WorldPos {
                        x: pos.x,
                        y: pos.y - 1,
                        z: pos.z,
                    },
                    Direction::PosZ => WorldPos {
                        x: pos.x,
                        y: pos.y,
                        z: pos.z + 1,
                    },
                    Direction::NegZ => WorldPos {
                        x: pos.x,
                        y: pos.y,
                        z: pos.z - 1,
                    },
                };
                let voxel = self.world.get_voxel_lazy(target);
                if voxel.material == 0 {
                    self.move_creature_actor(id, target)
                } else if let LocomotionType::Burrowing { max_hardness } = def.locomotion {
                    if self.materials[voxel.material].hardness <= max_hardness {
                        let _ = self
                            .world
                            .set_voxel_lazy(target, cosmos_core::voxel::Voxel::VACUUM);
                        self.pending_packets.push(ServerPacket::VoxelChange(
                            cosmos_net::VoxelChange {
                                pos: target,
                                material: 0,
                            },
                        ));
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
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

    fn move_creature_actor(&mut self, id: ActorId, target: WorldPos) -> bool {
        let Some(mut creature) = self.creatures.remove(&id) else {
            return false;
        };
        let material = creature.actor.material;
        let moved = if let Some(next) = move_materialized_actor(
            &mut creature.actor,
            &mut self.world,
            &mut self.pending_packets,
            material,
            target,
        ) {
            creature.needs.fatigue = (creature.needs.fatigue + 0.04).clamp(0.0, 1.0);
            creature.actor.pose.facing = if next.x > creature.home.x {
                Direction::PosX
            } else if next.x < creature.home.x {
                Direction::NegX
            } else if next.z > creature.home.z {
                Direction::PosZ
            } else {
                Direction::NegZ
            };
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
        let moved = if let Some(next) = move_materialized_actor(
            &mut robot,
            &mut self.world,
            &mut self.pending_packets,
            material,
            target,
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
        let creature_ids = self.creatures.keys().copied().collect::<Vec<_>>();
        let mut changed = false;
        for id in creature_ids {
            let Some(snapshot) = self.creatures.get(&id).cloned() else {
                continue;
            };
            let def = self.find_creature_def(&snapshot.species_name);
            let light = self.estimate_light_level(snapshot.actor.pose().position);
            if let Some(state) = self.creatures.get_mut(&id) {
                state.needs.hunger = (state.needs.hunger + 0.01).clamp(0.0, 1.0);
                state.needs.thirst = (state.needs.thirst + 0.008).clamp(0.0, 1.0);
                state.needs.fatigue = (state.needs.fatigue + 0.004).clamp(0.0, 1.0);
                if light > 1.0 - def.senses.light_sensitivity {
                    state.needs.fear =
                        (state.needs.fear + def.senses.light_sensitivity * 0.05).clamp(0.0, 1.0);
                } else {
                    state.needs.fear = (state.needs.fear - 0.02).max(0.0);
                }
            }
            let refreshed = self
                .creatures
                .get(&id)
                .cloned()
                .expect("creature must still exist after need update");
            if let Some(action) = self.select_creature_action(&refreshed, &def) {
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

fn quantize_need(value: f32) -> u16 {
    (value.clamp(0.0, 1.0) * NEED_SCALE).round() as u16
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
        health: part.health,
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
        health: part.health,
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
    use cosmos_script::SCRIPT_ACTION_RANGE;
    use cosmos_script::runtime::{OrbitContextSample, ThrusterSample};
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
            "  (import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
            "  (memory (export \"memory\") 1)\n",
            "  (data (i32.const 0) \"wasm ok\")\n",
            "  (func (export \"cosmos:processor/guest#tick\")\n",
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
        let _ = session.world_mut().set_voxel_lazy(
            ground,
            cosmos_core::voxel::Voxel {
                material: surface_material,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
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
            compiled_cache: None,
            disk_pages: Vec::new(),
            running: true,
        }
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
        let _ = session.world_mut().set_voxel_lazy(
            hit,
            cosmos_core::voxel::Voxel {
                material: 5,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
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
            cosmos_core::voxel::Voxel {
                material: active_planet.surface_material,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
            cosmos_core::voxel::Voxel {
                material: active_planet.surface_material,
                ..cosmos_core::voxel::Voxel::VACUUM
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

        assert!(!session.break_target());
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
            cosmos_core::voxel::Voxel {
                material: active_planet.surface_material,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
                cosmos_core::voxel::Voxel {
                    material: active_planet.surface_material,
                    ..cosmos_core::voxel::Voxel::VACUUM
                },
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
                cosmos_core::voxel::Voxel {
                    material: active_planet.surface_material,
                    ..cosmos_core::voxel::Voxel::VACUUM
                },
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
            item_registry.clone(),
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
            cosmos_core::voxel::Voxel {
                material: active_planet.surface_material,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
            cosmos_core::voxel::Voxel {
                material: active_planet.surface_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
        let _ = session.world_mut().set_voxel_lazy(
            machine_pos,
            cosmos_core::voxel::Voxel {
                material: pump_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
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
        assert_eq!(machine.status, MachineStatus::Working);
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
            cosmos_core::voxel::Voxel {
                material: active_planet.surface_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let item_registry = items();
        let robot_item = item_id(&item_registry, "service_robot_unit");
        let furnace_item = item_id(&item_registry, "furnace_block");
        let material_registry = materials();
        let ore_material = material_registry.id_of("iron_ore").expect("ore material");
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            item_registry.clone(),
            material_registry,
            machines(),
            recipes(),
            achievements(),
        );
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
        for pos in [
            offset(origin, 0, 1, 0),
            machine_pos,
            offset(origin, 1, 1, 0),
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

        let _ = session.world_mut().set_voxel_lazy(
            ore_pos,
            cosmos_core::voxel::Voxel {
                material: ore_material,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );

        for _ in 0..4 {
            let _ = session.tick_world();
        }

        assert!(session.robot_id_at(robot_pos).is_none());
        let machine = session
            .machine_blocks
            .get(&machine_pos)
            .expect("machine block should exist");
        assert!(!machine.state.input_buffer.is_empty());
        assert_eq!(
            session.progress().progress_of(
                &cosmos_core::achievement::AchievementId::new("robot_engineer"),
                session.achievements()
            ),
            1
        );
    }

    #[test]
    fn furnace_loop_smelt_extract_and_unlocks_alchemist() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = world(&registry);
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let item_registry = items();
        let furnace_item = item_id(&item_registry, "furnace_block");
        let ore_item = item_id(&item_registry, "iron_ore_block");
        let fuel_item = item_id(&item_registry, "coal_chunk");
        let iron_material = materials().id_of("iron").expect("iron material");
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            item_registry.clone(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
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
        assert!(
            session
                .inventory
                .insert_stack(
                    &item_registry,
                    ItemStack {
                        item: ore_item,
                        count: 1,
                        durability: None,
                    },
                )
                .is_none()
        );
        assert!(
            session
                .inventory
                .insert_stack(
                    &item_registry,
                    ItemStack {
                        item: fuel_item,
                        count: 1,
                        durability: None,
                    },
                )
                .is_none()
        );
        let furnace_slot = session
            .inventory
            .slots()
            .iter()
            .position(|slot| slot.stack.map(|stack| stack.item) == Some(furnace_item))
            .expect("furnace slot");
        let ore_slot = session
            .inventory
            .slots()
            .iter()
            .position(|slot| slot.stack.map(|stack| stack.item) == Some(ore_item))
            .expect("ore slot");
        let fuel_slot = session
            .inventory
            .slots()
            .iter()
            .position(|slot| slot.stack.map(|stack| stack.item) == Some(fuel_item))
            .expect("fuel slot");
        session.quickbar[5] = furnace_slot;
        session.quickbar[6] = ore_slot;
        session.quickbar[7] = fuel_slot;
        session.quickbar[8] = 8;
        let origin = session.player_position();
        let support_pos = offset(origin, 0, 1, 0);
        let furnace_pos = offset(origin, 0, 2, 0);
        let extraction_pos = offset(origin, 0, 3, 0);
        for pos in [support_pos, furnace_pos, extraction_pos] {
            let _ = session
                .world_mut()
                .set_voxel_lazy(pos, cosmos_core::voxel::Voxel::VACUUM);
        }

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
        assert_eq!(session.world().voxels().get_voxel(furnace_pos).material, 6);

        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: furnace_pos,
                place: extraction_pos,
                face: Direction::PosY,
                material: 6,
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
            item_registry.clone(),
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
        let processor_pos = offset(origin, 0, 2, 0);
        let support_pos = offset(origin, 0, 1, 0);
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
                place: offset(origin, 0, 3, 0),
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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
            "def tick():\n    creatures = sensor.creatures({sensor_range})\n    display.print(str(len(creatures)))\n    display.print(creatures[0]['type'])\n",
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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let obstacle_pos = offset(processor_pos, 0, 0, 2);
        let _ = session.world_mut().set_voxel_lazy(
            obstacle_pos,
            cosmos_core::voxel::Voxel {
                material: 4,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );

        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer =
            "def tick():\n    display.print(str(sensor.distance()))\n".to_owned();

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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let crop_pos = offset(processor_pos, 1, 0, 0);
        let _ = session.world_mut().set_voxel_lazy(
            crop_pos,
            cosmos_core::voxel::Voxel {
                material: 3,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let (coord, local) = crop_pos.to_chunk_and_local();
        session.agriculture.insert(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    local,
                    CropState {
                        crop_id: 0,
                        resting_material: 2,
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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let crop_pos = offset(processor_pos, 1, 0, 0);
        let _ = session.world_mut().set_voxel_lazy(
            crop_pos,
            cosmos_core::voxel::Voxel {
                material: 3,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let (coord, local) = crop_pos.to_chunk_and_local();
        session.agriculture.insert(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    local,
                    CropState {
                        crop_id: 0,
                        resting_material: 2,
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
        session.set_script_editor_language(ScriptLanguage::Wasm);
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = concat!(
            "(module\n",
            "  (import \"cosmos:processor/agriculture\" \"soil-moisture\" (func $soil_moisture (param i32 i32 i32) (result f32)))\n",
            "  (import \"cosmos:processor/agriculture\" \"soil-nutrient\" (func $soil_nutrient (param i32 i32 i32) (result f32)))\n",
            "  (import \"cosmos:processor/agriculture\" \"crop-stage\" (func $crop_stage (param i32 i32 i32) (result i32)))\n",
            "  (import \"cosmos:processor/agriculture\" \"crop-harvestable\" (func $crop_harvestable (param i32 i32 i32) (result i32)))\n",
            "  (import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
            "  (memory (export \"memory\") 1)\n",
            "  (data (i32.const 0) \"agri-ok\")\n",
            "  (func (export \"cosmos:processor/guest#tick\")\n",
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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let harvest_pos = offset(processor_pos, 1, 0, 0);
        let plant_pos = offset(processor_pos, 2, 0, 0);
        let _ = session.world_mut().set_voxel_lazy(
            harvest_pos,
            cosmos_core::voxel::Voxel {
                material: 3,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let _ = session.world_mut().set_voxel_lazy(
            plant_pos,
            cosmos_core::voxel::Voxel {
                material: 2,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let (harvest_coord, harvest_local) = harvest_pos.to_chunk_and_local();
        let (_, plant_local) = plant_pos.to_chunk_and_local();
        session.agriculture.insert(
            harvest_coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    harvest_local,
                    CropState {
                        crop_id: 0,
                        resting_material: 2,
                        stage: 1,
                        progress: 0,
                        water_deficit: 0.0,
                        nutrient_deficit: 0.0,
                        harvestable: true,
                    },
                )]),
                soils: FxHashMap::from_iter([
                    (
                        harvest_local,
                        SoilState {
                            moisture: 0.4,
                            nutrient: 0.7,
                        },
                    ),
                    (
                        plant_local,
                        SoilState {
                            moisture: 0.5,
                            nutrient: 0.2,
                        },
                    ),
                ]),
            },
        );

        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = "def tick():\n    agri.harvest(1, 0, 0)\n    agri.plant(2, 0, 0, 2)\n    agri.fertilize(2, 0, 0)\n    display.print('agri-act')\n".to_owned();

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let editor = session
            .script_editor()
            .expect("processor editor should remain open");
        assert!(editor.running);
        assert!(editor.terminal.iter().any(|entry| entry.text == "agri-act"));
        assert_eq!(session.world_mut().get_voxel_lazy(harvest_pos).material, 2);
        assert_eq!(
            session.world_mut().get_voxel_lazy(plant_pos).material,
            2,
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
        assert_eq!(planted.resting_material, 2);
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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let harvest_pos = offset(processor_pos, 1, 0, 0);
        let plant_pos = offset(processor_pos, 2, 0, 0);
        let _ = session.world_mut().set_voxel_lazy(
            harvest_pos,
            cosmos_core::voxel::Voxel {
                material: 3,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let _ = session.world_mut().set_voxel_lazy(
            plant_pos,
            cosmos_core::voxel::Voxel {
                material: 2,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let (coord, harvest_local) = harvest_pos.to_chunk_and_local();
        let (_, plant_local) = plant_pos.to_chunk_and_local();
        session.agriculture.insert(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    harvest_local,
                    CropState {
                        crop_id: 0,
                        resting_material: 2,
                        stage: 1,
                        progress: 0,
                        water_deficit: 0.0,
                        nutrient_deficit: 0.0,
                        harvestable: true,
                    },
                )]),
                soils: FxHashMap::from_iter([
                    (
                        harvest_local,
                        SoilState {
                            moisture: 0.4,
                            nutrient: 0.7,
                        },
                    ),
                    (
                        plant_local,
                        SoilState {
                            moisture: 0.5,
                            nutrient: 0.2,
                        },
                    ),
                ]),
            },
        );

        assert!(session.open_processor_editor(processor_pos));
        session.set_script_editor_language(ScriptLanguage::Wasm);
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = concat!(
            "(module\n",
            "  (import \"cosmos:processor/agriculture\" \"harvest\" (func $harvest (param i32 i32 i32)))\n",
            "  (import \"cosmos:processor/agriculture\" \"plant\" (func $plant (param i32 i32 i32 i32)))\n",
            "  (import \"cosmos:processor/agriculture\" \"fertilize\" (func $fertilize (param i32 i32 i32)))\n",
            "  (import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
            "  (memory (export \"memory\") 1)\n",
            "  (data (i32.const 0) \"agri-act\")\n",
            "  (func (export \"cosmos:processor/guest#tick\")\n",
            "    i32.const 1\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    call $harvest\n",
            "    i32.const 2\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    i32.const 2\n",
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
        assert_eq!(session.world_mut().get_voxel_lazy(harvest_pos).material, 2);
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
        assert_eq!(planted.resting_material, 2);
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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let motor_pos = offset(processor_pos, 1, 0, 0);
        let piston_pos = offset(processor_pos, 2, 0, 0);
        session.mechanical_blocks.insert(
            motor_pos,
            MechanicalState {
                kind: MechanicalKind::Motor { max_rpm: 60.0 },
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
        editor.editor_buffer = "def tick():\n    motor.set_speed(1, 0, 0, 32.5)\n    piston.set_target(2, 0, 0, 3.0)\n    display.print('mech-ok')\n".to_owned();

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let editor = session
            .script_editor()
            .expect("processor editor should remain open");
        assert!(editor.running);
        assert!(editor.terminal.iter().any(|entry| entry.text == "mech-ok"));
        assert_eq!(
            session
                .mechanical_blocks
                .get(&motor_pos)
                .expect("motor state should exist")
                .target_value,
            32.5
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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let motor_pos = offset(processor_pos, 1, 0, 0);
        let piston_pos = offset(processor_pos, 2, 0, 0);
        session.mechanical_blocks.insert(
            motor_pos,
            MechanicalState {
                kind: MechanicalKind::Motor { max_rpm: 60.0 },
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
        editor.editor_buffer = concat!(
            "(module\n",
            "  (import \"cosmos:processor/motor\" \"set-speed\" (func $motor_set_speed (param i32 i32 i32 f32)))\n",
            "  (import \"cosmos:processor/piston\" \"set-target\" (func $piston_set_target (param i32 i32 i32 f32)))\n",
            "  (import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
            "  (memory (export \"memory\") 1)\n",
            "  (data (i32.const 0) \"mech-ok\")\n",
            "  (func (export \"cosmos:processor/guest#tick\")\n",
            "    i32.const 1\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    f32.const 32.5\n",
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
        )
        .to_owned();

        assert!(session.save_script_editor());
        assert!(session.start_script_editor());
        let _ = session.tick_world();

        let editor = session
            .script_editor()
            .expect("processor editor should remain open");
        assert!(editor.running);
        assert!(editor.terminal.iter().any(|entry| entry.text == "mech-ok"));
        assert_eq!(
            session
                .mechanical_blocks
                .get(&motor_pos)
                .expect("motor state should exist")
                .target_value,
            32.5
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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
                current_radius: 6800.0,
                mu: 398600.4418,
            },
        );

        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = "def tick():\n    current = orbit.current()\n    transfer = orbit.hohmann(12000.0)\n    display.print(f'{current[\"semi_major_axis\"]:.1f}')\n    display.print(str(transfer['burn1_dv'] > 0.0))\n    display.print(f'{orbit.circularize():.3f}')\n    thruster.set_power(0.75)\n".to_owned();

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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
                current_radius: 6800.0,
                mu: 398600.4418,
            },
        );

        assert!(session.open_processor_editor(processor_pos));
        session.set_script_editor_language(ScriptLanguage::Wasm);
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = concat!(
            "(module\n",
            "  (import \"cosmos:processor/thruster\" \"set-power\" (func $thruster_set_power (param f32)))\n",
            "  (import \"cosmos:processor/orbit\" \"current\" (func $orbit_current (param i32)))\n",
            "  (import \"cosmos:processor/orbit\" \"hohmann\" (func $orbit_hohmann (param f64 i32)))\n",
            "  (import \"cosmos:processor/orbit\" \"circularize\" (func $orbit_circularize (result f64)))\n",
            "  (import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
            "  (memory (export \"memory\") 1)\n",
            "  (data (i32.const 0) \"orbit-ok\")\n",
            "  (func (export \"cosmos:processor/guest#tick\")\n",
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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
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

        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = format!(
            "def tick():\n    items = container.list(1, 0, 0)\n    display.print(str(len(items)))\n    display.print(str(items[0]['material']))\n    display.print(str(items[0]['count']))\n    display.print(f'{{belt.speed(2, 0, 0):.1f}}')\n    display.print(str(container.insert(1, 0, 0, {ore_material}, 2)))\n    display.print(str(container.extract(1, 0, 0, {ore_material}, 3)))\n    sorter.set_filter(3, 0, 0, {ore_material})\n",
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
        assert!(terminal.iter().any(|entry| entry.text == "True"));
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

    #[test]
    fn wasm_script_controls_logistics_through_singleplayer_tick() {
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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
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

        assert!(session.open_processor_editor(processor_pos));
        session.set_script_editor_language(ScriptLanguage::Wasm);
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = format!(
            concat!(
                "(module\n",
                "  (import \"cosmos:processor/container\" \"list\" ",
                "(func $container_list (param i32 i32 i32 i32)))\n",
                "  (import \"cosmos:processor/container\" \"insert\" ",
                "(func $container_insert (param i32 i32 i32 i32 i32) (result i32)))\n",
                "  (import \"cosmos:processor/container\" \"extract\" ",
                "(func $container_extract (param i32 i32 i32 i32 i32) (result i32)))\n",
                "  (import \"cosmos:processor/belt\" \"speed\" ",
                "(func $belt_speed (param i32 i32 i32) (result f32)))\n",
                "  (import \"cosmos:processor/sorter\" \"set-filter\" ",
                "(func $sorter_set_filter (param i32 i32 i32 i32)))\n",
                "  (import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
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
                "  (func (export \"cosmos:processor/guest#tick\")\n",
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
            ore_material = ore_material,
        );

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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
            format!("def tick():\n    weapon.target_nearest_creature({sensor_range})\n");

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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
        editor.editor_buffer =
            format!("def tick():\n    weapon.target_creature({target_id})\n    weapon.fire()\n");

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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let furnace_material = session
            .materials
            .id_of("furnace")
            .expect("furnace material");
        let machine_pos = offset(processor_pos, 1, 0, 0);
        let _ = session.world_mut().set_voxel_lazy(
            machine_pos,
            cosmos_core::voxel::Voxel {
                material: furnace_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let mut machine = session.default_machine_state(machine_pos, furnace_material);
        machine.state.set_recipe(None);
        session.machine_blocks.insert(machine_pos, machine);

        assert!(session.open_processor_editor(processor_pos));
        let editor = session
            .script_editor_mut()
            .expect("processor editor should remain open");
        editor.editor_buffer = "def tick():\n    if machine.recipe(1, 0, 0) == '':\n        machine.set_recipe(1, 0, 0, 'iron_ingot')\n    else:\n        display.print(machine.recipe(1, 0, 0))\n".to_owned();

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
        assert!(terminal.iter().any(|entry| entry.text == "iron_ingot"));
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

        session.apply_server_packet(&ServerPacket::PlayerLeft {
            player: ally.clone(),
        });
        assert_eq!(session.player_roster(), vec![lex.clone()]);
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
        assert!(session.drain_packets().is_empty());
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
            position: cosmos_net::Vec3Wire::new(before.x as f32, before.y as f32, before.z as f32),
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
            position: cosmos_net::Vec3Wire::new(before.x as f32, before.y as f32, before.z as f32),
        });
        session.apply_server_packet(&ServerPacket::EntityUpdate {
            player: PlayerId(22),
            position: cosmos_net::Vec3Wire::new(
                (before.x + 1) as f32,
                before.y as f32,
                before.z as f32,
            ),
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
            cosmos_core::voxel::Voxel {
                material: active_planet.surface_material,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
        assert!(session.drain_packets().is_empty());
        assert_eq!(
            session.drain_client_packets(),
            vec![ClientPacket::RemoveVoxel { pos: target_pos }]
        );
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
            cosmos_core::voxel::Voxel {
                material: active_planet.surface_material,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
        assert!(session.drain_packets().is_empty());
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
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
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
        assert!(session.drain_packets().is_empty());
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
            cosmos_core::voxel::Voxel {
                material: 9,
                temperature: 333,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );

        session.apply_server_packet(&ServerPacket::ChunkData(
            cosmos_net::ChunkDataPacket::encode_chunk(&chunk).expect("encode remote chunk"),
        ));
        assert_eq!(session.world().voxels().get_voxel(target).material, 9);

        session.apply_server_packet(&ServerPacket::VoxelChange(cosmos_net::VoxelChange {
            pos: target,
            material: 12,
        }));
        assert_eq!(session.world().voxels().get_voxel(target).material, 12);

        session.apply_server_packet(&ServerPacket::VoxelChange(cosmos_net::VoxelChange {
            pos: target,
            material: 0,
        }));
        assert_eq!(session.world().voxels().get_voxel(target).material, 0);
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
        let def = session.find_creature_def(&species_name).clone();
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
            drops: def.drops.clone(),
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
        assert!(session.drain_packets().is_empty());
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
            "def tick():\n    disk.write(9, b'ore')\n    data = disk.read(9)\n    if data == b'ore':\n        display.print('ore')\n",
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
}
