//! 16-channel signal networks, parallel disconnected-subgraph BFS attenuation, and
//! logic gate, sensor, timer, and actuator evaluation.

use std::collections::VecDeque;

use petgraph::unionfind::UnionFind;
use rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::signal::{
    ActuatorKind, GateKind, SensorKind, SignalBehavior, SignalChannel, SignalStrength,
};
use cosmos_simulate::{ActiveChunks, SimKind};
use cosmos_voxel::VoxelWorld;

use crate::agriculture::compute_light_at;

/// Number of independent signal channels per wire voxel (`0..=15`).
pub const SIGNAL_CHANNEL_COUNT: usize = 16;

/// Maximum 4-bit signal strength (`15`).
pub const MAX_SIGNAL_STRENGTH: SignalStrength = 15;

/// Legacy single-channel signal summary retained for probe/script snapshot compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignalVoxelState {
    /// Active signal channel (`0..=15`).
    pub channel: SignalChannel,
    /// Signal strength (`0..=15`).
    pub strength: SignalStrength,
}

/// Configuration for a logic gate's output orientation and optional channel filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateConfig {
    /// Face toward which the evaluated output signal is emitted.
    pub output_dir: Direction,
    /// Optional single channel filter (`None` evaluates all 16 channels independently).
    pub channel: Option<SignalChannel>,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            output_dir: Direction::PosX,
            channel: None,
        }
    }
}

/// Configuration for a world-state sensor block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensorConfig {
    /// Channel (`0..=15`) on which the sensor outputs its reading.
    pub channel: SignalChannel,
    /// Lower threshold for temperature/pressure normalization.
    pub min_threshold: f32,
    /// Upper threshold for temperature/pressure normalization.
    pub max_threshold: f32,
    /// Detection radius in metres for `EntityDetect`.
    pub range_m: f32,
}

impl Default for SensorConfig {
    fn default() -> Self {
        Self {
            channel: 0,
            min_threshold: 273.15,
            max_threshold: 423.15,
            range_m: 8.0,
        }
    }
}

/// Configuration for a signal-driven actuator block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActuatorConfig {
    /// Optional channel filter (`None` uses the maximum strength across all 16 channels).
    pub channel: Option<SignalChannel>,
    /// Maximum emissive radiance for `ActuatorKind::Lamp` at strength `15`.
    pub max_emission: f32,
}

impl Default for ActuatorConfig {
    fn default() -> Self {
        Self {
            channel: None,
            max_emission: 2.0,
        }
    }
}

/// Runtime timer state for a periodic pulse emitter (`SignalBehavior::Timer`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimerState {
    /// Pulse period in ticks (`>= 1`).
    pub period_ticks: u32,
    /// Current tick counter modulo `period_ticks`.
    pub elapsed_ticks: u32,
    /// Output signal channel (`0..=15`).
    pub channel: SignalChannel,
    /// Whether the timer is emitting a pulse on the current tick.
    pub pulsing: bool,
}

impl TimerState {
    /// Creates a new timer with period `period_ticks.max(1)` on `channel`.
    #[must_use]
    pub const fn new(period_ticks: u32, channel: SignalChannel) -> Self {
        Self {
            period_ticks: if period_ticks == 0 { 1 } else { period_ticks },
            elapsed_ticks: 0,
            channel,
            pulsing: false,
        }
    }
}

/// Latched state of an evaluated signal actuator block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActuatorState {
    /// Actuator archetype.
    pub kind: ActuatorKind,
    /// Last signal strength received (`0..=15`).
    pub last_strength: SignalStrength,
    /// Whether the actuator is active (`last_strength > 0`).
    pub active: bool,
    /// Normalized intensity/fraction (`0.0..=1.0`).
    pub value: f32,
    /// Rising-edge trigger counter (used by `Dispenser`).
    pub trigger_count: u64,
}

/// Event emitted when an actuator changes state or triggers on a rising signal edge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SignalActuatorEvent {
    /// Piston signal command updated.
    Piston {
        /// Actuator block position.
        pos: WorldPos,
        /// Signal strength (`0..=15`).
        strength: SignalStrength,
    },
    /// Motor signal command updated.
    Motor {
        /// Actuator block position.
        pos: WorldPos,
        /// Signal strength (`0..=15`).
        strength: SignalStrength,
    },
    /// Fluid valve aperture updated.
    Valve {
        /// Actuator block position.
        pos: WorldPos,
        /// Whether the valve is open (`strength > 0`).
        open: bool,
        /// Normalized open fraction (`0.0..=1.0`).
        flow_fraction: f32,
    },
    /// Signal lamp emission updated.
    Lamp {
        /// Actuator block position.
        pos: WorldPos,
        /// Whether the lamp is lit.
        active: bool,
        /// Emissive radiance multiplier.
        emission: f32,
    },
    /// Dispenser triggered on a rising edge (`0 -> >0`).
    Dispenser {
        /// Actuator block position.
        pos: WorldPos,
        /// Signal strength (`1..=15`).
        strength: SignalStrength,
    },
}

/// External world observations supplied to `SensorKind` evaluations.
#[derive(Debug)]
pub struct SignalWorldInputs<'a> {
    /// World positions of nearby actors/entities for `EntityDetect`.
    pub entity_positions: &'a [WorldPos],
    /// Item counts keyed by world position for `ItemDetect`.
    pub item_counts: &'a FxHashMap<WorldPos, u32>,
    /// Optional planet center for radial `+r_hat` sky light queries.
    pub planet_center: Option<WorldPos>,
    /// Ambient sky illumination (`0.0..=1.0`).
    pub sky_light: f32,
}

impl SignalWorldInputs<'_> {
    /// Constructs world inputs with `sky_light` and empty entity/item tables.
    #[must_use]
    pub fn with_sky_light(sky_light: f32) -> Self {
        Self {
            entity_positions: &[],
            item_counts: empty_item_counts(),
            planet_center: None,
            sky_light,
        }
    }
}

impl Default for SignalWorldInputs<'_> {
    fn default() -> Self {
        Self::with_sky_light(1.0)
    }
}

fn empty_item_counts() -> &'static FxHashMap<WorldPos, u32> {
    static EMPTY: std::sync::OnceLock<FxHashMap<WorldPos, u32>> = std::sync::OnceLock::new();
    EMPTY.get_or_init(|| FxHashMap::with_hasher(FxBuildHasher))
}

/// Summary statistics and actuator events produced by a signal network tick.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct SignalStepStats {
    /// Number of disconnected wire subgraphs processed in parallel.
    pub subgraphs_processed: usize,
    /// Number of energized wire voxels with at least one active channel.
    pub active_wires: usize,
    /// Number of logic gates evaluated.
    pub gates_evaluated: usize,
    /// Number of world sensors evaluated.
    pub sensors_evaluated: usize,
    /// Number of timers that emitted a pulse this tick.
    pub timers_pulsed: usize,
    /// Deterministic list of actuator state-change/trigger events.
    pub actuator_events: Vec<SignalActuatorEvent>,
    /// Updated lamp emission map for this tick.
    pub lamp_emissions: FxHashMap<WorldPos, f32>,
}

/// Authoritative 16-channel signal network state across loaded chunks.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct SignalNetworkState {
    /// Compatibility single-channel summary view keyed by world position.
    pub voxels: FxHashMap<WorldPos, SignalVoxelState>,
    /// Full 16-channel strengths (`0..=15`) per participating voxel.
    pub channels: FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
    /// Explicit per-channel source overrides (e.g. switches or script writes).
    pub sources: FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
    /// Per-gate directional/channel configuration.
    pub gate_configs: FxHashMap<WorldPos, GateConfig>,
    /// Per-sensor threshold and channel configuration.
    pub sensor_configs: FxHashMap<WorldPos, SensorConfig>,
    /// Per-actuator channel and lamp emission configuration.
    pub actuator_configs: FxHashMap<WorldPos, ActuatorConfig>,
    /// Runtime state for timer blocks.
    pub timers: FxHashMap<WorldPos, TimerState>,
    /// Per-channel SR-latch memory for `GateKind::Latch` blocks.
    pub latches: FxHashMap<WorldPos, [bool; SIGNAL_CHANNEL_COUNT]>,
    /// Last evaluated actuator states.
    pub actuator_states: FxHashMap<WorldPos, ActuatorState>,
    /// Current dynamic lamp emission overrides keyed by world position.
    pub lamp_emissions: FxHashMap<WorldPos, f32>,
}

impl SignalNetworkState {
    /// Returns the signal strength on `channel` (`0..=15`) at `pos`.
    #[must_use]
    pub fn channel_strength(&self, pos: WorldPos, channel: SignalChannel) -> SignalStrength {
        let Some(index) = channel_index(channel) else {
            return 0;
        };
        if let Some(ch) = self.channels.get(&pos) {
            return ch[index];
        }
        self.voxels
            .get(&pos)
            .filter(|state| state.channel == channel)
            .map_or(0, |state| state.strength)
    }

    /// Returns all 16 independent channel strengths at `pos`.
    #[must_use]
    pub fn channels_at(&self, pos: WorldPos) -> [SignalStrength; SIGNAL_CHANNEL_COUNT] {
        if let Some(ch) = self.channels.get(&pos) {
            return *ch;
        }
        let mut out = [0; SIGNAL_CHANNEL_COUNT];
        if let Some(state) = self.voxels.get(&pos)
            && let Some(idx) = channel_index(state.channel)
        {
            out[idx] = state.strength;
        }
        out
    }

    /// Sets `channel` strength at `pos`, clamped to `0..=15`.
    pub fn set_channel(&mut self, pos: WorldPos, channel: SignalChannel, strength: SignalStrength) {
        let Some(idx) = channel_index(channel) else {
            return;
        };
        let clamped = strength.min(MAX_SIGNAL_STRENGTH);
        let entry = self
            .channels
            .entry(pos)
            .or_insert([0; SIGNAL_CHANNEL_COUNT]);
        entry[idx] = clamped;
        self.sync_legacy_voxel(pos);
    }

    /// Configures an explicit per-channel signal source override at `pos`.
    pub fn configure_source(
        &mut self,
        pos: WorldPos,
        channel: SignalChannel,
        strength: SignalStrength,
    ) {
        let Some(idx) = channel_index(channel) else {
            return;
        };
        let clamped = strength.min(MAX_SIGNAL_STRENGTH);
        let entry = self.sources.entry(pos).or_insert([0; SIGNAL_CHANNEL_COUNT]);
        entry[idx] = clamped;
        self.set_channel(pos, channel, clamped);
    }

    /// Removes any explicit source override at `pos`.
    pub fn clear_source(&mut self, pos: WorldPos) {
        self.sources.remove(&pos);
    }

    /// Configures a logic gate at `pos`.
    pub fn configure_gate(&mut self, pos: WorldPos, config: GateConfig) {
        self.gate_configs.insert(pos, config);
    }

    /// Configures a sensor at `pos`.
    pub fn configure_sensor(&mut self, pos: WorldPos, config: SensorConfig) {
        self.sensor_configs.insert(pos, config);
    }

    /// Configures an actuator at `pos`.
    pub fn configure_actuator(&mut self, pos: WorldPos, config: ActuatorConfig) {
        self.actuator_configs.insert(pos, config);
    }

    /// Configures a periodic timer at `pos` pulsing on `channel`.
    pub fn configure_timer(&mut self, pos: WorldPos, period_ticks: u32, channel: SignalChannel) {
        self.timers
            .insert(pos, TimerState::new(period_ticks, channel));
    }

    fn sync_legacy_voxel(&mut self, pos: WorldPos) {
        let Some(channels) = self.channels.get(&pos) else {
            self.voxels.remove(&pos);
            return;
        };
        let mut best_channel = 0u8;
        let mut best_strength = 0u8;
        for (idx, &strength) in channels.iter().enumerate() {
            if strength > best_strength {
                best_strength = strength;
                best_channel = u8::try_from(idx).unwrap_or(15);
            }
        }
        if best_strength == 0 {
            if let Some(existing) = self.voxels.get_mut(&pos) {
                existing.strength = 0;
            }
        } else {
            self.voxels.insert(
                pos,
                SignalVoxelState {
                    channel: best_channel,
                    strength: best_strength,
                },
            );
        }
    }
}

/// Evaluates signals across all `SimKind::Signal` active chunks in `active_chunks`.
pub fn step_signals_active(
    state: &mut SignalNetworkState,
    world: &VoxelWorld,
    active_chunks: &ActiveChunks,
    materials: &MaterialRegistry,
    inputs: &SignalWorldInputs<'_>,
) -> SignalStepStats {
    let mut active = active_chunks.iter(SimKind::Signal).collect::<Vec<_>>();
    active.sort_by_key(|coord| (coord.x, coord.y, coord.z));
    step_signals(state, world, &active, materials, inputs)
}

/// Evaluates one 20 Hz signal network tick across `active_chunks`.
///
/// Disconnected wire subgraphs are solved in parallel via `rayon::par_iter` BFS with 1-per-hop
/// channel attenuation, followed by deterministic evaluation of timers, sensors, gates, and
/// actuator dispatches.
pub fn step_signals(
    state: &mut SignalNetworkState,
    world: &VoxelWorld,
    active_chunks: &[ChunkCoord],
    materials: &MaterialRegistry,
    inputs: &SignalWorldInputs<'_>,
) -> SignalStepStats {
    let nodes = collect_signal_nodes(state, world, active_chunks, materials);
    if nodes.is_empty() {
        return SignalStepStats::default();
    }

    let mut base_emitters = collect_base_emitters(state, &nodes);
    for (pos, behavior) in &nodes {
        if matches!(behavior, SignalBehavior::Gate(_))
            && let Some(prev) = state.channels.get(pos)
        {
            base_emitters.insert(*pos, *prev);
        }
    }

    let (pass1_channels, subgraphs_processed) = propagate_wire_subgraphs(&nodes, &base_emitters);
    let mut step_stats = SignalStepStats {
        subgraphs_processed,
        ..SignalStepStats::default()
    };

    let mut sorted_positions = nodes.keys().copied().collect::<Vec<_>>();
    sorted_positions.sort_by_key(|pos| (pos.x, pos.y, pos.z));

    let mut dynamic_emitters = collect_base_emitters(state, &nodes);
    let gate_outputs = evaluate_dynamic_nodes(
        state,
        &sorted_positions,
        &nodes,
        &pass1_channels,
        world,
        materials,
        inputs,
        &mut dynamic_emitters,
        &mut step_stats,
    );

    let (mut final_channels, pass2_subgraphs) =
        propagate_wire_subgraphs_with_directional_gates(&nodes, &dynamic_emitters, &gate_outputs);
    step_stats.subgraphs_processed = step_stats.subgraphs_processed.max(pass2_subgraphs);
    step_stats.active_wires = count_active_wires(&nodes, &final_channels);

    evaluate_actuators_pass(
        state,
        &sorted_positions,
        &nodes,
        &dynamic_emitters,
        &mut final_channels,
        &mut step_stats,
    );

    for (pos, channels) in final_channels {
        state.channels.insert(pos, channels);
        state.sync_legacy_voxel(pos);
    }

    step_stats
}

#[allow(clippy::too_many_arguments)]
fn evaluate_dynamic_nodes(
    state: &mut SignalNetworkState,
    sorted_positions: &[WorldPos],
    nodes: &FxHashMap<WorldPos, SignalBehavior>,
    pass1_channels: &FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    inputs: &SignalWorldInputs<'_>,
    dynamic_emitters: &mut FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
    step_stats: &mut SignalStepStats,
) -> Vec<(WorldPos, Direction, [SignalStrength; SIGNAL_CHANNEL_COUNT])> {
    let mut gate_outputs = Vec::new();
    for &pos in sorted_positions {
        match nodes[&pos] {
            SignalBehavior::Timer { period_ticks } => {
                let timer = state
                    .timers
                    .entry(pos)
                    .or_insert_with(|| TimerState::new(period_ticks, 0));
                timer.period_ticks = period_ticks.max(1);
                timer.elapsed_ticks = (timer.elapsed_ticks + 1) % timer.period_ticks;
                timer.pulsing = timer.elapsed_ticks == 0;
                let mut out = [0; SIGNAL_CHANNEL_COUNT];
                if timer.pulsing {
                    if let Some(idx) = channel_index(timer.channel) {
                        out[idx] = MAX_SIGNAL_STRENGTH;
                    }
                    step_stats.timers_pulsed += 1;
                }
                dynamic_emitters.insert(pos, out);
            }
            SignalBehavior::Sensor(kind) => {
                let config = state.sensor_configs.get(&pos).copied().unwrap_or_default();
                let strength = evaluate_sensor(kind, pos, world, materials, inputs, config);
                let mut out = [0; SIGNAL_CHANNEL_COUNT];
                if let Some(idx) = channel_index(config.channel) {
                    out[idx] = strength;
                }
                dynamic_emitters.insert(pos, out);
                step_stats.sensors_evaluated += 1;
            }
            SignalBehavior::Gate(kind) => {
                let config = state.gate_configs.get(&pos).copied().unwrap_or_default();
                let output =
                    evaluate_gate(kind, pos, config, nodes, pass1_channels, &mut state.latches);
                dynamic_emitters.insert(pos, output);
                gate_outputs.push((pos, config.output_dir, output));
                step_stats.gates_evaluated += 1;
            }
            _ => {}
        }
    }
    gate_outputs
}

fn count_active_wires(
    nodes: &FxHashMap<WorldPos, SignalBehavior>,
    channels: &FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
) -> usize {
    nodes
        .iter()
        .filter(|(pos, behavior)| {
            matches!(behavior, SignalBehavior::Wire { .. })
                && channels
                    .get(pos)
                    .is_some_and(|ch| ch.iter().any(|&strength| strength > 0))
        })
        .count()
}

fn evaluate_actuators_pass(
    state: &mut SignalNetworkState,
    sorted_positions: &[WorldPos],
    nodes: &FxHashMap<WorldPos, SignalBehavior>,
    dynamic_emitters: &FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
    final_channels: &mut FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
    step_stats: &mut SignalStepStats,
) {
    for &pos in sorted_positions {
        let channels = final_channels
            .get(&pos)
            .copied()
            .unwrap_or_else(|| dynamic_emitters.get(&pos).copied().unwrap_or([0; 16]));
        final_channels.insert(pos, channels);

        if let SignalBehavior::Actuator(kind) = nodes[&pos] {
            let config = state
                .actuator_configs
                .get(&pos)
                .copied()
                .unwrap_or_default();
            let strength = read_actuator_strength(pos, config.channel, nodes, final_channels);
            if let Some(event) = update_actuator(
                state,
                pos,
                kind,
                strength,
                config,
                &mut step_stats.lamp_emissions,
            ) {
                step_stats.actuator_events.push(event);
            }
        }
    }
}

const fn channel_index(channel: SignalChannel) -> Option<usize> {
    let idx = channel as usize;
    if idx < SIGNAL_CHANNEL_COUNT {
        Some(idx)
    } else {
        None
    }
}

const fn neighbor_pos(pos: WorldPos, dir: Direction) -> WorldPos {
    let (dx, dy, dz) = dir.offset();
    WorldPos {
        x: pos.x + dx as i64,
        y: pos.y + dy as i64,
        z: pos.z + dz as i64,
    }
}

fn collect_signal_nodes(
    state: &SignalNetworkState,
    world: &VoxelWorld,
    active_chunks: &[ChunkCoord],
    materials: &MaterialRegistry,
) -> FxHashMap<WorldPos, SignalBehavior> {
    let mut nodes = FxHashMap::default();
    let active_set: FxHashSet<ChunkCoord> = active_chunks.iter().copied().collect();

    for &coord in active_chunks {
        let Some(chunk) = world.get_chunk(coord) else {
            continue;
        };
        for index in 0..CHUNK_VOLUME {
            let local = LocalPos::from_index(index);
            let mat = chunk.get(local).material;
            if mat == 0 {
                continue;
            }
            let Some(def) = materials.get(mat) else {
                continue;
            };
            if def.signal != SignalBehavior::None {
                nodes.insert(coord.to_world_pos(local), def.signal);
            }
        }
    }

    for (&pos, voxel_state) in &state.voxels {
        let (coord, _) = pos.to_chunk_and_local();
        if active_set.contains(&coord) && voxel_state.strength > 0 {
            nodes.entry(pos).or_insert_with(|| SignalBehavior::Source {
                strength: voxel_state.strength.min(MAX_SIGNAL_STRENGTH),
            });
        }
    }
    for &pos in state.sources.keys() {
        let (coord, _) = pos.to_chunk_and_local();
        if active_set.contains(&coord) {
            nodes.entry(pos).or_insert(SignalBehavior::Source {
                strength: MAX_SIGNAL_STRENGTH,
            });
        }
    }

    nodes
}

fn collect_base_emitters(
    state: &SignalNetworkState,
    nodes: &FxHashMap<WorldPos, SignalBehavior>,
) -> FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]> {
    let mut emitters = FxHashMap::default();

    for (&pos, &behavior) in nodes {
        let mut ch = state.sources.get(&pos).map_or_else(
            || {
                let mut base = [0u8; SIGNAL_CHANNEL_COUNT];
                if let SignalBehavior::Source { strength } = behavior {
                    base[0] = strength.min(MAX_SIGNAL_STRENGTH);
                }
                base
            },
            |override_ch| override_ch.map(|v| v.min(MAX_SIGNAL_STRENGTH)),
        );
        if let Some(legacy) = state.voxels.get(&pos)
            && matches!(behavior, SignalBehavior::Source { .. })
            && let Some(idx) = channel_index(legacy.channel)
            && !state.sources.contains_key(&pos)
            && !state.channels.contains_key(&pos)
        {
            ch[idx] = ch[idx].max(legacy.strength.min(MAX_SIGNAL_STRENGTH));
        }
        if ch.iter().any(|&v| v > 0) {
            emitters.insert(pos, ch);
        }
    }

    emitters
}

fn propagate_wire_subgraphs(
    nodes: &FxHashMap<WorldPos, SignalBehavior>,
    emitters: &FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
) -> (
    FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
    usize,
) {
    propagate_wire_subgraphs_with_directional_gates(nodes, emitters, &[])
}

fn propagate_wire_subgraphs_with_directional_gates(
    nodes: &FxHashMap<WorldPos, SignalBehavior>,
    emitters: &FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
    gate_outputs: &[(WorldPos, Direction, [SignalStrength; SIGNAL_CHANNEL_COUNT])],
) -> (
    FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
    usize,
) {
    let mut result = FxHashMap::default();
    for (&pos, &ch) in emitters {
        result.insert(pos, ch);
    }

    let subgraphs = partition_wire_subgraphs(nodes);
    if subgraphs.is_empty() {
        return (result, 0);
    }

    let gate_output_map: FxHashMap<WorldPos, (Direction, [SignalStrength; SIGNAL_CHANNEL_COUNT])> =
        gate_outputs
            .iter()
            .map(|&(pos, dir, ch)| (pos, (dir, ch)))
            .collect();

    let subgraph_count = subgraphs.len();
    let solved_subgraphs: Vec<Vec<(WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT])>> = subgraphs
        .par_iter()
        .map(|subgraph_wires| {
            solve_wire_subgraph_bfs(subgraph_wires, nodes, emitters, &gate_output_map)
        })
        .collect();

    for items in solved_subgraphs {
        for (pos, ch) in items {
            result.insert(pos, ch);
        }
    }

    (result, subgraph_count)
}

fn partition_wire_subgraphs(nodes: &FxHashMap<WorldPos, SignalBehavior>) -> Vec<Vec<WorldPos>> {
    let mut wire_positions = nodes
        .iter()
        .filter_map(|(&pos, &behavior)| {
            matches!(behavior, SignalBehavior::Wire { .. }).then_some(pos)
        })
        .collect::<Vec<_>>();
    wire_positions.sort_by_key(|pos| (pos.x, pos.y, pos.z));
    if wire_positions.is_empty() {
        return Vec::new();
    }

    let index_by_pos = wire_positions
        .iter()
        .enumerate()
        .map(|(i, &pos)| (pos, i))
        .collect::<FxHashMap<_, _>>();
    let mut uf = UnionFind::new(wire_positions.len());

    for (i, &pos) in wire_positions.iter().enumerate() {
        for dir in Direction::all() {
            if let Some(&j) = index_by_pos.get(&neighbor_pos(pos, dir)) {
                uf.union(i, j);
            }
        }
    }

    let mut groups: FxHashMap<usize, Vec<WorldPos>> = FxHashMap::default();
    for (i, &pos) in wire_positions.iter().enumerate() {
        groups.entry(uf.find(i)).or_default().push(pos);
    }

    let mut subgraphs: Vec<Vec<WorldPos>> = groups.into_values().collect();
    subgraphs.sort_by_key(|g| (g[0].x, g[0].y, g[0].z));
    subgraphs
}

fn solve_wire_subgraph_bfs(
    subgraph_wires: &[WorldPos],
    nodes: &FxHashMap<WorldPos, SignalBehavior>,
    emitters: &FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
    gate_output_map: &FxHashMap<WorldPos, (Direction, [SignalStrength; SIGNAL_CHANNEL_COUNT])>,
) -> Vec<(WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT])> {
    let wire_set: FxHashSet<WorldPos> = subgraph_wires.iter().copied().collect();
    let mut local_strengths: FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]> =
        subgraph_wires
            .iter()
            .map(|&pos| (pos, [0; SIGNAL_CHANNEL_COUNT]))
            .collect();
    let mut queue: VecDeque<(WorldPos, usize, SignalStrength)> = VecDeque::new();

    for &wire_pos in subgraph_wires {
        let max_ch = wire_max_channels(nodes, wire_pos);
        for dir in Direction::all() {
            let nb = neighbor_pos(wire_pos, dir);
            if wire_set.contains(&nb) {
                continue;
            }
            if let Some((gate_out_dir, gate_ch)) = gate_output_map.get(&nb) {
                if neighbor_pos(nb, *gate_out_dir) == wire_pos {
                    seed_wire_channels(
                        wire_pos,
                        gate_ch,
                        max_ch,
                        0,
                        &mut local_strengths,
                        &mut queue,
                    );
                }
                continue;
            }
            if matches!(nodes.get(&nb), Some(SignalBehavior::Gate(_))) {
                continue;
            }
            if let Some(src_ch) = emitters.get(&nb) {
                seed_wire_channels(
                    wire_pos,
                    src_ch,
                    max_ch,
                    1,
                    &mut local_strengths,
                    &mut queue,
                );
            }
        }
    }

    while let Some((pos, ch, strength)) = queue.pop_front() {
        let next_strength = strength.saturating_sub(1);
        if next_strength == 0 {
            continue;
        }
        for dir in Direction::all() {
            let nb = neighbor_pos(pos, dir);
            if !wire_set.contains(&nb) || ch >= wire_max_channels(nodes, nb) {
                continue;
            }
            let entry = local_strengths.get_mut(&nb).expect("wire present");
            if next_strength > entry[ch] {
                entry[ch] = next_strength;
                queue.push_back((nb, ch, next_strength));
            }
        }
    }

    let mut out = local_strengths.into_iter().collect::<Vec<_>>();
    out.sort_by_key(|(pos, _)| (pos.x, pos.y, pos.z));
    out
}

fn wire_max_channels(nodes: &FxHashMap<WorldPos, SignalBehavior>, pos: WorldPos) -> usize {
    match nodes.get(&pos) {
        Some(SignalBehavior::Wire { max_channels }) => {
            usize::from(*max_channels).min(SIGNAL_CHANNEL_COUNT)
        }
        _ => SIGNAL_CHANNEL_COUNT,
    }
}

fn seed_wire_channels(
    wire_pos: WorldPos,
    source_channels: &[SignalStrength; SIGNAL_CHANNEL_COUNT],
    max_ch: usize,
    attenuation: u8,
    local_strengths: &mut FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
    queue: &mut VecDeque<(WorldPos, usize, SignalStrength)>,
) {
    for (ch, &val) in source_channels.iter().enumerate().take(max_ch) {
        let seeded = val.saturating_sub(attenuation);
        if seeded > 0 {
            let entry = local_strengths.get_mut(&wire_pos).expect("wire present");
            if seeded > entry[ch] {
                entry[ch] = seeded;
                queue.push_back((wire_pos, ch, seeded));
            }
        }
    }
}

fn evaluate_gate(
    kind: GateKind,
    pos: WorldPos,
    config: GateConfig,
    nodes: &FxHashMap<WorldPos, SignalBehavior>,
    channels: &FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
    latches: &mut FxHashMap<WorldPos, [bool; SIGNAL_CHANNEL_COUNT]>,
) -> [SignalStrength; SIGNAL_CHANNEL_COUNT] {
    let input_dirs = Direction::all()
        .into_iter()
        .filter(|&d| d != config.output_dir)
        .collect::<Vec<_>>();
    let rear_dir = opposite_direction(config.output_dir);
    let side_dirs = input_dirs
        .iter()
        .copied()
        .filter(|&d| d != rear_dir)
        .collect::<Vec<_>>();

    let mut out = [0u8; SIGNAL_CHANNEL_COUNT];
    let latch_entry = latches.entry(pos).or_insert([false; SIGNAL_CHANNEL_COUNT]);

    for (ch, out_slot) in out.iter_mut().enumerate() {
        if let Some(only_ch) = config.channel
            && usize::from(only_ch) != ch
        {
            continue;
        }
        let connected_inputs = input_dirs
            .iter()
            .filter_map(|&dir| {
                let nb = neighbor_pos(pos, dir);
                nodes
                    .contains_key(&nb)
                    .then(|| channels.get(&nb).map_or(0, |arr| arr[ch]))
            })
            .collect::<Vec<_>>();

        *out_slot = match kind {
            GateKind::And => {
                if connected_inputs.len() >= 2 && connected_inputs.iter().all(|&s| s > 0) {
                    MAX_SIGNAL_STRENGTH
                } else {
                    0
                }
            }
            GateKind::Or => {
                if connected_inputs.iter().any(|&s| s > 0) {
                    MAX_SIGNAL_STRENGTH
                } else {
                    0
                }
            }
            GateKind::Not => {
                if connected_inputs.iter().any(|&s| s > 0) {
                    0
                } else {
                    MAX_SIGNAL_STRENGTH
                }
            }
            GateKind::Xor => {
                if connected_inputs.iter().filter(|&&s| s > 0).count() % 2 == 1 {
                    MAX_SIGNAL_STRENGTH
                } else {
                    0
                }
            }
            GateKind::Latch => {
                let set_val = channels
                    .get(&neighbor_pos(pos, rear_dir))
                    .map_or(0, |arr| arr[ch]);
                let reset_val = side_dirs
                    .iter()
                    .filter_map(|&d| channels.get(&neighbor_pos(pos, d)).map(|arr| arr[ch]))
                    .max()
                    .unwrap_or(0);
                if reset_val > 0 {
                    latch_entry[ch] = false;
                } else if set_val > 0 {
                    latch_entry[ch] = true;
                }
                if latch_entry[ch] {
                    MAX_SIGNAL_STRENGTH
                } else {
                    0
                }
            }
            GateKind::Comparator => {
                let rear_val = channels
                    .get(&neighbor_pos(pos, rear_dir))
                    .map_or(0, |arr| arr[ch]);
                let side_max = side_dirs
                    .iter()
                    .filter_map(|&d| channels.get(&neighbor_pos(pos, d)).map(|arr| arr[ch]))
                    .max()
                    .unwrap_or(0);
                if rear_val >= side_max {
                    rear_val.min(MAX_SIGNAL_STRENGTH)
                } else {
                    0
                }
            }
        };
    }

    out
}

fn evaluate_sensor(
    kind: SensorKind,
    pos: WorldPos,
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    inputs: &SignalWorldInputs<'_>,
    config: SensorConfig,
) -> SignalStrength {
    match kind {
        SensorKind::Temperature => {
            let temp = world.get_voxel(pos).temperature_kelvin();
            map_range_to_signal(temp, config.min_threshold, config.max_threshold)
        }
        SensorKind::Light => {
            let sky = if inputs.sky_light == 0.0 {
                1.0
            } else {
                inputs.sky_light
            };
            let light =
                compute_light_at(world, pos, materials, inputs.planet_center, sky, 8, 4, 0.1);
            float_to_signal_strength(light * f32::from(MAX_SIGNAL_STRENGTH))
        }
        SensorKind::Pressure => {
            let pressure = world.get_voxel(pos).pressure_pascal();
            let max_p = if config.max_threshold > 1000.0 {
                config.max_threshold
            } else {
                200_000.0
            };
            map_range_to_signal(pressure, 0.0, max_p)
        }
        SensorKind::EntityDetect => {
            let range = f64::from(config.range_m.max(1.0));
            let max_r2 = range * range;
            let mut best = 0u8;
            for &entity_pos in inputs.entity_positions {
                let d2 = distance_squared_f64(entity_pos, pos);
                if d2 <= max_r2 {
                    let frac = 1.0 - (d2.sqrt() / range);
                    #[allow(clippy::cast_possible_truncation)]
                    let sig = float_to_signal_strength((frac * 14.0) as f32 + 1.0);
                    best = best.max(sig);
                }
            }
            best
        }
        SensorKind::ItemDetect => {
            let mut total = inputs.item_counts.get(&pos).copied().unwrap_or(0);
            for dir in Direction::all() {
                total = total.saturating_add(
                    inputs
                        .item_counts
                        .get(&neighbor_pos(pos, dir))
                        .copied()
                        .unwrap_or(0),
                );
            }
            u8::try_from(total.min(u32::from(MAX_SIGNAL_STRENGTH))).unwrap_or(MAX_SIGNAL_STRENGTH)
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn distance_squared_f64(a: WorldPos, b: WorldPos) -> f64 {
    let dx = (a.x - b.x) as f64;
    let dy = (a.y - b.y) as f64;
    let dz = (a.z - b.z) as f64;
    dz.mul_add(dz, dy.mul_add(dy, dx * dx))
}

fn map_range_to_signal(value: f32, min: f32, max: f32) -> SignalStrength {
    let span = (max - min).max(1.0);
    let normalized = ((value - min) / span).clamp(0.0, 1.0);
    float_to_signal_strength(normalized * f32::from(MAX_SIGNAL_STRENGTH))
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn float_to_signal_strength(value: f32) -> SignalStrength {
    value.round().clamp(0.0, f32::from(MAX_SIGNAL_STRENGTH)) as SignalStrength
}

fn read_actuator_strength(
    pos: WorldPos,
    channel: Option<SignalChannel>,
    nodes: &FxHashMap<WorldPos, SignalBehavior>,
    channels: &FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
) -> SignalStrength {
    let read_at = |target: WorldPos| -> SignalStrength {
        let Some(arr) = channels.get(&target) else {
            return 0;
        };
        channel
            .and_then(channel_index)
            .map_or_else(|| arr.iter().copied().max().unwrap_or(0), |idx| arr[idx])
    };
    let mut best = read_at(pos);
    for dir in Direction::all() {
        let nb = neighbor_pos(pos, dir);
        if nodes.contains_key(&nb) || channels.contains_key(&nb) {
            best = best.max(read_at(nb));
        }
    }
    best
}

fn update_actuator(
    state: &mut SignalNetworkState,
    pos: WorldPos,
    kind: ActuatorKind,
    strength: SignalStrength,
    config: ActuatorConfig,
    lamp_emissions: &mut FxHashMap<WorldPos, f32>,
) -> Option<SignalActuatorEvent> {
    let prev = state.actuator_states.get(&pos).copied();
    let prev_strength = prev.map_or(0, |p| p.last_strength);
    let active = strength > 0;
    let fraction = f32::from(strength) / f32::from(MAX_SIGNAL_STRENGTH);
    let mut trigger_count = prev.map_or(0, |p| p.trigger_count);

    let event = match kind {
        ActuatorKind::Piston => {
            if prev.is_none() || prev_strength != strength {
                Some(SignalActuatorEvent::Piston { pos, strength })
            } else {
                None
            }
        }
        ActuatorKind::Motor => {
            if prev.is_none() || prev_strength != strength {
                Some(SignalActuatorEvent::Motor { pos, strength })
            } else {
                None
            }
        }
        ActuatorKind::Valve => {
            if prev.is_none() || prev_strength != strength {
                Some(SignalActuatorEvent::Valve {
                    pos,
                    open: active,
                    flow_fraction: fraction,
                })
            } else {
                None
            }
        }
        ActuatorKind::Lamp => {
            let emission = fraction * config.max_emission.max(0.0);
            state.lamp_emissions.insert(pos, emission);
            lamp_emissions.insert(pos, emission);
            if prev.is_none() || prev_strength != strength {
                Some(SignalActuatorEvent::Lamp {
                    pos,
                    active,
                    emission,
                })
            } else {
                None
            }
        }
        ActuatorKind::Dispenser => {
            if prev_strength == 0 && strength > 0 {
                trigger_count += 1;
                Some(SignalActuatorEvent::Dispenser { pos, strength })
            } else {
                None
            }
        }
    };

    state.actuator_states.insert(
        pos,
        ActuatorState {
            kind,
            last_strength: strength,
            active,
            value: fraction,
            trigger_count,
        },
    );

    event
}

/// Returns the opposite cardinal direction of `dir`.
#[must_use]
pub const fn opposite_direction(dir: Direction) -> Direction {
    match dir {
        Direction::PosX => Direction::NegX,
        Direction::NegX => Direction::PosX,
        Direction::PosY => Direction::NegY,
        Direction::NegY => Direction::PosY,
        Direction::PosZ => Direction::NegZ,
        Direction::NegZ => Direction::PosZ,
    }
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashMap;

    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::direction::Direction;
    use cosmos_core::material::{MaterialDef, MaterialRegistry, Phase, StaticMaterialEntry};
    use cosmos_core::signal::{ActuatorKind, GateKind, SensorKind, SignalBehavior};
    use cosmos_core::text::GameStr;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::{
        GateConfig, MAX_SIGNAL_STRENGTH, SensorConfig, SignalActuatorEvent, SignalNetworkState,
        SignalWorldInputs, step_signals,
    };

    const MAT_AIR: u16 = 1;
    const MAT_WIRE: u16 = 2;
    const MAT_SOURCE: u16 = 3;
    const MAT_AND: u16 = 4;
    const MAT_OR: u16 = 5;
    const MAT_NOT: u16 = 6;
    const MAT_XOR: u16 = 7;
    const MAT_LATCH: u16 = 8;
    const MAT_COMPARATOR: u16 = 9;
    const MAT_LAMP: u16 = 10;
    const MAT_TEMP_SENSOR: u16 = 11;
    const MAT_TIMER: u16 = 12;

    fn si_air() -> MaterialDef {
        let mut air = MaterialDef::vacuum();
        air.display_name_key = GameStr::Borrowed("material.air");
        air.phase_at_293k = Phase::Gas;
        air.density = 1.225;
        air.molar_mass = 0.029;
        air.melting_point = 55.0;
        air.boiling_point = 79.0;
        air.specific_heat = 1005.0;
        air.viscosity = 1.8e-5;
        air.sound_speed = 343.0;
        air
    }

    fn si_signal_block(signal: SignalBehavior) -> MaterialDef {
        let mut def = MaterialDef::vacuum();
        def.display_name_key = GameStr::Borrowed("material.signal_block");
        def.phase_at_293k = Phase::Solid;
        def.density = 2500.0;
        def.molar_mass = 0.06;
        def.melting_point = 1500.0;
        def.boiling_point = 3000.0;
        def.specific_heat = 800.0;
        def.sound_speed = 4000.0;
        def.optical.opacity = 1.0;
        def.signal = signal;
        def
    }

    fn signal_materials() -> MaterialRegistry {
        MaterialRegistry::from_static_entries(Box::leak(Box::new([
            StaticMaterialEntry {
                name: "air",
                id: MAT_AIR,
                def: si_air(),
            },
            StaticMaterialEntry {
                name: "wire",
                id: MAT_WIRE,
                def: si_signal_block(SignalBehavior::Wire { max_channels: 16 }),
            },
            StaticMaterialEntry {
                name: "source",
                id: MAT_SOURCE,
                def: si_signal_block(SignalBehavior::Source { strength: 15 }),
            },
            StaticMaterialEntry {
                name: "and_gate",
                id: MAT_AND,
                def: si_signal_block(SignalBehavior::Gate(GateKind::And)),
            },
            StaticMaterialEntry {
                name: "or_gate",
                id: MAT_OR,
                def: si_signal_block(SignalBehavior::Gate(GateKind::Or)),
            },
            StaticMaterialEntry {
                name: "not_gate",
                id: MAT_NOT,
                def: si_signal_block(SignalBehavior::Gate(GateKind::Not)),
            },
            StaticMaterialEntry {
                name: "xor_gate",
                id: MAT_XOR,
                def: si_signal_block(SignalBehavior::Gate(GateKind::Xor)),
            },
            StaticMaterialEntry {
                name: "latch_gate",
                id: MAT_LATCH,
                def: si_signal_block(SignalBehavior::Gate(GateKind::Latch)),
            },
            StaticMaterialEntry {
                name: "comparator_gate",
                id: MAT_COMPARATOR,
                def: si_signal_block(SignalBehavior::Gate(GateKind::Comparator)),
            },
            StaticMaterialEntry {
                name: "lamp",
                id: MAT_LAMP,
                def: si_signal_block(SignalBehavior::Actuator(ActuatorKind::Lamp)),
            },
            StaticMaterialEntry {
                name: "temp_sensor",
                id: MAT_TEMP_SENSOR,
                def: si_signal_block(SignalBehavior::Sensor(SensorKind::Temperature)),
            },
            StaticMaterialEntry {
                name: "timer",
                id: MAT_TIMER,
                def: si_signal_block(SignalBehavior::Timer { period_ticks: 3 }),
            },
        ])))
    }

    fn place(world: &mut VoxelWorld, x: i64, y: i64, z: i64, material: u16) -> WorldPos {
        let pos = WorldPos { x, y, z };
        let _ = world.set_voxel(pos, Voxel::solid(material));
        pos
    }

    #[test]
    fn sixteen_channels_propagate_independently_without_interference() {
        let materials = signal_materials();
        let mut world = VoxelWorld::new();
        let mut state = SignalNetworkState::default();

        let src_a = place(&mut world, 0, 1, 0, MAT_SOURCE);
        let src_b = place(&mut world, 4, 1, 0, MAT_SOURCE);
        state.configure_source(src_a, 2, 15);
        state.configure_source(src_b, 11, 10);

        for x in 1..=3 {
            place(&mut world, x, 1, 0, MAT_WIRE);
        }

        let step_stats = step_signals(
            &mut state,
            &world,
            &[ChunkCoord { x: 0, y: 0, z: 0 }],
            &materials,
            &SignalWorldInputs::default(),
        );
        assert_eq!(step_stats.subgraphs_processed, 1);
        assert_eq!(step_stats.active_wires, 3);

        assert_eq!(state.channel_strength(WorldPos { x: 1, y: 1, z: 0 }, 2), 14);
        assert_eq!(state.channel_strength(WorldPos { x: 2, y: 1, z: 0 }, 2), 13);
        assert_eq!(state.channel_strength(WorldPos { x: 3, y: 1, z: 0 }, 2), 12);

        assert_eq!(state.channel_strength(WorldPos { x: 3, y: 1, z: 0 }, 11), 9);
        assert_eq!(state.channel_strength(WorldPos { x: 2, y: 1, z: 0 }, 11), 8);
        assert_eq!(state.channel_strength(WorldPos { x: 1, y: 1, z: 0 }, 11), 7);
        assert_eq!(state.channel_strength(WorldPos { x: 2, y: 1, z: 0 }, 5), 0);
    }

    #[test]
    fn disconnected_subgraphs_evaluate_in_parallel_and_drive_gates_and_lamps() {
        let materials = signal_materials();
        let mut world = VoxelWorld::new();
        let mut state = SignalNetworkState::default();

        let s1 = place(&mut world, 0, 1, 0, MAT_SOURCE);
        let w1 = place(&mut world, 1, 1, 0, MAT_WIRE);
        let s2 = place(&mut world, 2, 1, 2, MAT_SOURCE);
        let w2 = place(&mut world, 2, 1, 1, MAT_WIRE);
        let gate = place(&mut world, 2, 1, 0, MAT_AND);
        let out_wire = place(&mut world, 3, 1, 0, MAT_WIRE);
        let lamp = place(&mut world, 4, 1, 0, MAT_LAMP);
        state.configure_source(s1, 0, 15);
        state.configure_source(s2, 0, 15);
        state.configure_gate(
            gate,
            GateConfig {
                output_dir: Direction::PosX,
                channel: Some(0),
            },
        );

        let s3 = place(&mut world, 20, 1, 0, MAT_SOURCE);
        let w3 = place(&mut world, 21, 1, 0, MAT_WIRE);
        let or_gate = place(&mut world, 22, 1, 0, MAT_OR);
        let or_out = place(&mut world, 23, 1, 0, MAT_WIRE);
        state.configure_source(s3, 4, 12);
        state.configure_gate(
            or_gate,
            GateConfig {
                output_dir: Direction::PosX,
                channel: Some(4),
            },
        );

        let step_stats = step_signals(
            &mut state,
            &world,
            &[ChunkCoord { x: 0, y: 0, z: 0 }],
            &materials,
            &SignalWorldInputs::default(),
        );
        assert!(step_stats.subgraphs_processed >= 3);
        assert_eq!(step_stats.gates_evaluated, 2);
        assert_eq!(state.channel_strength(w1, 0), 14);
        assert_eq!(state.channel_strength(w2, 0), 14);
        assert_eq!(state.channel_strength(gate, 0), MAX_SIGNAL_STRENGTH);
        assert_eq!(state.channel_strength(out_wire, 0), MAX_SIGNAL_STRENGTH);
        assert_eq!(state.channel_strength(w3, 4), 11);
        assert_eq!(state.channel_strength(or_out, 4), MAX_SIGNAL_STRENGTH);
        assert!(step_stats.lamp_emissions[&lamp] > 0.0);
        assert!(
            step_stats
                .actuator_events
                .iter()
                .any(|event| matches!(event, SignalActuatorEvent::Lamp { active: true, .. }))
        );
    }

    #[test]
    fn not_xor_latch_comparator_timer_and_sensor_work() {
        let materials = signal_materials();
        let mut world = VoxelWorld::new();
        let mut state = SignalNetworkState::default();

        let not_in = place(&mut world, 0, 1, 0, MAT_WIRE);
        let not_gate = place(&mut world, 1, 1, 0, MAT_NOT);
        let not_out = place(&mut world, 2, 1, 0, MAT_WIRE);

        let xor_s1 = place(&mut world, 0, 1, 5, MAT_SOURCE);
        let xor_s2 = place(&mut world, 1, 1, 6, MAT_SOURCE);
        state.configure_source(xor_s1, 0, 10);
        state.configure_source(xor_s2, 0, 0);
        let xor_gate = place(&mut world, 1, 1, 5, MAT_XOR);

        let cmp_rear = place(&mut world, 0, 1, 10, MAT_SOURCE);
        let cmp_side = place(&mut world, 1, 1, 11, MAT_SOURCE);
        state.configure_source(cmp_rear, 0, 12);
        state.configure_source(cmp_side, 0, 8);
        let cmp_gate = place(&mut world, 1, 1, 10, MAT_COMPARATOR);

        let latch_set = place(&mut world, 0, 1, 15, MAT_SOURCE);
        state.configure_source(latch_set, 0, 15);
        let latch_gate = place(&mut world, 1, 1, 15, MAT_LATCH);

        let timer = place(&mut world, 10, 1, 0, MAT_TIMER);
        state.configure_timer(timer, 3, 1);

        let sensor = place(&mut world, 10, 1, 5, MAT_TEMP_SENSOR);
        let _ = world.set_voxel(
            sensor,
            Voxel::solid(MAT_TEMP_SENSOR).with_temperature_kelvin(373.0),
        );
        state.configure_sensor(
            sensor,
            SensorConfig {
                channel: 3,
                min_threshold: 273.0,
                max_threshold: 373.0,
                range_m: 4.0,
            },
        );

        let chunk = [ChunkCoord { x: 0, y: 0, z: 0 }];
        let _ = step_signals(
            &mut state,
            &world,
            &chunk,
            &materials,
            &SignalWorldInputs::default(),
        );
        assert_eq!(state.channel_strength(not_in, 0), 0);
        assert_eq!(state.channel_strength(not_gate, 0), 15);
        assert_eq!(state.channel_strength(not_out, 0), 15);
        assert_eq!(state.channel_strength(xor_gate, 0), 15);
        assert_eq!(state.channel_strength(cmp_gate, 0), 12);
        assert_eq!(state.channel_strength(latch_gate, 0), 15);
        assert_eq!(state.channel_strength(sensor, 3), 15);

        state.configure_source(latch_set, 0, 0);
        let _ = world.set_voxel(latch_set, Voxel::solid(MAT_WIRE));
        let _ = step_signals(
            &mut state,
            &world,
            &chunk,
            &materials,
            &SignalWorldInputs::default(),
        );
        assert_eq!(state.channel_strength(timer, 1), 0);
        let stats3 = step_signals(
            &mut state,
            &world,
            &chunk,
            &materials,
            &SignalWorldInputs::default(),
        );
        assert_eq!(state.channel_strength(latch_gate, 0), 15);
        assert_eq!(state.channel_strength(timer, 1), 15);
        assert_eq!(stats3.timers_pulsed, 1);

        let _ = FxHashMap::<WorldPos, u32>::default();
    }
}
