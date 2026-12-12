use std::collections::VecDeque;

use petgraph::unionfind::UnionFind;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::signal::{
    ActuatorKind, GateKind, SensorKind, SignalBehavior, SignalChannel, SignalStrength,
};
use cosmos_simulate::{ActiveChunks, SimKind};
use cosmos_voxel::VoxelWorld;

use crate::agriculture::compute_light_at;

pub const SIGNAL_CHANNEL_COUNT: usize = 16;
pub const MAX_SIGNAL_STRENGTH: SignalStrength = 15;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignalVoxelState {
    pub channel: SignalChannel,
    pub strength: SignalStrength,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateConfig {
    pub output_dir: Direction,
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensorConfig {
    pub channel: SignalChannel,
    pub min_threshold: f32,
    pub max_threshold: f32,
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActuatorConfig {
    pub channel: Option<SignalChannel>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimerState {
    pub period_ticks: u32,
    pub elapsed_ticks: u32,
    pub channel: SignalChannel,
    pub pulsing: bool,
}

impl TimerState {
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActuatorState {
    pub kind: ActuatorKind,
    pub last_strength: SignalStrength,
    pub active: bool,
    pub value: f32,
    pub trigger_count: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SignalActuatorEvent {
    Piston {
        pos: WorldPos,
        strength: SignalStrength,
    },
    Motor {
        pos: WorldPos,
        strength: SignalStrength,
    },
    Valve {
        pos: WorldPos,
        open: bool,
        flow_fraction: f32,
    },
    Lamp {
        pos: WorldPos,
        active: bool,
        emission: f32,
    },
    Dispenser {
        pos: WorldPos,
        strength: SignalStrength,
    },
}

#[derive(Debug)]
pub struct SignalWorldInputs<'a> {
    pub entity_positions: &'a [WorldPos],
    pub item_counts: &'a FxHashMap<WorldPos, u32>,
    pub planet_center: Option<WorldPos>,
    pub sky_light: f32,
}

impl Default for SignalWorldInputs<'_> {
    fn default() -> Self {
        Self::with_sky_light(1.0)
    }
}

impl<'a> SignalWorldInputs<'a> {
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

fn empty_item_counts() -> &'static FxHashMap<WorldPos, u32> {
    static EMPTY: std::sync::OnceLock<FxHashMap<WorldPos, u32>> = std::sync::OnceLock::new();
    EMPTY.get_or_init(|| FxHashMap::with_hasher(Default::default()))
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct SignalStepStats {
    pub subgraphs_processed: usize,
    pub active_wires: usize,
    pub gates_evaluated: usize,
    pub sensors_evaluated: usize,
    pub timers_pulsed: usize,
    pub actuator_events: Vec<SignalActuatorEvent>,
    pub lamp_emissions: FxHashMap<WorldPos, f32>,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct SignalNetworkState {
    pub voxels: FxHashMap<WorldPos, SignalVoxelState>,
    pub channels: FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
    pub sources: FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]>,
    pub gate_configs: FxHashMap<WorldPos, GateConfig>,
    pub sensor_configs: FxHashMap<WorldPos, SensorConfig>,
    pub actuator_configs: FxHashMap<WorldPos, ActuatorConfig>,
    pub timers: FxHashMap<WorldPos, TimerState>,
    pub latches: FxHashMap<WorldPos, [bool; SIGNAL_CHANNEL_COUNT]>,
    pub actuator_states: FxHashMap<WorldPos, ActuatorState>,
    pub lamp_emissions: FxHashMap<WorldPos, f32>,
}

impl SignalNetworkState {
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

    pub fn clear_source(&mut self, pos: WorldPos) {
        self.sources.remove(&pos);
    }

    pub fn configure_gate(&mut self, pos: WorldPos, config: GateConfig) {
        self.gate_configs.insert(pos, config);
    }

    pub fn configure_sensor(&mut self, pos: WorldPos, config: SensorConfig) {
        self.sensor_configs.insert(pos, config);
    }

    pub fn configure_actuator(&mut self, pos: WorldPos, config: ActuatorConfig) {
        self.actuator_configs.insert(pos, config);
    }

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
                best_channel = idx as u8;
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

    // Pass 1: propagate sources, timers, sensors (previous/current), and previous gate outputs through wires.
    for (pos, behavior) in &nodes {
        if matches!(behavior, SignalBehavior::Gate(_))
            && let Some(prev) = state.channels.get(pos)
        {
            base_emitters.insert(*pos, *prev);
        }
    }

    let (pass1_channels, subgraphs_processed) = propagate_wire_subgraphs(&nodes, &base_emitters);

    let mut stats = SignalStepStats {
        subgraphs_processed,
        ..SignalStepStats::default()
    };

    // Pass 2: evaluate timers, sensors, and gates in deterministic position order.
    let mut sorted_positions = nodes.keys().copied().collect::<Vec<_>>();
    sorted_positions.sort_by_key(|pos| (pos.x, pos.y, pos.z));

    let mut dynamic_emitters = collect_base_emitters(state, &nodes);
    let mut gate_outputs: Vec<(WorldPos, Direction, [SignalStrength; SIGNAL_CHANNEL_COUNT])> =
        Vec::new();

    for &pos in &sorted_positions {
        let behavior = nodes[&pos];
        match behavior {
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
                    stats.timers_pulsed += 1;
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
                stats.sensors_evaluated += 1;
            }
            SignalBehavior::Gate(kind) => {
                let config = state.gate_configs.get(&pos).copied().unwrap_or_default();
                let output = evaluate_gate(
                    kind,
                    pos,
                    config,
                    &nodes,
                    &pass1_channels,
                    &mut state.latches,
                );
                dynamic_emitters.insert(pos, output);
                gate_outputs.push((pos, config.output_dir, output));
                stats.gates_evaluated += 1;
            }
            _ => {}
        }
    }

    // Inject gate outputs only onto their output-face wire/actuator targets (gates isolate inputs from outputs).
    let (mut final_channels, pass2_subgraphs) =
        propagate_wire_subgraphs_with_directional_gates(&nodes, &dynamic_emitters, &gate_outputs);
    stats.subgraphs_processed = stats.subgraphs_processed.max(pass2_subgraphs);

    for (pos, behavior) in &nodes {
        if matches!(behavior, SignalBehavior::Wire { .. }) {
            let channels = final_channels
                .get(pos)
                .copied()
                .unwrap_or([0; SIGNAL_CHANNEL_COUNT]);
            if channels.iter().any(|&v| v > 0) {
                stats.active_wires += 1;
            }
        }
    }

    // Pass 3: evaluate actuators and update state.
    for &pos in &sorted_positions {
        let behavior = nodes[&pos];
        let channels = final_channels
            .get(&pos)
            .copied()
            .unwrap_or_else(|| dynamic_emitters.get(&pos).copied().unwrap_or([0; 16]));
        final_channels.insert(pos, channels);

        if let SignalBehavior::Actuator(kind) = behavior {
            let config = state
                .actuator_configs
                .get(&pos)
                .copied()
                .unwrap_or_default();
            let strength = read_actuator_strength(pos, config.channel, &nodes, &final_channels);
            if let Some(event) = update_actuator(
                state,
                pos,
                kind,
                strength,
                config,
                &mut stats.lamp_emissions,
            ) {
                stats.actuator_events.push(event);
            }
        }
    }

    for (pos, channels) in final_channels {
        state.channels.insert(pos, channels);
        state.sync_legacy_voxel(pos);
    }

    stats
}

fn channel_index(channel: SignalChannel) -> Option<usize> {
    let idx = usize::from(channel);
    (idx < SIGNAL_CHANNEL_COUNT).then_some(idx)
}

fn neighbor_pos(pos: WorldPos, dir: Direction) -> WorldPos {
    let (dx, dy, dz) = dir.offset();
    WorldPos {
        x: pos.x + i64::from(dx),
        y: pos.y + i64::from(dy),
        z: pos.z + i64::from(dz),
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

    // Include explicit legacy/scripted source overrides in active chunks as Source nodes if not already typed.
    for (&pos, voxel_state) in &state.voxels {
        let (coord, _) = pos.to_chunk_and_local();
        if active_set.contains(&coord) && voxel_state.strength > 0 {
            nodes.entry(pos).or_insert(SignalBehavior::Source {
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
        let mut ch = if let Some(override_ch) = state.sources.get(&pos) {
            override_ch.map(|v| v.min(MAX_SIGNAL_STRENGTH))
        } else {
            let mut base = [0u8; SIGNAL_CHANNEL_COUNT];
            if let SignalBehavior::Source { strength } = behavior {
                base[0] = strength.min(MAX_SIGNAL_STRENGTH);
            }
            base
        };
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
    let mut wire_positions = nodes
        .iter()
        .filter_map(|(&pos, &behavior)| {
            matches!(behavior, SignalBehavior::Wire { .. }).then_some(pos)
        })
        .collect::<Vec<_>>();
    wire_positions.sort_by_key(|pos| (pos.x, pos.y, pos.z));

    let mut result = FxHashMap::default();
    for (&pos, &ch) in emitters {
        result.insert(pos, ch);
    }

    if wire_positions.is_empty() {
        return (result, 0);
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

    let gate_output_map: FxHashMap<WorldPos, (Direction, [SignalStrength; SIGNAL_CHANNEL_COUNT])> =
        gate_outputs
            .iter()
            .map(|&(pos, dir, ch)| (pos, (dir, ch)))
            .collect();

    let mut subgraphs: Vec<Vec<WorldPos>> = groups.into_values().collect();
    subgraphs.sort_by_key(|g| g[0].x ^ (g[0].y << 16) ^ (g[0].z << 32));
    let subgraph_count = subgraphs.len();

    let solved_subgraphs: Vec<Vec<(WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT])>> = subgraphs
        .par_iter()
        .map(|subgraph_wires| {
            let wire_set: FxHashSet<WorldPos> = subgraph_wires.iter().copied().collect();
            let mut local_strengths: FxHashMap<WorldPos, [SignalStrength; SIGNAL_CHANNEL_COUNT]> =
                subgraph_wires
                    .iter()
                    .map(|&pos| (pos, [0; SIGNAL_CHANNEL_COUNT]))
                    .collect();
            let mut queue: VecDeque<(WorldPos, usize, SignalStrength)> = VecDeque::new();

            // Seed from non-gate emitters adjacent to wires, and from directional gate output faces.
            for &wire_pos in subgraph_wires {
                let max_ch = match nodes.get(&wire_pos) {
                    Some(SignalBehavior::Wire { max_channels }) => {
                        usize::from(*max_channels).min(SIGNAL_CHANNEL_COUNT)
                    }
                    _ => SIGNAL_CHANNEL_COUNT,
                };
                for dir in Direction::all() {
                    let nb = neighbor_pos(wire_pos, dir);
                    if wire_set.contains(&nb) {
                        continue;
                    }
                    if let Some((gate_out_dir, gate_ch)) = gate_output_map.get(&nb) {
                        if neighbor_pos(nb, *gate_out_dir) == wire_pos {
                            for (ch, &val) in gate_ch.iter().enumerate().take(max_ch) {
                                if val > 0 {
                                    let entry =
                                        local_strengths.get_mut(&wire_pos).expect("wire present");
                                    if val > entry[ch] {
                                        entry[ch] = val;
                                        queue.push_back((wire_pos, ch, val));
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    if matches!(nodes.get(&nb), Some(SignalBehavior::Gate(_))) {
                        continue;
                    }
                    if let Some(src_ch) = emitters.get(&nb) {
                        for (ch, &val) in src_ch.iter().enumerate().take(max_ch) {
                            let attenuated = val.saturating_sub(1);
                            if attenuated > 0 {
                                let entry =
                                    local_strengths.get_mut(&wire_pos).expect("wire present");
                                if attenuated > entry[ch] {
                                    entry[ch] = attenuated;
                                    queue.push_back((wire_pos, ch, attenuated));
                                }
                            }
                        }
                    }
                }
            }

            // BFS attenuation per channel independently across this disconnected subgraph.
            while let Some((pos, ch, strength)) = queue.pop_front() {
                let next_strength = strength.saturating_sub(1);
                if next_strength == 0 {
                    continue;
                }
                for dir in Direction::all() {
                    let nb = neighbor_pos(pos, dir);
                    if !wire_set.contains(&nb) {
                        continue;
                    }
                    let nb_max_ch = match nodes.get(&nb) {
                        Some(SignalBehavior::Wire { max_channels }) => {
                            usize::from(*max_channels).min(SIGNAL_CHANNEL_COUNT)
                        }
                        _ => SIGNAL_CHANNEL_COUNT,
                    };
                    if ch >= nb_max_ch {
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
        })
        .collect();

    for items in solved_subgraphs {
        for (pos, ch) in items {
            result.insert(pos, ch);
        }
    }

    (result, subgraph_count)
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

    for ch in 0..SIGNAL_CHANNEL_COUNT {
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

        out[ch] = match kind {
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
            let temp = f32::from(world.get_voxel(pos).temperature);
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
            (light * f32::from(MAX_SIGNAL_STRENGTH))
                .round()
                .clamp(0.0, f32::from(MAX_SIGNAL_STRENGTH)) as SignalStrength
        }
        SensorKind::Pressure => {
            let pressure = f32::from(world.get_voxel(pos).pressure);
            let max_p = if config.max_threshold > 1000.0 {
                config.max_threshold
            } else {
                200_000.0
            };
            map_range_to_signal(pressure, 0.0, max_p)
        }
        SensorKind::EntityDetect => {
            let max_r2 = config.range_m.max(1.0) * config.range_m.max(1.0);
            let mut best = 0u8;
            for &entity_pos in inputs.entity_positions {
                let dx = (entity_pos.x - pos.x) as f32;
                let dy = (entity_pos.y - pos.y) as f32;
                let dz = (entity_pos.z - pos.z) as f32;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 <= max_r2 {
                    let frac = 1.0 - (d2.sqrt() / config.range_m.max(1.0));
                    let sig = ((frac * 14.0).round() as u8 + 1).min(MAX_SIGNAL_STRENGTH);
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
            if total == 0 {
                0
            } else {
                total.min(u32::from(MAX_SIGNAL_STRENGTH)) as SignalStrength
            }
        }
    }
}

fn map_range_to_signal(value: f32, min: f32, max: f32) -> SignalStrength {
    let span = (max - min).max(1.0);
    let normalized = ((value - min) / span).clamp(0.0, 1.0);
    (normalized * f32::from(MAX_SIGNAL_STRENGTH))
        .round()
        .clamp(0.0, f32::from(MAX_SIGNAL_STRENGTH)) as SignalStrength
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
        match channel.and_then(channel_index) {
            Some(idx) => arr[idx],
            None => arr.iter().copied().max().unwrap_or(0),
        }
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
    use cosmos_core::material::{MaterialDef, MaterialRegistry, StaticMaterialEntry};
    use cosmos_core::signal::{ActuatorKind, GateKind, SensorKind, SignalBehavior};
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::{
        GateConfig, MAX_SIGNAL_STRENGTH, SensorConfig, SignalActuatorEvent, SignalNetworkState,
        SignalWorldInputs, step_signals,
    };

    const MAT_WIRE: u16 = 1;
    const MAT_SOURCE: u16 = 2;
    const MAT_AND: u16 = 3;
    const MAT_OR: u16 = 4;
    const MAT_NOT: u16 = 5;
    const MAT_XOR: u16 = 6;
    const MAT_LATCH: u16 = 7;
    const MAT_COMPARATOR: u16 = 8;
    const MAT_LAMP: u16 = 9;
    const MAT_TEMP_SENSOR: u16 = 10;
    const MAT_TIMER: u16 = 11;

    fn signal_materials() -> MaterialRegistry {
        let mut base = MaterialDef::vacuum();
        base.density = 2.0;
        base.optical.opacity = 1.0;

        let mut wire = base.clone();
        wire.signal = SignalBehavior::Wire { max_channels: 16 };
        let mut source = base.clone();
        source.signal = SignalBehavior::Source { strength: 15 };
        let mut and_gate = base.clone();
        and_gate.signal = SignalBehavior::Gate(GateKind::And);
        let mut or_gate = base.clone();
        or_gate.signal = SignalBehavior::Gate(GateKind::Or);
        let mut not_gate = base.clone();
        not_gate.signal = SignalBehavior::Gate(GateKind::Not);
        let mut xor_gate = base.clone();
        xor_gate.signal = SignalBehavior::Gate(GateKind::Xor);
        let mut latch_gate = base.clone();
        latch_gate.signal = SignalBehavior::Gate(GateKind::Latch);
        let mut cmp_gate = base.clone();
        cmp_gate.signal = SignalBehavior::Gate(GateKind::Comparator);
        let mut lamp = base.clone();
        lamp.signal = SignalBehavior::Actuator(ActuatorKind::Lamp);
        let mut temp_sensor = base.clone();
        temp_sensor.signal = SignalBehavior::Sensor(SensorKind::Temperature);
        let mut timer = base;
        timer.signal = SignalBehavior::Timer { period_ticks: 3 };

        MaterialRegistry::from_static_entries(Box::leak(Box::new([
            StaticMaterialEntry {
                name: "wire",
                id: MAT_WIRE,
                def: wire,
            },
            StaticMaterialEntry {
                name: "source",
                id: MAT_SOURCE,
                def: source,
            },
            StaticMaterialEntry {
                name: "and_gate",
                id: MAT_AND,
                def: and_gate,
            },
            StaticMaterialEntry {
                name: "or_gate",
                id: MAT_OR,
                def: or_gate,
            },
            StaticMaterialEntry {
                name: "not_gate",
                id: MAT_NOT,
                def: not_gate,
            },
            StaticMaterialEntry {
                name: "xor_gate",
                id: MAT_XOR,
                def: xor_gate,
            },
            StaticMaterialEntry {
                name: "latch_gate",
                id: MAT_LATCH,
                def: latch_gate,
            },
            StaticMaterialEntry {
                name: "comparator_gate",
                id: MAT_COMPARATOR,
                def: cmp_gate,
            },
            StaticMaterialEntry {
                name: "lamp",
                id: MAT_LAMP,
                def: lamp,
            },
            StaticMaterialEntry {
                name: "temp_sensor",
                id: MAT_TEMP_SENSOR,
                def: temp_sensor,
            },
            StaticMaterialEntry {
                name: "timer",
                id: MAT_TIMER,
                def: timer,
            },
        ])))
    }

    fn place(world: &mut VoxelWorld, x: i64, y: i64, z: i64, material: u16) -> WorldPos {
        let pos = WorldPos { x, y, z };
        let _ = world.set_voxel(
            pos,
            Voxel {
                material,
                ..Voxel::VACUUM
            },
        );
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

        let stats = step_signals(
            &mut state,
            &world,
            &[ChunkCoord { x: 0, y: 0, z: 0 }],
            &materials,
            &SignalWorldInputs::default(),
        );
        assert_eq!(stats.subgraphs_processed, 1);
        assert_eq!(stats.active_wires, 3);

        // Channel 2 attenuates 15 -> 14 -> 13 -> 12 from x=0 to x=3.
        assert_eq!(state.channel_strength(WorldPos { x: 1, y: 1, z: 0 }, 2), 14);
        assert_eq!(state.channel_strength(WorldPos { x: 2, y: 1, z: 0 }, 2), 13);
        assert_eq!(state.channel_strength(WorldPos { x: 3, y: 1, z: 0 }, 2), 12);

        // Channel 11 attenuates 10 -> 9 -> 8 -> 7 from x=4 to x=1 without mixing with ch 2 or ch 0.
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

        // Subgraph 1: two sources -> wires -> AND gate -> output wire -> lamp.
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

        // Disconnected Subgraph 2: OR gate driven by one wire at x=20.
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

        let stats = step_signals(
            &mut state,
            &world,
            &[ChunkCoord { x: 0, y: 0, z: 0 }],
            &materials,
            &SignalWorldInputs::default(),
        );
        assert!(stats.subgraphs_processed >= 3);
        assert_eq!(stats.gates_evaluated, 2);
        assert_eq!(state.channel_strength(w1, 0), 14);
        assert_eq!(state.channel_strength(w2, 0), 14);
        assert_eq!(state.channel_strength(gate, 0), MAX_SIGNAL_STRENGTH);
        assert_eq!(state.channel_strength(out_wire, 0), MAX_SIGNAL_STRENGTH);
        assert_eq!(state.channel_strength(w3, 4), 11);
        assert_eq!(state.channel_strength(or_out, 4), MAX_SIGNAL_STRENGTH);
        assert!(stats.lamp_emissions[&lamp] > 0.0);
        assert!(
            stats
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

        // NOT gate with zero input -> 15
        let not_in = place(&mut world, 0, 1, 0, MAT_WIRE);
        let not_gate = place(&mut world, 1, 1, 0, MAT_NOT);
        let not_out = place(&mut world, 2, 1, 0, MAT_WIRE);

        // XOR gate with 1 active and 1 zero input -> 15
        let xor_s1 = place(&mut world, 0, 1, 5, MAT_SOURCE);
        let xor_s2 = place(&mut world, 1, 1, 6, MAT_SOURCE);
        state.configure_source(xor_s1, 0, 10);
        state.configure_source(xor_s2, 0, 0);
        let xor_gate = place(&mut world, 1, 1, 5, MAT_XOR);

        // Comparator: rear=12, side=8 -> 12
        let cmp_rear = place(&mut world, 0, 1, 10, MAT_SOURCE);
        let cmp_side = place(&mut world, 1, 1, 11, MAT_SOURCE);
        state.configure_source(cmp_rear, 0, 12);
        state.configure_source(cmp_side, 0, 8);
        let cmp_gate = place(&mut world, 1, 1, 10, MAT_COMPARATOR);

        // Latch: rear set=15 -> latched=15 even after set removed
        let latch_set = place(&mut world, 0, 1, 15, MAT_SOURCE);
        state.configure_source(latch_set, 0, 15);
        let latch_gate = place(&mut world, 1, 1, 15, MAT_LATCH);

        // Timer period 3
        let timer = place(&mut world, 10, 1, 0, MAT_TIMER);
        state.configure_timer(timer, 3, 1);

        // Temperature sensor
        let sensor = place(&mut world, 10, 1, 5, MAT_TEMP_SENSOR);
        let _ = world.set_voxel(
            sensor,
            Voxel {
                material: MAT_TEMP_SENSOR,
                temperature: 373,
                ..Voxel::VACUUM
            },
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

        // Clear latch set input and verify latch holds; step timer to period 3 pulse.
        state.configure_source(latch_set, 0, 0);
        let _ = world.set_voxel(
            latch_set,
            Voxel {
                material: MAT_WIRE,
                ..Voxel::VACUUM
            },
        );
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

        // Check empty FxHashMap helper compile coverage
        let _ = FxHashMap::<WorldPos, u32>::default();
    }
}
