//! Authoritative electrical power grid bindings, radial solar daylight model,
//! machine power gating, and immutable per-tick [`PowerGridSnapshot`] construction.
//!
//! All state lives explicitly inside [`crate::AuthoritativeSimulation`] / [`crate::EngineWorld`]
//! on the single authoritative game thread — never in global/static storage and never behind
//! shared locks.

use std::f32::consts::{FRAC_PI_2, TAU};
use std::sync::Arc;

use cosmos_core::coord::{CHUNK_VOLUME, LocalPos, WorldPos};
use cosmos_core::item::ItemRegistry;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::recipe::RecipeRegistry;
use cosmos_core::signal::SignalBehavior;
use cosmos_core::voxel::MaterialId;
use cosmos_industry::{
    GeneratorKind, GeneratorState, MachineRegistry, MachineState, PowerConsumer, PowerGridState,
};
use cosmos_planet::PlanetDef;
use cosmos_voxel::ChunkData;
use glam::{DVec3, Vec3};
use rustc_hash::FxHashMap;

/// Default solar clock offset in ticks (`8_400`, mid-morning daylight on a 24,000-tick day),
/// aligned with the client world clock so fresh worlds start in daylight while `EngineWorld::tick`
/// still starts at `0`.
pub const DEFAULT_SOLAR_TIME_OFFSET_TICKS: u64 = 8_400;

/// Electrical role automatically bound to a voxel [`MaterialId`] when placed or loaded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PowerBlockRole {
    /// Block acts as an electrical generator initialized with `kind` and `enabled`.
    Generator {
        /// Generator archetype and starting parameters (fuel, solar peak, or nuclear throttle).
        kind: GeneratorKind,
        /// Whether newly placed/loaded generators start switched on.
        enabled: bool,
    },
    /// Block acts as a conductive power wire bridging adjacent electrical equipment.
    Wire,
    /// Block acts as an electrical consumer drawing `demand_watts`.
    Consumer {
        /// Electrical load in SI watts (`W`).
        demand_watts: f32,
        /// Whether newly placed/loaded consumers start actively drawing load.
        active: bool,
    },
    /// Explicitly disables automatic power-grid binding for this material (for example, to
    /// override a placeholder `MachineRegistry` material mapping).
    None,
}

/// Config-driven material-to-electrical-role table used by [`crate::EngineWorld`] to attach
/// placed or loaded voxels to [`PowerGridState`] without hardcoding material IDs.
///
/// Resolution priority for a non-vacuum `material`:
/// 1. Explicit entry registered in this table via [`Self::bind`].
/// 2. Any material with [`SignalBehavior::Wire`] in [`MaterialRegistry`] (`PowerBlockRole::Wire`).
/// 3. Any material whose primary entry in [`MachineRegistry`] has `base_power_watts > 0.0`
///    (`PowerBlockRole::Consumer`).
#[derive(Debug, Default, Clone, PartialEq)]
pub struct PowerMaterialBindings {
    roles: FxHashMap<MaterialId, PowerBlockRole>,
}

impl PowerMaterialBindings {
    /// Creates an empty material binding table (relying on `SignalBehavior::Wire` and
    /// `MachineRegistry::base_power_watts` until explicit bindings are added).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces the [`PowerBlockRole`] bound to `material`.
    pub fn bind(&mut self, material: MaterialId, role: PowerBlockRole) {
        if material != 0 {
            self.roles.insert(material, role);
        }
    }

    /// Removes any explicit binding for `material`, restoring default resolution.
    pub fn unbind(&mut self, material: MaterialId) -> Option<PowerBlockRole> {
        self.roles.remove(&material)
    }

    /// Returns the explicit binding for `material`, if one was registered.
    #[must_use]
    pub fn get(&self, material: MaterialId) -> Option<PowerBlockRole> {
        self.roles.get(&material).copied()
    }

    /// Returns `true` when no explicit material bindings have been registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.roles.is_empty()
    }

    /// Resolves the effective [`PowerBlockRole`] for `material`, returning `None` if the block
    /// does not participate in the power grid.
    #[must_use]
    pub fn resolve(
        &self,
        material: MaterialId,
        materials: &MaterialRegistry,
        machines: &MachineRegistry,
    ) -> Option<PowerBlockRole> {
        if material == 0 {
            return None;
        }
        if let Some(&role) = self.roles.get(&material) {
            return match role {
                PowerBlockRole::None => None,
                other => Some(other),
            };
        }
        if let Some(def) = materials.get(material)
            && matches!(def.signal, SignalBehavior::Wire { .. })
        {
            return Some(PowerBlockRole::Wire);
        }
        if let Some(machine) = machines.get_by_material(material)
            && machine.base_power_watts > 0.0
        {
            return Some(PowerBlockRole::Consumer {
                demand_watts: machine.base_power_watts,
                active: true,
            });
        }
        None
    }
}

/// Immutable per-network electrical telemetry carried inside [`PowerGridSnapshot`].
#[derive(Debug, Clone, PartialEq)]
pub struct PowerNetworkSnapshot {
    /// Deterministic connected-network identifier (`1..=N` in canonical coordinate order).
    pub network_id: u64,
    /// Total available electrical supply on this network in SI watts (`W`).
    pub total_supply_watts: f32,
    /// Total active electrical demand on this network in SI watts (`W`).
    pub total_demand_watts: f32,
    /// Supply-to-demand satisfaction ratio clamped to `[0.0, 1.0]`.
    pub satisfaction: f32,
    /// Number of generators attached to this network.
    pub generator_count: usize,
    /// Number of consumers attached to this network.
    pub consumer_count: usize,
}

/// Aggregate electrical summary across all connected networks on the current tick.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct PowerGridSummary {
    /// Number of solved connected electrical networks.
    pub network_count: usize,
    /// Sum of available supply across all networks in SI watts (`W`).
    pub total_supply_watts: f32,
    /// Sum of active demand across all networks in SI watts (`W`).
    pub total_demand_watts: f32,
    /// Count of energized conductive wire voxels with non-zero emission.
    pub powered_wires: usize,
    /// Total number of registered generators across all networks.
    pub generator_count: usize,
    /// Total number of registered consumers across all networks.
    pub consumer_count: usize,
}

/// Immutable per-generator runtime telemetry carried inside [`PowerGridSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerGeneratorSnapshot {
    /// Authoritative voxel position of this generator.
    pub pos: WorldPos,
    /// Connected network identifier (`0` if not yet stepped).
    pub network_id: u64,
    /// Generator archetype and current remaining fuel energy.
    pub kind: GeneratorKind,
    /// Whether this generator is currently switched on.
    pub enabled: bool,
    /// Electrical output delivered during the most recent tick in SI watts (`W`).
    pub last_output_watts: f32,
}

/// Immutable, canonically sorted snapshot of the authoritative electrical power grid published
/// inside [`crate::RenderSnapshot`] (`crate::WorldSnapshot`) and returned by
/// [`crate::EngineCommand::QueryPowerGrid`].
#[derive(Debug, Default, Clone, PartialEq)]
pub struct PowerGridSnapshot {
    /// Aggregate summary totals across all networks.
    pub summary: PowerGridSummary,
    /// Per-network snapshots sorted by ascending `network_id`.
    pub networks: Arc<[PowerNetworkSnapshot]>,
    /// Sorted `(WorldPos, network_id)` lookup index covering generators, consumers, and wires.
    pub node_networks: Arc<[(WorldPos, u64)]>,
    /// Sorted `(WorldPos, satisfaction)` lookup table for registered consumers.
    pub consumer_satisfactions: Arc<[(WorldPos, f32)]>,
    /// Sorted `(WorldPos, emission)` lookup table for energized conductive wires (`> 0.0`).
    pub wire_emissions: Arc<[(WorldPos, f32)]>,
    /// Sorted per-generator snapshots for inspection and HUD telemetry.
    pub generators: Arc<[PowerGeneratorSnapshot]>,
}

impl PowerGridSnapshot {
    /// Builds a deterministic immutable [`PowerGridSnapshot`] from `grid`.
    #[must_use]
    pub fn from_grid(grid: &PowerGridState) -> Self {
        if grid.networks.is_empty()
            && grid.generators.is_empty()
            && grid.consumers.is_empty()
            && grid.wire_emissions.is_empty()
        {
            return Self::default();
        }

        let mut networks: Vec<PowerNetworkSnapshot> = grid
            .networks
            .iter()
            .map(|net| PowerNetworkSnapshot {
                network_id: net.id,
                total_supply_watts: net.total_supply,
                total_demand_watts: net.total_demand,
                satisfaction: net.satisfaction,
                generator_count: net.generators.len(),
                consumer_count: net.consumers.len(),
            })
            .collect();
        networks.sort_unstable_by_key(|n| n.network_id);

        let mut node_networks: Vec<(WorldPos, u64)> = grid
            .node_networks
            .iter()
            .map(|(&pos, &id)| (pos, id))
            .collect();
        node_networks.sort_unstable_by_key(|(p, _)| pos_sort_key(*p));

        let mut consumer_satisfactions: Vec<(WorldPos, f32)> = grid
            .consumer_satisfaction
            .iter()
            .map(|(&pos, &sat)| (pos, sat))
            .collect();
        consumer_satisfactions.sort_unstable_by_key(|(p, _)| pos_sort_key(*p));

        let mut wire_emissions: Vec<(WorldPos, f32)> = grid
            .wire_emissions
            .iter()
            .filter_map(|(&pos, &em)| (em > 0.0).then_some((pos, em)))
            .collect();
        wire_emissions.sort_unstable_by_key(|(p, _)| pos_sort_key(*p));

        let mut generators: Vec<PowerGeneratorSnapshot> = grid
            .generators
            .iter()
            .map(|(&pos, state)| PowerGeneratorSnapshot {
                pos,
                network_id: grid.network_id_at(pos).unwrap_or(0),
                kind: state.kind,
                enabled: state.enabled,
                last_output_watts: state.last_output_watts,
            })
            .collect();
        generators.sort_unstable_by_key(|g| pos_sort_key(g.pos));

        let total_supply_watts = networks.iter().map(|n| n.total_supply_watts).sum();
        let total_demand_watts = networks.iter().map(|n| n.total_demand_watts).sum();
        let summary = PowerGridSummary {
            network_count: networks.len(),
            total_supply_watts,
            total_demand_watts,
            powered_wires: wire_emissions.len(),
            generator_count: generators.len(),
            consumer_count: grid.consumers.len(),
        };

        Self {
            summary,
            networks: networks.into(),
            node_networks: node_networks.into(),
            consumer_satisfactions: consumer_satisfactions.into(),
            wire_emissions: wire_emissions.into(),
            generators: generators.into(),
        }
    }

    /// Looks up the connected network identifier at `pos` (generator, consumer, or wire).
    #[must_use]
    pub fn network_id_at(&self, pos: WorldPos) -> Option<u64> {
        let key = pos_sort_key(pos);
        let idx = self
            .node_networks
            .binary_search_by_key(&key, |(p, _)| pos_sort_key(*p))
            .ok()?;
        Some(self.node_networks[idx].1)
    }

    /// Looks up a [`PowerNetworkSnapshot`] by its deterministic `network_id`.
    #[must_use]
    pub fn network_by_id(&self, network_id: u64) -> Option<&PowerNetworkSnapshot> {
        let idx = self
            .networks
            .binary_search_by_key(&network_id, |n| n.network_id)
            .ok()?;
        Some(&self.networks[idx])
    }

    /// Looks up the [`PowerNetworkSnapshot`] containing `pos` (generator, consumer, or wire).
    #[must_use]
    pub fn network_at(&self, pos: WorldPos) -> Option<&PowerNetworkSnapshot> {
        let id = self.network_id_at(pos)?;
        self.network_by_id(id)
    }

    /// Returns the most recent satisfaction ratio (`0.0..=1.0`) for consumer `pos` (`0.0` if
    /// unregistered or unpowered).
    #[must_use]
    pub fn satisfaction_at(&self, pos: WorldPos) -> f32 {
        let key = pos_sort_key(pos);
        self.consumer_satisfactions
            .binary_search_by_key(&key, |(p, _)| pos_sort_key(*p))
            .map_or(0.0, |idx| self.consumer_satisfactions[idx].1)
    }

    /// Returns the dynamic wire emission level at `pos` (`0.0` if dark or not an energized wire).
    #[must_use]
    pub fn wire_emission_at(&self, pos: WorldPos) -> f32 {
        let key = pos_sort_key(pos);
        self.wire_emissions
            .binary_search_by_key(&key, |(p, _)| pos_sort_key(*p))
            .map_or(0.0, |idx| self.wire_emissions[idx].1)
    }

    /// Looks up per-generator telemetry at `pos`.
    #[must_use]
    pub fn generator_at(&self, pos: WorldPos) -> Option<&PowerGeneratorSnapshot> {
        let key = pos_sort_key(pos);
        let idx = self
            .generators
            .binary_search_by_key(&key, |g| pos_sort_key(g.pos))
            .ok()?;
        Some(&self.generators[idx])
    }
}

/// Computes the deterministic unit sun direction vector for `planet` at `solar_tick`.
///
/// The solar orbit lies in the equatorial plane. At the prime meridian,
/// phase 0 is midnight, 0.25 sunrise and 0.5 noon.
#[must_use]
pub fn sun_direction_for_planet(
    solar_tick: u64,
    planet: &PlanetDef,
    rate: std::num::NonZeroU32,
) -> Vec3 {
    let angle = planet
        .rotation_phase(solar_tick, rate)
        .mul_add(TAU, -FRAC_PI_2);
    let (sin_a, cos_a) = angle.sin_cos();
    let axis = DVec3::from_array(planet.spin_axis()).as_vec3();
    Vec3::new(cos_a, sin_a * axis.z, -sin_a * axis.y)
}

/// Computes the local radial vertical unit vector (`+r_hat`) at `pos` relative to `planet_center`.
#[must_use]
#[expect(clippy::cast_precision_loss)]
pub fn local_radial_up(pos: WorldPos, planet_center: WorldPos) -> Vec3 {
    let delta = DVec3::new(
        (pos.x - planet_center.x) as f64,
        (pos.y - planet_center.y) as f64,
        (pos.z - planet_center.z) as f64,
    );
    if delta.length_squared() > 0.0 {
        delta.normalize().as_vec3()
    } else {
        Vec3::Y
    }
}

/// Computes local unobstructed sky illumination (`0.0..=1.0`) at `pos` from the cosine of the
/// sun's elevation above the local planetary horizon (`dot(radial_up, sun_dir)` clamped to
/// `[0.0, 1.0]`).
#[must_use]
pub fn local_solar_sky_light(pos: WorldPos, planet_center: WorldPos, sun_dir: Vec3) -> f32 {
    local_radial_up(pos, planet_center)
        .dot(sun_dir)
        .clamp(0.0, 1.0)
}

/// Attaches a placed voxel of `material` at `pos` into `power_grid` according to `bindings`,
/// `materials`, and `machines`, returning `true` if the block joined the power grid.
pub fn attach_voxel_to_power_grid(
    pos: WorldPos,
    material: MaterialId,
    bindings: &PowerMaterialBindings,
    materials: &MaterialRegistry,
    machines: &MachineRegistry,
    power_grid: &mut PowerGridState,
) -> bool {
    let Some(role) = bindings.resolve(material, materials, machines) else {
        return false;
    };
    match role {
        PowerBlockRole::Generator { kind, enabled } => {
            let mut state = GeneratorState::new(kind);
            state.enabled = enabled;
            power_grid.generators.insert(pos, state);
            true
        }
        PowerBlockRole::Wire => {
            let is_builtin_wire = materials
                .get(material)
                .is_some_and(|def| matches!(def.signal, SignalBehavior::Wire { .. }));
            if !is_builtin_wire {
                power_grid.extra_wires.insert(pos);
            }
            true
        }
        PowerBlockRole::Consumer {
            demand_watts,
            active,
        } => {
            power_grid.consumers.insert(
                pos,
                PowerConsumer {
                    demand_watts: demand_watts.max(0.0),
                    active,
                },
            );
            true
        }
        PowerBlockRole::None => false,
    }
}

/// Scans a newly loaded `chunk` and attaches any conductive wires, bound generators, or powered
/// machine blocks into `power_grid`, returning `true` if any power-relevant block was found.
pub fn scan_chunk_into_power_grid(
    chunk: &ChunkData,
    bindings: &PowerMaterialBindings,
    materials: &MaterialRegistry,
    machines: &MachineRegistry,
    power_grid: &mut PowerGridState,
) -> bool {
    let mut fast_relevant = [false; 256];
    let mut has_high_material_id = false;

    for (mat_id, _, def) in materials.iter() {
        if matches!(def.signal, SignalBehavior::Wire { .. }) {
            mark_relevant(mat_id, &mut fast_relevant, &mut has_high_material_id);
        }
    }
    for machine in machines.iter() {
        if machine.base_power_watts > 0.0 {
            mark_relevant(
                machine.material,
                &mut fast_relevant,
                &mut has_high_material_id,
            );
        }
    }
    for (&mat_id, &role) in &bindings.roles {
        if role != PowerBlockRole::None {
            mark_relevant(mat_id, &mut fast_relevant, &mut has_high_material_id);
        }
    }

    let coord = chunk.coord();
    let mut found_any = false;
    for index in 0..CHUNK_VOLUME {
        let mat = chunk.material[index];
        if mat == 0 {
            continue;
        }
        let idx = usize::from(mat);
        if idx < fast_relevant.len() {
            if !fast_relevant[idx] {
                continue;
            }
        } else if !has_high_material_id {
            continue;
        }
        let local = LocalPos::from_index(index);
        let world_pos = coord.to_world_pos(local);
        if power_grid.generators.contains_key(&world_pos)
            || power_grid.consumers.contains_key(&world_pos)
            || power_grid.extra_wires.contains(&world_pos)
        {
            found_any = true;
            continue;
        }
        if attach_voxel_to_power_grid(world_pos, mat, bindings, materials, machines, power_grid) {
            found_any = true;
        }
    }
    found_any
}

/// Computes the effective electrical demand in watts (`W`) for a machine block.
#[must_use]
pub fn effective_machine_demand_watts(
    machine: &MachineState,
    machine_material: MaterialId,
    machines: &MachineRegistry,
    recipes: &RecipeRegistry,
) -> f32 {
    let base_watts = machines
        .get_by_material(machine_material)
        .map_or(0.0, |def| def.base_power_watts.max(0.0));
    let recipe_watts = machine
        .recipe
        .and_then(|id| recipes.get(id))
        .map_or(0.0, |r| (r.energy_per_tick.max(0.0)) * 20.0);
    base_watts.max(recipe_watts)
}

/// Steps all authoritative recipe machines in canonical `(x, y, z)` order.
///
/// Powered machines are gated by their network's `satisfaction` (`0.0..=1.0`), while zero-watt
/// machines (such as furnaces and stone mills) run freely without electricity.
#[allow(clippy::implicit_hasher, clippy::too_many_arguments)]
pub fn step_authoritative_machines(
    machines_state: &mut FxHashMap<WorldPos, MachineState>,
    work_accums: &mut FxHashMap<WorldPos, f32>,
    machine_materials: &FxHashMap<WorldPos, MaterialId>,
    power_grid: &PowerGridState,
    machine_registry: &MachineRegistry,
    recipes: &RecipeRegistry,
    items: &ItemRegistry,
) {
    if machines_state.is_empty() {
        return;
    }

    let mut positions: Vec<WorldPos> = machines_state.keys().copied().collect();
    positions.sort_unstable_by_key(|p| pos_sort_key(*p));

    for pos in positions {
        let Some(machine) = machines_state.get_mut(&pos) else {
            continue;
        };
        let mat = machine_materials.get(&pos).copied().unwrap_or(0);
        let recipe_opt = machine.recipe.and_then(|id| recipes.get(id));
        let demand_w = effective_machine_demand_watts(machine, mat, machine_registry, recipes);
        let registered_consumer_w = power_grid
            .consumers
            .get(&pos)
            .map_or(0.0, |c| c.demand_watts.max(0.0));
        let needs_power = demand_w > 0.0 || registered_consumer_w > 0.0;

        if !needs_power {
            machine.powered = true;
            if recipe_opt.is_some() {
                let _ = machine.tick(recipes, items);
            }
            continue;
        }

        let satisfaction = power_grid.satisfaction_at(pos).clamp(0.0, 1.0);
        if satisfaction <= 0.0 {
            machine.powered = false;
            continue;
        }

        let Some(recipe) = recipe_opt else {
            machine.powered = true;
            work_accums.insert(pos, 0.0);
            continue;
        };

        let accum = work_accums.entry(pos).or_insert(0.0);
        if recipe.energy_per_tick > 0.0 {
            let _ = machine.tick_throttled(recipes, items, satisfaction, accum);
        } else {
            // Machine has `base_power_watts > 0.0` (or explicit consumer demand) with a zero
            // `energy_per_tick` recipe: still gate and scale progress proportionally to
            // network satisfaction.
            machine.powered = true;
            if !machine.can_fit_outputs(recipe, items) {
                continue;
            }
            if let Some(min_temp) = recipe.min_temperature
                && machine.temperature < min_temp
            {
                continue;
            }
            if !machine.has_inputs(recipe, items) {
                machine.progress = 0;
                *accum = 0.0;
                continue;
            }
            *accum += satisfaction;
            #[allow(clippy::while_float)]
            while *accum + 1e-6 >= 1.0 {
                *accum = (*accum - 1.0).max(0.0);
                let _ = machine.tick(recipes, items);
                if !machine.has_inputs(recipe, items) || !machine.can_fit_outputs(recipe, items) {
                    break;
                }
            }
        }
    }
}

fn mark_relevant(mat_id: MaterialId, table: &mut [bool; 256], has_high: &mut bool) {
    let idx = usize::from(mat_id);
    if idx < table.len() {
        table[idx] = true;
    } else {
        *has_high = true;
    }
}

const fn pos_sort_key(pos: WorldPos) -> (i64, i64, i64) {
    (pos.x, pos.y, pos.z)
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::item::ItemStack;
    use cosmos_core::voxel::Voxel;
    use cosmos_industry::{GeneratorKind, GeneratorState, MachineState, PowerConsumer};

    use crate::config::{EngineConfig, SimulationStages};
    use crate::power_net::{PowerBlockRole, PowerGridSnapshot};
    use crate::protocol::{EngineCommand, WorldSnapshot};
    use crate::runtime::EngineRuntime;
    use crate::world_state::EngineWorld;

    const COPPER_WIRE_MAT: u16 = 28;
    const STONE_MAT: u16 = 2;
    const IRON_MAT: u16 = 4;
    const FURNACE_MAT: u16 = 7;
    const IRON_ORE_MAT: u16 = 9;
    const STEEL_MAT: u16 = 29;
    const NOON_OFFSET_TICKS: u64 = 12_000;
    const MIDNIGHT_OFFSET_TICKS: u64 = 0;

    fn find_recipe_id(world: &EngineWorld, name: &str) -> u16 {
        let idx = world
            .recipes()
            .iter()
            .position(|r| r.name.as_ref() == name)
            .unwrap_or_else(|| panic!("missing recipe `{name}`"));
        u16::try_from(idx).expect("recipe index fits in u16")
    }

    fn machine_config(seed: u64) -> EngineConfig {
        let mut cfg = EngineConfig::headless_manual(seed);
        cfg.simulation.stages = SimulationStages::INDUSTRY;
        cfg
    }

    fn make_machine(
        recipe: u16,
        input_item: u16,
        input_count: u16,
        powered: bool,
        temperature: u16,
    ) -> MachineState {
        MachineState {
            recipe: Some(recipe),
            progress: 0,
            input_buffer: std::iter::once(ItemStack {
                item: input_item,
                count: input_count,
                durability: None,
            })
            .collect(),
            output_buffer: std::iter::empty().collect(),
            powered,
            temperature,
        }
    }

    fn drain_latest_snapshot(rx: &flume::Receiver<WorldSnapshot>) -> Option<WorldSnapshot> {
        let mut latest = None;
        while let Ok(s) = rx.try_recv() {
            latest = Some(s);
        }
        latest
    }

    fn setup_fuel_crusher_circuit(
        handle: &crate::runtime::EngineHandle,
        gen_pos: WorldPos,
        wire_pos: WorldPos,
        machine_pos: WorldPos,
        crusher_recipe: u16,
        ore_item: u16,
    ) {
        handle
            .send(EngineCommand::SetVoxel {
                actor: None,
                pos: wire_pos,
                voxel: Voxel::solid(COPPER_WIRE_MAT),
            })
            .expect("place wire");
        handle
            .send(EngineCommand::RegisterPowerGenerator {
                pos: gen_pos,
                state: GeneratorState::new(GeneratorKind::Fuel {
                    max_output_watts: 100.0,
                    fuel_energy_joules: 0.0,
                    burn_rate_watts: 100.0,
                    efficiency: 1.0,
                }),
            })
            .expect("register fuel generator");
        handle
            .send(EngineCommand::RegisterMachine {
                pos: machine_pos,
                machine_material: STEEL_MAT,
                state: make_machine(crusher_recipe, ore_item, 4, false, 293),
                demand_watts: Some(40.0),
            })
            .expect("register crusher");
    }

    const fn surface_pos(x: i64) -> WorldPos {
        WorldPos { x, y: 5010, z: 0 }
    }

    #[test]
    fn fuel_generator_wire_consumer_and_wire_break_via_engine_runtime() {
        let probe_world = EngineWorld::new(machine_config(1)).expect("init probe world");
        let crusher_recipe = find_recipe_id(&probe_world, "crusher_double_ore");
        let ore_item = probe_world
            .items()
            .item_for_material(IRON_ORE_MAT)
            .expect("iron ore item");

        let (handle, consumers) = EngineRuntime::spawn(machine_config(0xA11C_E001)).expect("spawn");
        let (gen_pos, wire_pos, machine_pos) = (surface_pos(0), surface_pos(1), surface_pos(2));
        setup_fuel_crusher_circuit(
            &handle,
            gen_pos,
            wire_pos,
            machine_pos,
            crusher_recipe,
            ore_item,
        );

        // Tick 1: unfueled generator -> 0 satisfaction, machine must stall.
        let _ = handle.step_once().expect("step tick 1");
        let snap1: WorldSnapshot = consumers.render_rx.recv().expect("snapshot 1");
        assert_eq!(snap1.power.summary.network_count, 1);
        assert!(snap1.power.satisfaction_at(machine_pos).abs() < 1e-6);
        let m1 = handle
            .query_machine(machine_pos)
            .expect("query")
            .expect("machine");
        assert!(!m1.powered && m1.progress == 0);

        // Fuel with 10 kJ and step 60 ticks (full crusher_double_ore duration).
        handle
            .send(EngineCommand::FuelPowerGenerator {
                pos: gen_pos,
                energy_joules: 10_000.0,
            })
            .expect("fuel generator");
        let mut snap_powered = None;
        for _ in 0..60 {
            let _ = handle.step_once().expect("step powered tick");
            if let Some(s) = drain_latest_snapshot(&consumers.render_rx) {
                snap_powered = Some(s);
            }
        }
        let snap_powered = snap_powered.expect("powered WorldSnapshot");
        assert_eq!(snap_powered.power.summary.network_count, 1);
        let net_gen = snap_powered.power.network_at(gen_pos).expect("gen net");
        let net_wire = snap_powered.power.network_at(wire_pos).expect("wire net");
        let net_mach = snap_powered
            .power
            .network_at(machine_pos)
            .expect("mach net");
        assert_eq!(net_gen.network_id, net_wire.network_id);
        assert_eq!(net_gen.network_id, net_mach.network_id);
        assert!((net_mach.total_supply_watts - 100.0).abs() < 1e-4);
        assert!((net_mach.total_demand_watts - 40.0).abs() < 1e-4);
        assert!((net_mach.satisfaction - 1.0).abs() < 1e-6);
        assert!(snap_powered.power.wire_emission_at(wire_pos) > 0.0);

        // 40 W over 3.0 s (60 * 0.05 s) = 120 J burned proportionally to load.
        let gen_snap = snap_powered.power.generator_at(gen_pos).expect("gen snap");
        let GeneratorKind::Fuel {
            fuel_energy_joules, ..
        } = gen_snap.kind
        else {
            panic!("expected fuel generator");
        };
        assert!((fuel_energy_joules - (10_000.0 - 120.0)).abs() < 1e-1);

        let m_done = handle
            .query_machine(machine_pos)
            .expect("query")
            .expect("machine");
        assert!(
            m_done.powered && m_done.output_buffer.len() == 1 && m_done.output_buffer[0].count == 2
        );

        // Break the connecting wire -> network splits, satisfaction drops to 0.0, machine stalls.
        handle
            .send(EngineCommand::SetVoxel {
                actor: None,
                pos: wire_pos,
                voxel: Voxel::VACUUM,
            })
            .expect("break wire");
        let _ = handle.step_once().expect("step after wire break");
        let snap_broken = drain_latest_snapshot(&consumers.render_rx).expect("broken snap");
        assert_eq!(snap_broken.power.summary.network_count, 2);
        assert!(snap_broken.power.satisfaction_at(machine_pos).abs() < 1e-6);
        assert!(snap_broken.power.wire_emission_at(wire_pos).abs() < 1e-6);
        let queried_net = handle
            .query_power_network_at(machine_pos)
            .expect("query net")
            .expect("disconnected consumer net");
        assert!(queried_net.satisfaction.abs() < 1e-6);
        let m_stalled = handle
            .query_machine(machine_pos)
            .expect("query")
            .expect("machine");
        assert!(!m_stalled.powered && m_stalled.progress == 0);

        handle.shutdown().expect("shutdown");
    }

    #[test]
    fn sunlight_weather_and_terrain_share_a_pole_at_any_simulation_rate() {
        let planets = cosmos_compiled_assets::planets();
        for planet in planets.iter() {
            let weather = crate::AuthoritativeSimulation::weather_planet_params(planet);
            let axis = glam::DVec3::from_array(planet.spin_axis()).as_vec3();
            assert!((axis - weather.spin_axis()).length() < 1e-6);
            for tick in [0, 123, 6_000, 17_777, 999_000] {
                let sun = super::sun_direction_for_planet(tick, planet, crate::config::TICK_RATE);
                let double = super::sun_direction_for_planet(
                    tick * 2,
                    planet,
                    std::num::NonZeroU32::new(40).unwrap(),
                );
                assert!(sun.dot(axis).abs() < 1e-6);
                assert!((sun.length() - 1.0).abs() < 1e-6);
                assert!((sun - double).length() < 1e-6);
            }
        }
    }

    #[test]
    fn solar_panel_produces_power_in_daylight_and_drops_to_zero_at_night() {
        let mut world = EngineWorld::new(machine_config(0x501A_0001)).expect("init world");
        let solar_pos = WorldPos {
            x: 0,
            y: 5010,
            z: 0,
        };
        let wire_pos = WorldPos {
            x: 1,
            y: 5010,
            z: 0,
        };
        let consumer_pos = WorldPos {
            x: 2,
            y: 5010,
            z: 0,
        };
        let roof_pos = WorldPos {
            x: 0,
            y: 5013,
            z: 0,
        };

        // Bind a material-agnostic solar generator role to IRON_MAT and place it via SetVoxel.
        let out_noon = world.step_tick(vec![
            EngineCommand::SetSolarTimeOffset {
                offset_ticks: NOON_OFFSET_TICKS,
            },
            EngineCommand::BindPowerMaterial {
                material: IRON_MAT,
                role: Some(PowerBlockRole::Generator {
                    kind: GeneratorKind::Solar {
                        peak_output_watts: 100.0,
                    },
                    enabled: true,
                }),
            },
            EngineCommand::SetVoxel {
                actor: None,
                pos: solar_pos,
                voxel: Voxel::solid(IRON_MAT),
            },
            EngineCommand::SetVoxel {
                actor: None,
                pos: wire_pos,
                voxel: Voxel::solid(COPPER_WIRE_MAT),
            },
            EngineCommand::RegisterPowerConsumer {
                pos: consumer_pos,
                consumer: PowerConsumer {
                    demand_watts: 50.0,
                    active: true,
                },
            },
        ]);
        let noon_net = out_noon
            .render_snapshot
            .power
            .network_at(consumer_pos)
            .expect("noon network");
        assert!(
            noon_net.total_supply_watts > 80.0,
            "noon solar panel should produce >80 W, got {}",
            noon_net.total_supply_watts
        );
        assert!((noon_net.satisfaction - 1.0).abs() < 1e-6);

        // Blocking sky exposure with an opaque stone block directly radially above cuts output to 0.
        let out_roofed = world.step_tick(vec![EngineCommand::SetVoxel {
            actor: None,
            pos: roof_pos,
            voxel: Voxel::solid(STONE_MAT),
        }]);
        let roofed_net = out_roofed
            .render_snapshot
            .power
            .network_at(consumer_pos)
            .expect("roofed network");
        assert!(
            roofed_net.total_supply_watts.abs() < 1e-5,
            "opaque roof must block solar output, got {}",
            roofed_net.total_supply_watts
        );
        assert!(roofed_net.satisfaction.abs() < 1e-6);

        // Remove roof and switch to midnight -> solar drops to 0.0 W at night.
        let out_night = world.step_tick(vec![
            EngineCommand::SetVoxel {
                actor: None,
                pos: roof_pos,
                voxel: Voxel::VACUUM,
            },
            EngineCommand::SetSolarTimeOffset {
                offset_ticks: MIDNIGHT_OFFSET_TICKS,
            },
        ]);
        let night_net = out_night
            .render_snapshot
            .power
            .network_at(consumer_pos)
            .expect("night network");
        assert!(
            night_net.total_supply_watts.abs() < 1e-5,
            "night solar panel must produce 0 W, got {}",
            night_net.total_supply_watts
        );
        assert!(night_net.satisfaction.abs() < 1e-6);
    }

    #[test]
    fn brownout_throttles_powered_machine_while_zero_watt_furnace_runs_unpowered() {
        let mut world = EngineWorld::new(machine_config(0xB007_0001)).expect("init world");
        let crusher_recipe = find_recipe_id(&world, "crusher_double_ore");
        let iron_ingot_recipe = find_recipe_id(&world, "iron_ingot");
        let ore_item = world
            .items()
            .item_for_material(IRON_ORE_MAT)
            .expect("iron ore item");

        let gen_pos = WorldPos {
            x: 0,
            y: 5010,
            z: 0,
        };
        let wire_pos = WorldPos {
            x: 1,
            y: 5010,
            z: 0,
        };
        let crusher_pos = WorldPos {
            x: 2,
            y: 5010,
            z: 0,
        };
        let furnace_pos = WorldPos {
            x: 10,
            y: 5010,
            z: 0,
        };

        // 40 W generator feeding an 80 W crusher -> exact 0.50 brownout satisfaction.
        // Furnace (0 W) has no power connection at all and must still run at 100% speed.
        let _ = world.step_tick(vec![
            EngineCommand::SetVoxel {
                actor: None,
                pos: wire_pos,
                voxel: Voxel::solid(COPPER_WIRE_MAT),
            },
            EngineCommand::RegisterPowerGenerator {
                pos: gen_pos,
                state: GeneratorState::new(GeneratorKind::Fuel {
                    max_output_watts: 40.0,
                    fuel_energy_joules: 100_000.0,
                    burn_rate_watts: 40.0,
                    efficiency: 1.0,
                }),
            },
            EngineCommand::RegisterMachine {
                pos: crusher_pos,
                machine_material: STEEL_MAT,
                state: make_machine(crusher_recipe, ore_item, 2, true, 293),
                demand_watts: Some(80.0),
            },
            EngineCommand::RegisterMachine {
                pos: furnace_pos,
                machine_material: FURNACE_MAT,
                state: make_machine(iron_ingot_recipe, ore_item, 1, false, 1000),
                demand_watts: None,
            },
        ]);

        // Tick 1 already ran above. Step 118 more ticks (total 119): crusher must not finish yet.
        for _ in 0..118 {
            let out = world.step_tick(Vec::new());
            assert!((out.render_snapshot.power.satisfaction_at(crusher_pos) - 0.5).abs() < 1e-6);
        }
        assert!(
            world.machines_state()[&crusher_pos]
                .output_buffer
                .is_empty()
        );
        assert!(world.machines_state()[&furnace_pos].powered);
        assert_eq!(world.machines_state()[&furnace_pos].progress, 119);

        // Tick 120 completes the 0.5x brownout crusher (60 / 0.5 = 120 ticks).
        let _ = world.step_tick(Vec::new());
        assert_eq!(world.machines_state()[&crusher_pos].output_buffer.len(), 1);
        assert_eq!(
            world.machines_state()[&crusher_pos].output_buffer[0].count,
            2
        );

        // Step 80 more ticks (total 200): zero-watt furnace completes iron_ingot unpowered.
        for _ in 0..80 {
            let _ = world.step_tick(Vec::new());
        }
        assert_eq!(world.machines_state()[&furnace_pos].output_buffer.len(), 1);
        assert_eq!(
            world.machines_state()[&furnace_pos].output_buffer[0].count,
            1
        );
    }

    #[test]
    fn material_agnostic_bindings_attach_on_place_and_detach_on_break_and_evict() {
        let mut world = EngineWorld::new(machine_config(0xB10D_0001)).expect("init world");
        let gen_pos = WorldPos {
            x: 31,
            y: 5010,
            z: 0,
        };
        let wire_pos = WorldPos {
            x: 32,
            y: 5010,
            z: 0,
        };
        let con_pos = WorldPos {
            x: 33,
            y: 5010,
            z: 0,
        };

        let out = world.step_tick(vec![
            EngineCommand::BindPowerMaterial {
                material: IRON_MAT,
                role: Some(PowerBlockRole::Generator {
                    kind: GeneratorKind::Nuclear {
                        max_output_watts: 500.0,
                        fuel_energy_joules: 1_000_000.0,
                        throttle: 1.0,
                    },
                    enabled: true,
                }),
            },
            EngineCommand::BindPowerMaterial {
                material: STONE_MAT,
                role: Some(PowerBlockRole::Wire),
            },
            EngineCommand::BindPowerMaterial {
                material: STEEL_MAT,
                role: Some(PowerBlockRole::Consumer {
                    demand_watts: 250.0,
                    active: true,
                }),
            },
            EngineCommand::SetVoxel {
                actor: None,
                pos: gen_pos,
                voxel: Voxel::solid(IRON_MAT),
            },
            EngineCommand::SetVoxel {
                actor: None,
                pos: wire_pos,
                voxel: Voxel::solid(STONE_MAT),
            },
            EngineCommand::SetVoxel {
                actor: None,
                pos: con_pos,
                voxel: Voxel::solid(STEEL_MAT),
            },
        ]);

        assert_eq!(out.render_snapshot.power.summary.network_count, 1);
        assert!((out.render_snapshot.power.satisfaction_at(con_pos) - 1.0).abs() < 1e-6);

        // Break consumer voxel -> consumer detaches cleanly.
        let out_after_break = world.step_tick(vec![EngineCommand::SetVoxel {
            actor: None,
            pos: con_pos,
            voxel: Voxel::VACUUM,
        }]);
        assert_eq!(
            out_after_break.render_snapshot.power.summary.consumer_count,
            0
        );

        // Evict chunk containing wire_pos -> extra wire detaches cleanly.
        let wire_chunk: ChunkCoord = wire_pos.to_chunk_and_local().0;
        let _ = world.step_tick(vec![EngineCommand::EvictChunk { coord: wire_chunk }]);
        assert!(!world.power_grid().extra_wires.contains(&wire_pos));
        assert!(world.power_grid().generators.contains_key(&gen_pos));
    }

    fn run_power_determinism_scenario(
        reverse_registration_order: bool,
    ) -> ([u8; 32], PowerGridSnapshot) {
        let mut world = EngineWorld::new(machine_config(0xDE7E_501A)).expect("init world");
        let gen_a = WorldPos {
            x: 0,
            y: 5010,
            z: 0,
        };
        let wire_a = WorldPos {
            x: 1,
            y: 5010,
            z: 0,
        };
        let con_a = WorldPos {
            x: 2,
            y: 5010,
            z: 0,
        };
        let solar_b = WorldPos {
            x: 6,
            y: 5010,
            z: 0,
        };
        let wire_b = WorldPos {
            x: 7,
            y: 5010,
            z: 0,
        };
        let con_b = WorldPos {
            x: 8,
            y: 5010,
            z: 0,
        };

        let mut setup = vec![
            EngineCommand::SetSolarTimeOffset {
                offset_ticks: NOON_OFFSET_TICKS,
            },
            EngineCommand::SetVoxel {
                actor: None,
                pos: wire_a,
                voxel: Voxel::solid(COPPER_WIRE_MAT),
            },
            EngineCommand::SetVoxel {
                actor: None,
                pos: wire_b,
                voxel: Voxel::solid(COPPER_WIRE_MAT),
            },
            EngineCommand::RegisterPowerGenerator {
                pos: gen_a,
                state: GeneratorState::new(GeneratorKind::Fuel {
                    max_output_watts: 80.0,
                    fuel_energy_joules: 5_000.0,
                    burn_rate_watts: 80.0,
                    efficiency: 0.9,
                }),
            },
            EngineCommand::RegisterPowerConsumer {
                pos: con_a,
                consumer: PowerConsumer {
                    demand_watts: 120.0,
                    active: true,
                },
            },
            EngineCommand::RegisterPowerGenerator {
                pos: solar_b,
                state: GeneratorState::new(GeneratorKind::Solar {
                    peak_output_watts: 150.0,
                }),
            },
            EngineCommand::RegisterPowerConsumer {
                pos: con_b,
                consumer: PowerConsumer {
                    demand_watts: 60.0,
                    active: true,
                },
            },
        ];
        if reverse_registration_order {
            setup[1..].reverse();
        }

        let _ = world.step_tick(setup);
        let mut last_power = PowerGridSnapshot::default();
        for _ in 0..19 {
            let out = world.step_tick(Vec::new());
            last_power = out.render_snapshot.power;
        }
        (world.compute_digest().hash, last_power)
    }

    #[test]
    fn world_snapshot_power_grid_and_checksum_are_deterministic_and_order_independent() {
        let (hash_fwd, snap_fwd) = run_power_determinism_scenario(false);
        let (hash_rev, snap_rev) = run_power_determinism_scenario(true);

        assert_eq!(snap_fwd.summary.network_count, 2);
        assert_eq!(snap_fwd, snap_rev);
        assert_eq!(hash_fwd, hash_rev);

        // Concurrent threads executing the same scenario must also match bit-for-bit.
        let handles: Vec<_> = (0..4)
            .map(|i| std::thread::spawn(move || run_power_determinism_scenario(i % 2 == 1)))
            .collect();
        for handle in handles {
            let (hash, snap) = handle.join().expect("thread finished");
            assert_eq!(hash, hash_fwd);
            assert_eq!(snap, snap_fwd);
        }
    }
}
