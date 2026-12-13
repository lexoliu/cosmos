//! Union-Find power grid connectivity, fuel/solar/nuclear generation, brownout throttling,
//! dynamic wire emission, and analytical offline generator catch-up.

use petgraph::unionfind::UnionFind;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::item::{ItemId, ItemKind, ItemRegistry};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::signal::SignalBehavior;
use cosmos_simulate::{ActiveChunks, SimKind};
use cosmos_voxel::VoxelWorld;

use crate::agriculture::compute_light_at;

/// Connected electrical power network discovered via Union-Find across wires and equipment.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerNetwork {
    /// Deterministic network identifier.
    pub id: u64,
    /// Generator positions belonging to this network.
    pub generators: SmallVec<[WorldPos; 8]>,
    /// Consumer positions belonging to this network.
    pub consumers: SmallVec<[WorldPos; 32]>,
    /// Total electrical supply in watts (`W`).
    pub total_supply: f32,
    /// Total electrical demand in watts (`W`).
    pub total_demand: f32,
    /// Supply-to-demand ratio clamped to `[0.0, 1.0]`.
    pub satisfaction: f32,
}

impl PowerNetwork {
    /// Updates `total_supply`, `total_demand`, and proportional `satisfaction` (`0.0..=1.0`).
    pub fn rebalance(&mut self, supply: f32, demand: f32) {
        self.total_supply = if supply.is_finite() {
            supply.max(0.0)
        } else {
            0.0
        };
        self.total_demand = if demand.is_finite() {
            demand.max(0.0)
        } else {
            0.0
        };
        self.satisfaction = if self.total_demand == 0.0 {
            1.0
        } else {
            (self.total_supply / self.total_demand).clamp(0.0, 1.0)
        };
    }
}

/// Electrical generator archetype and fuel/output parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GeneratorKind {
    /// Combustion generator consuming stored fuel energy (joules).
    Fuel {
        /// Maximum electrical output in watts (`W`).
        max_output_watts: f32,
        /// Remaining chemical fuel energy in joules (`J`).
        fuel_energy_joules: f32,
        /// Fuel burn rate in watts (`J/s`).
        burn_rate_watts: f32,
        /// Thermal-to-electrical conversion efficiency (`0.0..=1.0`).
        efficiency: f32,
    },
    /// Photovoltaic panel generating power proportional to optical sky/emissive light.
    Solar {
        /// Peak output in watts (`W`) at full `1.0` illumination.
        peak_output_watts: f32,
    },
    /// Fission reactor producing steady high output while fissile fuel remains.
    Nuclear {
        /// Maximum electrical output in watts (`W`).
        max_output_watts: f32,
        /// Remaining fissile energy in joules (`J`).
        fuel_energy_joules: f32,
        /// Control rod throttle fraction (`0.0..=1.0`).
        throttle: f32,
    },
}

/// Per-block runtime state for an electrical generator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeneratorState {
    /// Generator archetype and internal fuel store.
    pub kind: GeneratorKind,
    /// Whether the generator is switched on.
    pub enabled: bool,
    /// Output produced during the most recent tick in watts (`W`).
    pub last_output_watts: f32,
}

/// Analytical offline fast-forward summary for a generator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeneratorCatchUpReport {
    /// Equivalent active ticks sustained by stored fuel.
    pub active_ticks_equivalent: f32,
    /// Total electrical energy generated in joules (`J`).
    pub energy_generated_joules: f32,
    /// Total fuel energy consumed in joules (`J`).
    pub fuel_consumed_joules: f32,
}

impl GeneratorState {
    /// Creates an enabled generator of `kind` with zero initial `last_output_watts`.
    #[must_use]
    pub const fn new(kind: GeneratorKind) -> Self {
        Self {
            kind,
            enabled: true,
            last_output_watts: 0.0,
        }
    }

    /// Adds `energy_joules` to `Fuel` or `Nuclear` generators.
    pub fn insert_fuel(&mut self, energy_joules: f32) {
        if !energy_joules.is_finite() || energy_joules <= 0.0 {
            return;
        }
        match &mut self.kind {
            GeneratorKind::Fuel {
                fuel_energy_joules, ..
            }
            | GeneratorKind::Nuclear {
                fuel_energy_joules, ..
            } => {
                *fuel_energy_joules += energy_joules;
            }
            GeneratorKind::Solar { .. } => {}
        }
    }

    /// Inserts `count` units of a `Fuel` item from `items`, returning `false` if incompatible.
    pub fn insert_fuel_item(&mut self, item_id: ItemId, count: u16, items: &ItemRegistry) -> bool {
        let Some(def) = items.get(item_id) else {
            return false;
        };
        let ItemKind::Fuel { energy_per_unit } = def.kind else {
            return false;
        };
        if matches!(self.kind, GeneratorKind::Solar { .. }) || count == 0 {
            return false;
        }
        self.insert_fuel(energy_per_unit * f32::from(count));
        true
    }

    /// Returns stored fuel energy in joules (`0.0` for solar panels).
    #[must_use]
    pub const fn remaining_fuel_joules(&self) -> f32 {
        match self.kind {
            GeneratorKind::Fuel {
                fuel_energy_joules, ..
            }
            | GeneratorKind::Nuclear {
                fuel_energy_joules, ..
            } => fuel_energy_joules,
            GeneratorKind::Solar { .. } => 0.0,
        }
    }

    /// Advances fuel consumption by `dt_seconds` and returns supplied power in watts (`W`).
    pub fn step_output(&mut self, light_factor: f32, dt_seconds: f32) -> f32 {
        if !self.enabled || dt_seconds <= 0.0 {
            self.last_output_watts = 0.0;
            return 0.0;
        }
        let watts = match &mut self.kind {
            GeneratorKind::Fuel {
                max_output_watts,
                fuel_energy_joules,
                burn_rate_watts,
                efficiency,
            } => {
                let burn_w = burn_rate_watts.max(0.0);
                let needed_j = burn_w * dt_seconds;
                if *fuel_energy_joules <= 0.0 || burn_w <= 0.0 {
                    0.0
                } else {
                    let consumed = fuel_energy_joules.min(needed_j);
                    *fuel_energy_joules -= consumed;
                    let scale = consumed / needed_j;
                    let eff = efficiency.clamp(0.0, 1.0);
                    (burn_w * eff).min(max_output_watts.max(0.0)) * scale
                }
            }
            GeneratorKind::Solar { peak_output_watts } => {
                peak_output_watts.max(0.0) * light_factor.clamp(0.0, 1.0)
            }
            GeneratorKind::Nuclear {
                max_output_watts,
                fuel_energy_joules,
                throttle,
            } => {
                let target_w = max_output_watts.max(0.0) * throttle.clamp(0.0, 1.0);
                let needed_j = target_w * dt_seconds;
                if *fuel_energy_joules <= 0.0 || target_w <= 0.0 {
                    0.0
                } else {
                    let consumed = fuel_energy_joules.min(needed_j);
                    *fuel_energy_joules -= consumed;
                    target_w * (consumed / needed_j)
                }
            }
        };
        self.last_output_watts = watts;
        watts
    }

    /// Analytically integrates fuel consumption and electrical output over `elapsed_ticks`
    /// in O(1) without running tick-by-tick loops.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn catch_up_analytical(
        &mut self,
        elapsed_ticks: u64,
        load_factor: f32,
        light_factor: f32,
        dt_seconds: f32,
    ) -> GeneratorCatchUpReport {
        if !self.enabled || elapsed_ticks == 0 || dt_seconds <= 0.0 {
            return GeneratorCatchUpReport {
                active_ticks_equivalent: 0.0,
                energy_generated_joules: 0.0,
                fuel_consumed_joules: 0.0,
            };
        }
        let load = load_factor.clamp(0.0, 1.0);
        let total_time_s = (elapsed_ticks as f64) * f64::from(dt_seconds);
        match &mut self.kind {
            GeneratorKind::Fuel {
                max_output_watts,
                fuel_energy_joules,
                burn_rate_watts,
                efficiency,
            } => {
                let effective_burn_w = f64::from(burn_rate_watts.max(0.0)) * f64::from(load);
                if effective_burn_w <= 0.0 || *fuel_energy_joules <= 0.0 {
                    self.last_output_watts = 0.0;
                    return GeneratorCatchUpReport {
                        active_ticks_equivalent: 0.0,
                        energy_generated_joules: 0.0,
                        fuel_consumed_joules: 0.0,
                    };
                }
                let max_burnable_j = effective_burn_w * total_time_s;
                let available_j = f64::from((*fuel_energy_joules).max(0.0));
                let consumed_j = available_j.min(max_burnable_j);
                *fuel_energy_joules = (available_j - consumed_j).max(0.0) as f32;
                let active_s = consumed_j / effective_burn_w;
                let active_ticks = (active_s / f64::from(dt_seconds)) as f32;
                let output_w = f64::from(
                    (burn_rate_watts.max(0.0) * efficiency.clamp(0.0, 1.0))
                        .min(max_output_watts.max(0.0)),
                ) * f64::from(load);
                let energy_gen = (output_w * active_s) as f32;
                self.last_output_watts = if *fuel_energy_joules > 0.0 {
                    output_w as f32
                } else {
                    0.0
                };
                GeneratorCatchUpReport {
                    active_ticks_equivalent: active_ticks,
                    energy_generated_joules: energy_gen,
                    fuel_consumed_joules: consumed_j as f32,
                }
            }
            GeneratorKind::Nuclear {
                max_output_watts,
                fuel_energy_joules,
                throttle,
            } => {
                let output_w = f64::from(max_output_watts.max(0.0) * throttle.clamp(0.0, 1.0))
                    * f64::from(load);
                if output_w <= 0.0 || *fuel_energy_joules <= 0.0 {
                    self.last_output_watts = 0.0;
                    return GeneratorCatchUpReport {
                        active_ticks_equivalent: 0.0,
                        energy_generated_joules: 0.0,
                        fuel_consumed_joules: 0.0,
                    };
                }
                let max_burnable_j = output_w * total_time_s;
                let available_j = f64::from((*fuel_energy_joules).max(0.0));
                let consumed_j = available_j.min(max_burnable_j);
                *fuel_energy_joules = (available_j - consumed_j).max(0.0) as f32;
                let active_s = consumed_j / output_w;
                self.last_output_watts = if *fuel_energy_joules > 0.0 {
                    output_w as f32
                } else {
                    0.0
                };
                GeneratorCatchUpReport {
                    active_ticks_equivalent: (active_s / f64::from(dt_seconds)) as f32,
                    energy_generated_joules: consumed_j as f32,
                    fuel_consumed_joules: consumed_j as f32,
                }
            }
            GeneratorKind::Solar { peak_output_watts } => {
                let watts = peak_output_watts.max(0.0) * light_factor.clamp(0.0, 1.0);
                self.last_output_watts = watts;
                GeneratorCatchUpReport {
                    active_ticks_equivalent: elapsed_ticks as f32,
                    energy_generated_joules: (f64::from(watts) * total_time_s) as f32,
                    fuel_consumed_joules: 0.0,
                }
            }
        }
    }
}

/// Electrical load descriptor for a machine, light, sensor, or processor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerConsumer {
    /// Active electrical draw in watts (`W`).
    pub demand_watts: f32,
    /// Whether this consumer is currently drawing load.
    pub active: bool,
}

/// Summary statistics from one power-network step.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct PowerStepStats {
    /// Number of active power networks discovered.
    pub network_count: usize,
    /// Sum of supply across all networks in watts (`W`).
    pub total_supply_watts: f32,
    /// Sum of demand across all networks in watts (`W`).
    pub total_demand_watts: f32,
    /// Count of powered wire voxels with non-zero emission.
    pub powered_wires: usize,
}

/// Authoritative power grid state tracking generators, consumers, networks, and wire glow.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerGridState {
    /// Registered generators keyed by world position.
    pub generators: FxHashMap<WorldPos, GeneratorState>,
    /// Registered consumers keyed by world position.
    pub consumers: FxHashMap<WorldPos, PowerConsumer>,
    /// Solved connected power networks from the most recent step.
    pub networks: Vec<PowerNetwork>,
    /// Per-consumer satisfaction ratio (`0.0..=1.0`).
    pub consumer_satisfaction: FxHashMap<WorldPos, f32>,
    /// Dynamic per-wire emission levels (`0.0` when unpowered).
    pub wire_emissions: FxHashMap<WorldPos, f32>,
    /// Nominal emissive radiance on fully powered wires.
    pub base_wire_emission: f32,
}

impl Default for PowerGridState {
    fn default() -> Self {
        Self {
            generators: FxHashMap::default(),
            consumers: FxHashMap::default(),
            networks: Vec::new(),
            consumer_satisfaction: FxHashMap::default(),
            wire_emissions: FxHashMap::default(),
            base_wire_emission: 0.25,
        }
    }
}

impl PowerGridState {
    /// Evaluates power networks across all active `SimKind::Signal` chunks in `active_chunks`.
    pub fn step_active(
        &mut self,
        world: &VoxelWorld,
        active_chunks: &ActiveChunks,
        materials: &MaterialRegistry,
        planet_center: Option<WorldPos>,
        sky_light: f32,
        dt_seconds: f32,
    ) -> PowerStepStats {
        let mut active = active_chunks.iter(SimKind::Signal).collect::<Vec<_>>();
        active.sort_by_key(|c| (c.x, c.y, c.z));
        self.step(
            world,
            &active,
            materials,
            planet_center,
            sky_light,
            dt_seconds,
        )
    }

    /// Discovers connected power networks via `UnionFind`, steps generators, balances
    /// brownout ratios, and updates dynamic wire emissions.
    pub fn step(
        &mut self,
        world: &VoxelWorld,
        active_chunks: &[ChunkCoord],
        materials: &MaterialRegistry,
        planet_center: Option<WorldPos>,
        sky_light: f32,
        dt_seconds: f32,
    ) -> PowerStepStats {
        let conductive_nodes = self.collect_conductive_nodes(world, active_chunks, materials);
        let ordered_components = partition_connected_components(&conductive_nodes);

        self.networks.clear();
        self.consumer_satisfaction.clear();
        self.wire_emissions.clear();

        let mut stats = PowerStepStats::default();
        for (idx, comp) in ordered_components.into_iter().enumerate() {
            self.solve_component(
                idx,
                comp,
                &conductive_nodes,
                world,
                materials,
                planet_center,
                sky_light,
                dt_seconds,
                &mut stats,
            );
        }

        stats.network_count = self.networks.len();
        stats
    }

    fn collect_conductive_nodes(
        &self,
        world: &VoxelWorld,
        active_chunks: &[ChunkCoord],
        materials: &MaterialRegistry,
    ) -> FxHashMap<WorldPos, bool> {
        let mut conductive_nodes = FxHashMap::<WorldPos, bool>::default();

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
                if matches!(def.signal, SignalBehavior::Wire { .. }) {
                    conductive_nodes.insert(coord.to_world_pos(local), true);
                } else if def.signal != SignalBehavior::None {
                    conductive_nodes
                        .entry(coord.to_world_pos(local))
                        .or_insert(false);
                }
            }
        }
        for &pos in self.generators.keys().chain(self.consumers.keys()) {
            conductive_nodes.entry(pos).or_insert(false);
        }
        conductive_nodes
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_component(
        &mut self,
        idx: usize,
        comp: Vec<WorldPos>,
        conductive_nodes: &FxHashMap<WorldPos, bool>,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        planet_center: Option<WorldPos>,
        sky_light: f32,
        dt_seconds: f32,
        stats: &mut PowerStepStats,
    ) {
        let mut generators = SmallVec::<[WorldPos; 8]>::new();
        let mut consumers = SmallVec::<[WorldPos; 32]>::new();
        let mut wires = Vec::new();
        let mut supply = 0.0f32;
        let mut demand = 0.0f32;

        for pos in comp {
            if conductive_nodes.get(&pos).copied().unwrap_or(false) {
                wires.push(pos);
            }
            if let Some(gen_state) = self.generators.get_mut(&pos) {
                generators.push(pos);
                let light = match gen_state.kind {
                    GeneratorKind::Solar { .. } => compute_light_at(
                        world,
                        pos,
                        materials,
                        planet_center,
                        sky_light,
                        12,
                        4,
                        0.1,
                    ),
                    _ => 1.0,
                };
                supply += gen_state.step_output(light, dt_seconds);
            }
            if let Some(consumer) = self.consumers.get(&pos) {
                consumers.push(pos);
                if consumer.active {
                    demand += consumer.demand_watts.max(0.0);
                }
            }
        }

        if generators.is_empty() && consumers.is_empty() {
            for wire in wires {
                self.wire_emissions.insert(wire, 0.0);
            }
            return;
        }

        let mut network = PowerNetwork {
            id: (idx as u64) + 1,
            generators,
            consumers: consumers.clone(),
            total_supply: 0.0,
            total_demand: 0.0,
            satisfaction: 0.0,
        };
        network.rebalance(supply, demand);

        for pos in consumers {
            self.consumer_satisfaction.insert(pos, network.satisfaction);
        }

        let wire_emission = if network.total_supply > 0.0 {
            let factor = if network.total_demand > 0.0 {
                network.satisfaction.clamp(0.1, 1.0)
            } else {
                1.0
            };
            self.base_wire_emission.max(0.0) * factor
        } else {
            0.0
        };
        for wire in wires {
            self.wire_emissions.insert(wire, wire_emission);
            if wire_emission > 0.0 {
                stats.powered_wires += 1;
            }
        }

        stats.total_supply_watts += network.total_supply;
        stats.total_demand_watts += network.total_demand;
        self.networks.push(network);
    }

    /// Returns the most recent satisfaction ratio (`0.0..=1.0`) for consumer `pos`.
    #[must_use]
    pub fn satisfaction_at(&self, pos: WorldPos) -> f32 {
        self.consumer_satisfaction.get(&pos).copied().unwrap_or(0.0)
    }

    /// Returns the dynamic emission level for wire voxel `pos` (`0.0` if dark).
    #[must_use]
    pub fn wire_emission_at(&self, pos: WorldPos) -> f32 {
        self.wire_emissions.get(&pos).copied().unwrap_or(0.0)
    }
}

fn partition_connected_components(
    conductive_nodes: &FxHashMap<WorldPos, bool>,
) -> Vec<Vec<WorldPos>> {
    let mut positions = conductive_nodes.keys().copied().collect::<Vec<_>>();
    positions.sort_by_key(|p| (p.x, p.y, p.z));

    if positions.is_empty() {
        return Vec::new();
    }

    let index_by_pos = positions
        .iter()
        .enumerate()
        .map(|(i, &pos)| (pos, i))
        .collect::<FxHashMap<_, _>>();
    let mut uf = UnionFind::new(positions.len());

    for (i, &pos) in positions.iter().enumerate() {
        for dir in Direction::all() {
            let (dx, dy, dz) = dir.offset();
            let nb = WorldPos {
                x: pos.x + i64::from(dx),
                y: pos.y + i64::from(dy),
                z: pos.z + i64::from(dz),
            };
            if let Some(&j) = index_by_pos.get(&nb) {
                uf.union(i, j);
            }
        }
    }

    let mut components: FxHashMap<usize, Vec<WorldPos>> = FxHashMap::default();
    for (i, &pos) in positions.iter().enumerate() {
        components.entry(uf.find(i)).or_default().push(pos);
    }

    let mut ordered_components = components.into_values().collect::<Vec<_>>();
    for comp in &mut ordered_components {
        comp.sort_by_key(|p| (p.x, p.y, p.z));
    }
    ordered_components.sort_by_key(|comp| (comp[0].x, comp[0].y, comp[0].z));
    ordered_components
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use smallvec::smallvec;

    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::material::{MaterialDef, MaterialRegistry, Phase, StaticMaterialEntry};
    use cosmos_core::signal::SignalBehavior;
    use cosmos_core::text::GameStr;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::{GeneratorKind, GeneratorState, PowerConsumer, PowerGridState, PowerNetwork};

    const MAT_AIR: u16 = 1;
    const MAT_WIRE: u16 = 2;
    const MAT_GLASS: u16 = 3;
    const MAT_STONE: u16 = 4;

    fn si_solid(name: &'static str, opacity: f32) -> MaterialDef {
        let mut def = MaterialDef::vacuum();
        def.display_name_key = GameStr::Borrowed(name);
        def.phase_at_293k = Phase::Solid;
        def.density = 2500.0;
        def.molar_mass = 0.06;
        def.melting_point = 1500.0;
        def.boiling_point = 3000.0;
        def.specific_heat = 800.0;
        def.sound_speed = 4000.0;
        def.optical.opacity = opacity;
        def
    }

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

    fn power_materials() -> MaterialRegistry {
        let mut wire = si_solid("material.wire", 1.0);
        wire.density = 8960.0;
        wire.signal = SignalBehavior::Wire { max_channels: 16 };

        let glass = si_solid("material.glass", 0.1);
        let stone = si_solid("material.stone", 1.0);

        MaterialRegistry::from_static_entries(Box::leak(Box::new([
            StaticMaterialEntry {
                name: "air",
                id: MAT_AIR,
                def: si_air(),
            },
            StaticMaterialEntry {
                name: "wire",
                id: MAT_WIRE,
                def: wire,
            },
            StaticMaterialEntry {
                name: "glass",
                id: MAT_GLASS,
                def: glass,
            },
            StaticMaterialEntry {
                name: "stone",
                id: MAT_STONE,
                def: stone,
            },
        ])))
    }

    #[test]
    fn power_network_rebalances_to_brownout_ratio() {
        let mut network = PowerNetwork {
            id: 1,
            generators: smallvec![WorldPos { x: 0, y: 0, z: 0 }],
            consumers: smallvec![WorldPos { x: 1, y: 0, z: 0 }],
            total_supply: 0.0,
            total_demand: 0.0,
            satisfaction: 0.0,
        };
        network.rebalance(20.0, 40.0);
        assert!((network.satisfaction - 0.5).abs() < 1e-6);
    }

    #[test]
    fn union_find_power_grid_computes_brownout_and_wire_emission() {
        let materials = power_materials();
        let mut world = VoxelWorld::new();
        let mut grid = PowerGridState::default();

        let gen_pos = WorldPos { x: 0, y: 1, z: 0 };
        let w1 = WorldPos { x: 1, y: 1, z: 0 };
        let w2 = WorldPos { x: 2, y: 1, z: 0 };
        let c1 = WorldPos { x: 3, y: 1, z: 0 };

        for w in [w1, w2] {
            let _ = world.set_voxel(w, Voxel::solid(MAT_WIRE));
        }
        grid.generators.insert(
            gen_pos,
            GeneratorState::new(GeneratorKind::Fuel {
                max_output_watts: 100.0,
                fuel_energy_joules: 1000.0,
                burn_rate_watts: 50.0,
                efficiency: 1.0,
            }),
        );
        grid.consumers.insert(
            c1,
            PowerConsumer {
                demand_watts: 100.0,
                active: true,
            },
        );

        let dark_wire = WorldPos { x: 10, y: 1, z: 0 };
        let _ = world.set_voxel(dark_wire, Voxel::solid(MAT_WIRE));

        let stats = grid.step(
            &world,
            &[ChunkCoord { x: 0, y: 0, z: 0 }],
            &materials,
            None,
            1.0,
            0.05,
        );
        assert_eq!(stats.network_count, 1);
        assert!((grid.satisfaction_at(c1) - 0.5).abs() < 1e-5);
        assert!(grid.wire_emission_at(w1) > 0.0);
        assert!(grid.wire_emission_at(w2) > 0.0);
        assert!(grid.wire_emission_at(dark_wire).abs() < 1e-6);
    }

    #[test]
    fn solar_generator_respects_glass_and_opaque_roofs() {
        let materials = power_materials();
        let mut world = VoxelWorld::new();
        let mut grid = PowerGridState::default();

        let solar_glass = WorldPos { x: 1, y: 1, z: 0 };
        let solar_stone = WorldPos { x: 5, y: 1, z: 0 };
        let _ = world.set_voxel(WorldPos { x: 1, y: 3, z: 0 }, Voxel::solid(MAT_GLASS));
        let _ = world.set_voxel(WorldPos { x: 5, y: 3, z: 0 }, Voxel::solid(MAT_STONE));
        grid.generators.insert(
            solar_glass,
            GeneratorState::new(GeneratorKind::Solar {
                peak_output_watts: 100.0,
            }),
        );
        grid.generators.insert(
            solar_stone,
            GeneratorState::new(GeneratorKind::Solar {
                peak_output_watts: 100.0,
            }),
        );

        let _ = grid.step(
            &world,
            &[ChunkCoord { x: 0, y: 0, z: 0 }],
            &materials,
            None,
            1.0,
            0.05,
        );
        assert!((grid.generators[&solar_glass].last_output_watts - 90.0).abs() < 1e-3);
        assert!(grid.generators[&solar_stone].last_output_watts.abs() < 1e-6);
    }

    #[test]
    fn analytical_fuel_catch_up_matches_tick_by_tick_integration() {
        let mut tick_gen = GeneratorState::new(GeneratorKind::Fuel {
            max_output_watts: 100.0,
            fuel_energy_joules: 500.0,
            burn_rate_watts: 40.0,
            efficiency: 0.75,
        });
        let mut analytical_gen = tick_gen;

        let mut tick_energy = 0.0f32;
        for _ in 0..300 {
            tick_energy = tick_gen.step_output(1.0, 0.05).mul_add(0.05, tick_energy);
        }
        let report = analytical_gen.catch_up_analytical(300, 1.0, 1.0, 0.05);

        assert!(
            (tick_gen.remaining_fuel_joules() - analytical_gen.remaining_fuel_joules()).abs()
                < 1e-3
        );
        assert!((tick_energy - report.energy_generated_joules).abs() < 1e-2);
    }

    proptest! {
        #[test]
        fn power_network_satisfaction_stays_in_valid_range(
            supply in -1000.0f32..1000.0,
            demand in -1000.0f32..1000.0,
        ) {
            let mut network = PowerNetwork {
                id: 7,
                generators: smallvec![],
                consumers: smallvec![],
                total_supply: 0.0,
                total_demand: 0.0,
                satisfaction: 0.0,
            };

            network.rebalance(supply, demand);

            prop_assert!(network.total_supply >= 0.0);
            prop_assert!(network.total_demand >= 0.0);
            prop_assert!((0.0..=1.0).contains(&network.satisfaction));
            if network.total_demand == 0.0 {
                prop_assert!((network.satisfaction - 1.0).abs() < f32::EPSILON);
            }
        }
    }
}
