//! Stoichiometric oxygen-coupled combustion solver.
//!
//! Burning solids (`material != 0`, `T >= ignition_point`) require an adjacent open
//! cell carrying `oxygen` or breathable `air` above `min_oxygen_partial_pressure_pa`.
//! Each tick:
//! - Consumes fuel mass and local `O2` stoichiometrically (`1 mol O2 -> 1 mol CO2`),
//! - Emits `carbon_dioxide` gas with ideal-gas pressure update `P = n * R * T / V`,
//! - Injects reaction enthalpy scaled by volumetric heat capacity `ρ * c_p`, biased
//!   downwind when a [`WeatherState`] wind field is provided,
//! - Converts the burning solid voxel into granular `ash` once its full voxel mass
//!   has oxidised, and
//! - Extinguishes immediately in vacuum (`P_O2 == 0`) without mutating vacuum pressure.

use glam::Vec3;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_voxel::VoxelWorld;

use crate::active::sort_chunks_morton;
use crate::compat::{
    SimSalt, chunk_rng, material_molar_mass, set_voxel_fluid_type, set_voxel_temperature_k,
    voxel_fluid_type, voxel_pressure_pa, voxel_temperature_k, world_pos_morton_code,
};
use crate::fluid::{ideal_gas_pressure_pa, is_gas_voxel, update_gas_pressure, voxel_fluid_species};
use crate::weather::WeatherState;

/// Molar mass of diatomic oxygen `O2` (kg/mol).
pub const OXYGEN_MOLAR_MASS_KG_PER_MOL: f64 = 0.031_999;

/// Molar mass of carbon dioxide `CO2` (kg/mol).
pub const CO2_MOLAR_MASS_KG_PER_MOL: f64 = 0.044_01;

/// Mole fraction of `O2` in breathable dry air (`20.95%`).
pub const AIR_OXYGEN_MOLE_FRACTION: f64 = 0.2095;

/// Mass fraction of `O2` in breathable dry air (`23.14%`).
pub const AIR_OXYGEN_MASS_FRACTION: f64 = 0.2314;

/// Default minimum oxygen partial pressure `P_O2` (Pa) to sustain flame (`10 kPa`).
pub const DEFAULT_MIN_OXYGEN_PARTIAL_PRESSURE_PA: f32 = 10_000.0;

/// Default stoichiometric oxygen-to-fuel mass ratio (`6 O2 / C6H10O5 ≈ 1.184`).
pub const DEFAULT_STOICH_O2_PER_FUEL_MASS: f64 = 1.184;

/// Default specific combustion enthalpy for woody biomass (16 MJ/kg).
pub const DEFAULT_COMBUSTION_ENTHALPY_J_PER_KG: f64 = 16_000_000.0;

/// Configuration for a combustion simulation tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurningStepConfig {
    /// Tick duration in seconds (default `0.05` s = 20 Hz).
    pub dt_seconds: f32,
    /// Minimum oxygen partial pressure `P_O2` (Pa) required to sustain combustion.
    pub min_oxygen_partial_pressure_pa: f32,
    /// Reaction enthalpy released per kg of consumed fuel (J/kg).
    pub combustion_enthalpy_j_per_kg: f64,
    /// Stoichiometric oxygen mass consumed per kg of oxidised fuel (kg O2 / kg fuel).
    pub stoich_o2_per_fuel_mass: f64,
    /// Maximum fraction of a fuel voxel's mass burned per second when oxygen is abundant.
    pub burn_rate_fraction_per_s: f32,
    /// Share of released reaction enthalpy retained by the burning fuel voxel (`0.0..=1.0`).
    pub fuel_heat_fraction: f32,
    /// Downwind convection bias gain applied to `wind_vec.dot(dir)` (`s/m`).
    pub wind_bias_gain: f32,
    /// World seed for deterministic `SimSalt::CombustionSpread` sampling.
    pub world_seed: u64,
    /// Authoritative simulation tick index for deterministic sampling.
    pub tick: u64,
}

impl Default for BurningStepConfig {
    fn default() -> Self {
        Self {
            dt_seconds: 0.05,
            min_oxygen_partial_pressure_pa: DEFAULT_MIN_OXYGEN_PARTIAL_PRESSURE_PA,
            combustion_enthalpy_j_per_kg: DEFAULT_COMBUSTION_ENTHALPY_J_PER_KG,
            stoich_o2_per_fuel_mass: DEFAULT_STOICH_O2_PER_FUEL_MASS,
            burn_rate_fraction_per_s: 0.2,
            fuel_heat_fraction: 0.4,
            wind_bias_gain: 0.5,
            world_seed: 0,
            tick: 0,
        }
    }
}

/// Persistent per-voxel combustion progress and sub-quantum `CO2` emission accumulator.
#[derive(Debug, Default, Clone)]
pub struct BurningState {
    burned_mass_kg: FxHashMap<WorldPos, f64>,
    pending_co2_mol: FxHashMap<WorldPos, f64>,
}

impl BurningState {
    /// Creates an empty combustion progress tracker.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns cumulative oxidised fuel mass (kg) recorded for `pos`.
    #[must_use]
    pub fn burned_mass_kg(&self, pos: WorldPos) -> f64 {
        self.burned_mass_kg.get(&pos).copied().unwrap_or(0.0)
    }

    /// Returns pending sub-quantum `CO2` moles queued at `pos`.
    #[must_use]
    pub fn pending_co2_mol(&self, pos: WorldPos) -> f64 {
        self.pending_co2_mol.get(&pos).copied().unwrap_or(0.0)
    }

    /// Removes all tracked combustion entries belonging to an evicted chunk.
    pub fn evict_chunk(&mut self, coord: ChunkCoord) {
        self.burned_mass_kg
            .retain(|pos, _| pos.to_chunk_and_local().0 != coord);
        self.pending_co2_mol
            .retain(|pos, _| pos.to_chunk_and_local().0 != coord);
    }
}

/// Summary counters returned by [`step_burning`] and [`step_burning_with_state`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BurningStepStats {
    /// Number of burning fuel voxels that sustained combustion this tick.
    pub active_burning_voxels: usize,
    /// Number of neighbouring flammable voxels raised above their ignition point this tick.
    pub ignited_neighbors: usize,
    /// Number of fuel voxels fully oxidised and converted to `ash` this tick.
    pub consumed_voxels: usize,
    /// Number of hot fuel voxels extinguished due to zero/insufficient `O2` (vacuum or suffocation).
    pub extinguished_voxels: usize,
    /// Total `O2`-bearing gas `fluid_level` units consumed across active chunks.
    pub o2_levels_consumed: usize,
    /// Total `CO2` `fluid_level` units emitted across active chunks.
    pub co2_levels_emitted: usize,
}

/// Steps stoichiometric combustion with a transient [`BurningState`] and no wind.
pub fn step_burning(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: BurningStepConfig,
) -> BurningStepStats {
    let mut state = BurningState::new();
    step_burning_with_state(world, active, materials, &mut state, None, config)
}

/// Steps stoichiometric combustion using persistent [`BurningState`] and optional wind forcing.
pub fn step_burning_with_state(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
    state: &mut BurningState,
    wind: Option<&WeatherState>,
    config: BurningStepConfig,
) -> BurningStepStats {
    if active.is_empty() || config.dt_seconds <= 0.0 {
        return BurningStepStats::default();
    }

    let sorted_coords = sort_chunks_morton(active);
    let oxygen_id = materials.id_of("oxygen");
    let air_id = materials.id_of("air");
    let co2_id = materials.id_of("carbon_dioxide");
    let ash_id = materials.id_of("ash");

    // Stage A (parallel read-only scan): find all solid voxels at or above ignition temperature.
    let per_chunk: Vec<Vec<WorldPos>> = sorted_coords
        .par_iter()
        .map(|&coord| collect_ignited_fuel_positions(world, coord, materials))
        .collect();

    let mut fuel_positions: Vec<WorldPos> = per_chunk.into_iter().flatten().collect();
    fuel_positions.sort_unstable_by_key(|&pos| world_pos_morton_code(pos));

    let mut stats = BurningStepStats::default();

    // Stage B (sequential deterministic resolution in strict Morton order).
    for pos in fuel_positions {
        let mut burning = world.get_voxel(pos);
        if burning.material == 0 {
            state.burned_mass_kg.remove(&pos);
            state.pending_co2_mol.remove(&pos);
            continue;
        }
        let Some(fuel_def) = materials.get(burning.material) else {
            continue;
        };
        let Some(ignition_point) = fuel_def.ignition_point else {
            continue;
        };
        if ignition_point <= 0.0 || voxel_temperature_k(&burning) < ignition_point {
            continue;
        }

        let (coord, _) = pos.to_chunk_and_local();
        let mut rng = chunk_rng(
            config.world_seed,
            coord,
            config.tick,
            SimSalt::CombustionSpread,
        );

        // Locate adjacent open gas voxels carrying sufficient O2 partial pressure.
        let mut oxygen_candidates: Vec<(WorldPos, OxygenSupply)> = Vec::new();
        for dir in Direction::all() {
            let n_pos = step_dir(pos, dir);
            let n_voxel = world.get_voxel(n_pos);
            if let Some(supply) = inspect_oxygen_supply(
                &n_voxel,
                oxygen_id,
                air_id,
                materials,
                config.min_oxygen_partial_pressure_pa,
            ) {
                oxygen_candidates.push((n_pos, supply));
            }
        }

        if oxygen_candidates.is_empty() {
            // Vacuum or O2-starved environment: flame extinguishes cleanly without touching vacuum.
            stats.extinguished_voxels += 1;
            continue;
        }

        // Deterministically prefer highest P_O2 (tie-break by Morton code + seeded jitter).
        oxygen_candidates.sort_by(|(pos_a, sup_a), (pos_b, sup_b)| {
            sup_b
                .p_o2_pa
                .total_cmp(&sup_a.p_o2_pa)
                .then_with(|| world_pos_morton_code(*pos_a).cmp(&world_pos_morton_code(*pos_b)))
        });
        let best_p = oxygen_candidates[0].1.p_o2_pa;
        let tie_count = oxygen_candidates
            .iter()
            .take_while(|(_, s)| (best_p - s.p_o2_pa).abs() <= 1.0)
            .count();
        let chosen_idx = if tie_count > 1 {
            (rng.next_u64() as usize) % tie_count
        } else {
            0
        };
        let (ox_pos, supply) = oxygen_candidates[chosen_idx];

        let fuel_total_mass = f64::from(fuel_def.density).max(1e-6);
        let already_burned = state.burned_mass_kg(pos);
        let fuel_remaining = (fuel_total_mass - already_burned).max(0.0);
        if fuel_remaining <= 1e-9 {
            // Fuel already fully spent; replace with ash.
            convert_to_ash(world, pos, burning, ash_id, state);
            stats.consumed_voxels += 1;
            continue;
        }

        let stoich_ratio = config.stoich_o2_per_fuel_mass.max(1e-6);
        let desired_fuel = (fuel_total_mass
            * f64::from(config.burn_rate_fraction_per_s.max(0.0))
            * f64::from(config.dt_seconds))
        .min(fuel_remaining);
        let needed_o2_kg = desired_fuel * stoich_ratio;
        if needed_o2_kg <= 0.0 || supply.o2_mass_per_level_kg <= 0.0 {
            continue;
        }

        let mut ox_voxel = world.get_voxel(ox_pos);
        if ox_voxel.material != 0 || ox_voxel.fluid_level == 0 {
            continue;
        }
        let levels_desired = (needed_o2_kg / supply.o2_mass_per_level_kg)
            .ceil()
            .clamp(1.0, f64::from(ox_voxel.fluid_level)) as u8;
        let levels_consumed = levels_desired.min(ox_voxel.fluid_level);
        if levels_consumed == 0 {
            continue;
        }

        let m_o2_consumed = f64::from(levels_consumed) * supply.o2_mass_per_level_kg;
        let n_o2_consumed = m_o2_consumed / OXYGEN_MOLAR_MASS_KG_PER_MOL;
        let m_fuel_consumed = (m_o2_consumed / stoich_ratio).min(fuel_remaining);
        let q_reaction_j = m_fuel_consumed * config.combustion_enthalpy_j_per_kg.max(0.0);

        stats.active_burning_voxels += 1;
        stats.o2_levels_consumed += usize::from(levels_consumed);

        // Decrement oxygen carrier gas and refresh ideal-gas pressure.
        ox_voxel.fluid_level -= levels_consumed;
        if ox_voxel.fluid_level == 0 {
            ox_voxel.fluid_type = 0;
            ox_voxel.pressure = 0;
        } else {
            let _ = update_gas_pressure(&mut ox_voxel, materials);
        }
        let _ = world.set_voxel(ox_pos, ox_voxel);

        // Emit stoichiometric CO2 (1 mol O2 -> 1 mol CO2).
        let pending = state.pending_co2_mol.remove(&pos).unwrap_or(0.0);
        let total_co2_mol = pending + n_o2_consumed;
        let (emitted_levels, leftover_mol) = emit_co2(
            world,
            pos,
            ox_pos,
            co2_id,
            total_co2_mol,
            voxel_temperature_k(&burning),
            materials,
        );
        stats.co2_levels_emitted += emitted_levels;
        if leftover_mol > 1e-12 {
            state.pending_co2_mol.insert(pos, leftover_mol);
        }

        // Inject stoichiometric reaction enthalpy scaled by volumetric heat capacity (rho * c_p).
        let fuel_share = f64::from(config.fuel_heat_fraction.clamp(0.0, 1.0));
        let q_fuel = q_reaction_j * fuel_share;
        let q_env = q_reaction_j - q_fuel;

        let fuel_cap = fuel_total_mass * f64::from(fuel_def.specific_heat);
        if fuel_cap > 0.0 && q_fuel > 0.0 {
            let dt_fuel = q_fuel / fuel_cap;
            let next_t = voxel_temperature_k(&burning) + dt_fuel as f32;
            set_voxel_temperature_k(&mut burning, next_t);
        }

        // Heat adjacent non-vacuum cells with wind-biased convective weighting.
        if q_env > 0.0 {
            let wind_vec = wind.map_or(Vec3::ZERO, |w| w.wind_at(coord));
            stats.ignited_neighbors += distribute_combustion_heat_to_neighbors(
                world,
                pos,
                q_env,
                wind_vec,
                config.wind_bias_gain,
                materials,
            );
        }

        // Update cumulative fuel consumption; replace with granular ash when fully oxidised.
        let new_burned = already_burned + m_fuel_consumed;
        if new_burned + 1e-6 >= fuel_total_mass {
            convert_to_ash(world, pos, burning, ash_id, state);
            stats.consumed_voxels += 1;
        } else {
            state.burned_mass_kg.insert(pos, new_burned);
            let _ = world.set_voxel(pos, burning);
        }
    }

    stats
}

#[derive(Debug, Clone, Copy)]
struct OxygenSupply {
    p_o2_pa: f32,
    o2_mass_per_level_kg: f64,
}

fn collect_ignited_fuel_positions(
    world: &VoxelWorld,
    coord: ChunkCoord,
    materials: &MaterialRegistry,
) -> Vec<WorldPos> {
    let mut positions = Vec::new();
    let Some(chunk) = world.get_chunk(coord) else {
        return positions;
    };
    for index in 0..CHUNK_VOLUME {
        let local = LocalPos::from_index(index);
        let voxel = chunk.get(local);
        if voxel.material == 0 {
            continue;
        }
        let Some(def) = materials.get(voxel.material) else {
            continue;
        };
        if let Some(ignition_point) = def.ignition_point
            && ignition_point > 0.0
            && voxel_temperature_k(&voxel) >= ignition_point
        {
            positions.push(coord.to_world_pos(local));
        }
    }
    positions
}

fn inspect_oxygen_supply(
    voxel: &Voxel,
    oxygen_id: Option<MaterialId>,
    air_id: Option<MaterialId>,
    materials: &MaterialRegistry,
    min_p_o2_pa: f32,
) -> Option<OxygenSupply> {
    if voxel.material != 0 || voxel.fluid_level == 0 {
        return None;
    }
    let ft = voxel_fluid_type(voxel);
    let (mole_frac, mass_frac) = if Some(ft) == oxygen_id {
        (1.0, 1.0)
    } else if Some(ft) == air_id {
        (AIR_OXYGEN_MOLE_FRACTION, AIR_OXYGEN_MASS_FRACTION)
    } else {
        return None;
    };
    let gas_def = materials.get(ft)?;
    if gas_def.density <= 0.0 {
        return None;
    }

    let molar_mass = material_molar_mass(gas_def, ft, materials);
    let ideal_p = ideal_gas_pressure_pa(
        voxel.fluid_level,
        gas_def.density,
        molar_mass,
        voxel_temperature_k(voxel),
    );
    let stored_p = voxel_pressure_pa(voxel);
    let p_total = if stored_p > 0.0 { stored_p } else { ideal_p };
    let p_o2 = (f64::from(p_total) * mole_frac) as f32;
    if p_o2 < min_p_o2_pa {
        return None;
    }

    let o2_mass_per_level_kg = (f64::from(gas_def.density) / 128.0) * mass_frac;
    Some(OxygenSupply {
        p_o2_pa: p_o2,
        o2_mass_per_level_kg,
    })
}

fn emit_co2(
    world: &mut VoxelWorld,
    fuel_pos: WorldPos,
    ox_pos: WorldPos,
    co2_id: Option<MaterialId>,
    total_co2_mol: f64,
    flame_temp_k: f32,
    materials: &MaterialRegistry,
) -> (usize, f64) {
    let Some(co2_mat) = co2_id else {
        return (0, 0.0);
    };
    let Some(co2_def) = materials.get(co2_mat) else {
        return (0, 0.0);
    };
    let co2_molar_mass = f64::from(material_molar_mass(co2_def, co2_mat, materials)).max(1e-6);
    let mol_per_level = (f64::from(co2_def.density) / 128.0) / co2_molar_mass;
    if mol_per_level <= 0.0 {
        return (0, 0.0);
    }

    let desired_levels = (total_co2_mol / mol_per_level).floor() as usize;
    if desired_levels == 0 {
        return (0, total_co2_mol);
    }

    let mut remaining_levels = desired_levels;
    let mut emitted = 0usize;

    // Candidate targets in deterministic priority:
    // 1. Depleted oxygen cell (now empty),
    // 2. Adjacent existing CO2 cells with spare capacity,
    // 3. Adjacent empty vacuum cells.
    let mut targets: Vec<WorldPos> = Vec::with_capacity(7);
    let ox_cur = world.get_voxel(ox_pos);
    if ox_cur.material == 0 && ox_cur.fluid_level == 0 {
        targets.push(ox_pos);
    }
    for dir in Direction::all() {
        let n_pos = step_dir(fuel_pos, dir);
        if n_pos == ox_pos {
            continue;
        }
        let v = world.get_voxel(n_pos);
        if v.material == 0 && voxel_fluid_type(&v) == co2_mat && v.fluid_level < u8::MAX {
            targets.push(n_pos);
        }
    }
    for dir in Direction::all() {
        let n_pos = step_dir(fuel_pos, dir);
        if n_pos == ox_pos {
            continue;
        }
        let v = world.get_voxel(n_pos);
        if v.material == 0 && v.fluid_level == 0 {
            targets.push(n_pos);
        }
    }

    for target_pos in targets {
        if remaining_levels == 0 {
            break;
        }
        let mut cell = world.get_voxel(target_pos);
        if cell.material != 0 {
            continue;
        }
        let existing_co2 = if voxel_fluid_type(&cell) == co2_mat {
            cell.fluid_level
        } else if cell.fluid_level == 0 {
            0
        } else {
            continue;
        };
        let free_cap = usize::from(u8::MAX.saturating_sub(existing_co2));
        let add = remaining_levels.min(free_cap);
        if add == 0 {
            continue;
        }

        let prev_t = if existing_co2 > 0 {
            voxel_temperature_k(&cell)
        } else {
            flame_temp_k
        };
        let new_level = existing_co2 + (add as u8);
        let mixed_t =
            (f32::from(existing_co2) * prev_t + (add as f32) * flame_temp_k) / f32::from(new_level);

        cell.material = 0;
        set_voxel_fluid_type(&mut cell, co2_mat);
        cell.fluid_level = new_level;
        set_voxel_temperature_k(&mut cell, mixed_t);
        let _ = update_gas_pressure(&mut cell, materials);
        let _ = world.set_voxel(target_pos, cell);

        remaining_levels -= add;
        emitted += add;
    }

    let leftover_mol = (total_co2_mol - (emitted as f64) * mol_per_level).max(0.0);
    (emitted, leftover_mol)
}

fn distribute_combustion_heat_to_neighbors(
    world: &mut VoxelWorld,
    pos: WorldPos,
    q_env_j: f64,
    wind_vec: Vec3,
    wind_bias_gain: f32,
    materials: &MaterialRegistry,
) -> usize {
    let mut recipients: Vec<(WorldPos, f64, f64)> = Vec::with_capacity(6);
    let mut sum_weights = 0.0f64;

    for dir in Direction::all() {
        let n_pos = step_dir(pos, dir);
        let n_voxel = world.get_voxel(n_pos);
        let cap = voxel_heat_capacity_j_per_k(&n_voxel, materials);
        if cap <= 0.0 {
            continue;
        }
        let (dx, dy, dz) = dir.offset();
        let dir_vec = Vec3::new(dx as f32, dy as f32, dz as f32);
        let downwind = wind_vec.dot(dir_vec).max(0.0) * wind_bias_gain.max(0.0);
        let weight = 1.0 + f64::from(downwind);
        sum_weights += weight;
        recipients.push((n_pos, cap, weight));
    }

    if recipients.is_empty() || sum_weights <= 0.0 {
        return 0;
    }

    let mut newly_ignited = 0usize;
    for (n_pos, cap, weight) in recipients {
        let mut cell = world.get_voxel(n_pos);
        let prev_t = voxel_temperature_k(&cell);
        let q_share = q_env_j * (weight / sum_weights);
        let dt_k = q_share / cap;
        let next_t = prev_t + dt_k as f32;
        set_voxel_temperature_k(&mut cell, next_t);

        // If the heated cell is a gas, keep its ideal-gas pressure consistent with new T.
        if let Some(species) = voxel_fluid_species(&cell, materials)
            && is_gas_voxel(&cell, species, materials)
        {
            let _ = update_gas_pressure(&mut cell, materials);
        }

        if cell.material != 0
            && let Some(def) = materials.get(cell.material)
            && let Some(t_ig) = def.ignition_point
            && t_ig > 0.0
            && prev_t < t_ig
            && voxel_temperature_k(&cell) >= t_ig
        {
            newly_ignited += 1;
        }

        let _ = world.set_voxel(n_pos, cell);
    }

    newly_ignited
}

fn convert_to_ash(
    world: &mut VoxelWorld,
    pos: WorldPos,
    mut burning: Voxel,
    ash_id: Option<MaterialId>,
    state: &mut BurningState,
) {
    burning.material = ash_id.unwrap_or(0);
    burning.fluid_type = 0;
    burning.fluid_level = 0;
    burning.pressure = 0;
    let _ = world.set_voxel(pos, burning);
    state.burned_mass_kg.remove(&pos);
    state.pending_co2_mol.remove(&pos);
}

fn voxel_heat_capacity_j_per_k(voxel: &Voxel, materials: &MaterialRegistry) -> f64 {
    if voxel.material != 0 {
        let Some(def) = materials.get(voxel.material) else {
            return 0.0;
        };
        return f64::from(def.density) * f64::from(def.specific_heat);
    }
    let Some(species) = voxel_fluid_species(voxel, materials) else {
        return 0.0;
    };
    let Some(def) = materials.get(species) else {
        return 0.0;
    };
    let mass = if def.phase_at_293k == Phase::Gas {
        f64::from(def.density) * (f64::from(voxel.fluid_level) / 128.0)
    } else {
        f64::from(def.density) * (f64::from(voxel.fluid_level) / 255.0)
    };
    mass * f64::from(def.specific_heat)
}

fn step_dir(pos: WorldPos, dir: Direction) -> WorldPos {
    let (dx, dy, dz) = dir.offset();
    WorldPos {
        x: pos.x + i64::from(dx),
        y: pos.y + i64::from(dy),
        z: pos.z + i64::from(dz),
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::{BurningState, BurningStepConfig, step_burning_with_state};
    use crate::compat::{set_voxel_pressure_pa, set_voxel_temperature_k, voxel_fluid_type};

    fn combustion_materials() -> MaterialRegistry {
        const TOML: &str = r#"
[materials.oxygen]
id = 1
density = 1.331
phase_at_293k = "Gas"
melting_point = 54.0
boiling_point = 90.0
thermal_conductivity = 0.026
specific_heat = 918.0
latent_heat_fusion = 13800.0
latent_heat_vaporization = 213000.0
viscosity = 0.0000204
hardness = 0.0
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.0
sound_absorption = [0.01, 0.01, 0.01]
sound_speed = 326.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [1.0, 1.0, 1.0], roughness = 1.0, metallic = 0.0, emission = 0.0, ior = 1.0003, opacity = 0.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.carbon_dioxide]
id = 2
density = 1.836
phase_at_293k = "Gas"
melting_point = 194.7
boiling_point = 194.7
thermal_conductivity = 0.016
specific_heat = 844.0
latent_heat_fusion = 184000.0
latent_heat_vaporization = 571000.0
viscosity = 0.0000148
hardness = 0.0
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.0
sound_absorption = [0.02, 0.02, 0.03]
sound_speed = 267.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.9, 0.9, 0.9], roughness = 1.0, metallic = 0.0, emission = 0.0, ior = 1.0004, opacity = 0.0, absorption = [0.05, 0.05, 0.08], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.ash]
id = 3
density = 350.0
phase_at_293k = "Solid"
melting_point = 1500.0
boiling_point = 2800.0
thermal_conductivity = 0.1
specific_heat = 800.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
hardness = 0.1
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.55
sound_absorption = [0.4, 0.4, 0.4]
sound_speed = 600.0
granular = true
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.35, 0.35, 0.35], roughness = 0.95, metallic = 0.0, emission = 0.0, ior = 1.4, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.tinder]
id = 4
density = 0.8
phase_at_293k = "Solid"
melting_point = 873.0
boiling_point = 1200.0
ignition_point = 500.0
thermal_conductivity = 0.12
specific_heat = 1700.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
hardness = 0.2
tensile_strength = 1000000.0
compressive_strength = 1000000.0
slide_angle = 0.785
sound_absorption = [0.3, 0.3, 0.3]
sound_speed = 2000.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.45, 0.3, 0.15], roughness = 0.9, metallic = 0.0, emission = 0.0, ior = 1.4, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }
"#;
        MaterialRegistry::from_toml_str(TOML).expect("parse combustion materials")
    }

    #[test]
    fn flame_extinguishes_in_vacuum_without_mutating_vacuum() {
        let materials = combustion_materials();
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let pos = WorldPos { x: 4, y: 4, z: 4 };
        let mut fuel = Voxel {
            material: 4,
            ..Voxel::VACUUM
        };
        set_voxel_temperature_k(&mut fuel, 700.0);
        let _ = world.set_voxel(pos, fuel);

        let mut state = BurningState::new();
        let stats = step_burning_with_state(
            &mut world,
            &[coord],
            &materials,
            &mut state,
            None,
            BurningStepConfig::default(),
        );
        assert_eq!(stats.extinguished_voxels, 1);
        assert_eq!(stats.active_burning_voxels, 0);
        assert_eq!(stats.consumed_voxels, 0);
        assert_eq!(world.get_voxel(pos).material, 4);
        assert_eq!(
            world.get_voxel(WorldPos { x: 5, y: 4, z: 4 }),
            Voxel::VACUUM
        );
    }

    #[test]
    fn combustion_consumes_fuel_and_o2_to_emit_ash_and_co2() {
        let materials = combustion_materials();
        let oxygen = materials.id_of("oxygen").expect("oxygen");
        let co2 = materials.id_of("carbon_dioxide").expect("co2");
        let ash = materials.id_of("ash").expect("ash");
        let tinder = materials.id_of("tinder").expect("tinder");

        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let pos = WorldPos { x: 4, y: 4, z: 4 };
        let ox_pos = WorldPos { x: 5, y: 4, z: 4 };
        let mut fuel = Voxel {
            material: tinder,
            ..Voxel::VACUUM
        };
        set_voxel_temperature_k(&mut fuel, 700.0);
        let _ = world.set_voxel(pos, fuel);

        let mut ox = Voxel {
            material: 0,
            fluid_type: oxygen as u8,
            fluid_level: 128,
            ..Voxel::VACUUM
        };
        set_voxel_temperature_k(&mut ox, 293.0);
        set_voxel_pressure_pa(&mut ox, 101_325.0);
        let _ = world.set_voxel(ox_pos, ox);

        let mut state = BurningState::new();
        let config = BurningStepConfig {
            burn_rate_fraction_per_s: 20.0, // burn full 0.8 kg tinder in 1 tick
            ..BurningStepConfig::default()
        };
        let stats =
            step_burning_with_state(&mut world, &[coord], &materials, &mut state, None, config);
        assert_eq!(stats.consumed_voxels, 1);
        assert!(stats.o2_levels_consumed > 0);
        assert!(stats.co2_levels_emitted > 0);
        assert_eq!(world.get_voxel(pos).material, ash);

        // CO2 emitted into adjacent open space.
        let co2_present = [
            WorldPos { x: 5, y: 4, z: 4 },
            WorldPos { x: 3, y: 4, z: 4 },
            WorldPos { x: 4, y: 5, z: 4 },
            WorldPos { x: 4, y: 3, z: 4 },
            WorldPos { x: 4, y: 4, z: 5 },
            WorldPos { x: 4, y: 4, z: 3 },
        ]
        .into_iter()
        .any(|p| {
            let v = world.get_voxel(p);
            v.material == 0 && voxel_fluid_type(&v) == co2 && v.fluid_level > 0 && v.pressure > 0
        });
        assert!(
            co2_present,
            "expected CO2 emission with non-zero ideal-gas pressure"
        );
    }
}
