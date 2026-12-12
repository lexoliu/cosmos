//! Unified radial fluid and ideal-gas solver.
//!
//! Handles liquids and real gases across spherical planets, uniform gravity,
//! and deep-space microgravity using:
//! - radial hydrostatic potential `Φ(pos) = |pos - center| + (fluid_level / 255.0) * L`,
//! - dimensionless kinematic-viscosity transfer rate,
//! - unbiased multi-neighbour splitting across inward and same-shell neighbours,
//! - radial buoyancy density sorting between immiscible fluids,
//! - periodic equipotential BFS surface settling, and
//! - ideal-gas pressure `P = n * R * T / V` with pressure-gradient gas transport.

use std::collections::VecDeque;

use rayon::prelude::*;
use rustc_hash::FxHashSet;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_voxel::VoxelWorld;

use crate::active::sort_chunks_morton;
use crate::compat::{
    MAX_ENCODABLE_PRESSURE_PA, STANDARD_PRESSURE_PA, SimSalt, chunk_rng, material_molar_mass,
    set_voxel_fluid_type, set_voxel_pressure_pa, set_voxel_temperature_k, voxel_fluid_type,
    voxel_pressure_pa, voxel_temperature_k, world_pos_morton_code,
};
use crate::phase::MOLAR_GAS_CONSTANT;
use crate::thermal::{GRAVITATIONAL_CONSTANT, GravityField, MICROGRAVITY_THRESHOLD_M_S2};

/// Dimensionless flow scaling constant `C_flow` from spec 04.
pub const FLUID_FLOW_COEFF: f64 = 0.5;

/// Reference kinematic viscosity `ν_ref` (m²/s) from spec 04.
pub const FLUID_KINEMATIC_VISCOSITY_REF_M2_S: f64 = 1.0e-4;

/// Voxel edge length `L` in metres (1 voxel = 1 m exactly).
const VOXEL_LENGTH_M: f64 = 1.0;

/// Half-width (m) defining the same spherical radial shell band (`||r_n - r|| <= 0.5 m`).
pub const RADIAL_SHELL_HALF_WIDTH_M: f64 = 0.5;

/// Safety cap on cells visited in a single equipotential BFS flood-fill.
const MAX_EQUIPOTENTIAL_CELLS: usize = 4096;

/// Configuration for a single unified fluid/gas simulation tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluidStepConfig {
    /// Tick duration in seconds (default `0.05` s = 20 Hz).
    pub dt_seconds: f32,
    /// Equipotential surface flood-fill cadence in ticks (default `4`).
    pub equalize_every_n_ticks: u32,
    /// Gravitational field governing radial hydrostatic potential and buoyancy sorting.
    pub gravity: GravityField,
    /// World seed for deterministic fractional-viscosity cadence and tie-breaking.
    pub world_seed: u64,
}

impl Default for FluidStepConfig {
    fn default() -> Self {
        Self {
            dt_seconds: 0.05,
            equalize_every_n_ticks: 4,
            gravity: GravityField::default(),
            world_seed: 0,
        }
    }
}

/// Summary counters returned by [`step_fluid`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FluidStepStats {
    /// Number of radial inward liquid transfers applied.
    pub downward_moves: usize,
    /// Number of same-shell lateral liquid transfers applied.
    pub lateral_equalizations: usize,
    /// Number of connected equipotential liquid components settled.
    pub pressure_equalizations: usize,
    /// Number of radial buoyancy density swaps between immiscible fluids.
    pub density_swaps: usize,
    /// Number of pressure-gradient gas transfers applied.
    pub gas_transfers: usize,
    /// Number of gas/vacuum voxels whose `Voxel::pressure` was updated via the ideal-gas law.
    pub gas_pressure_updates: usize,
}

/// Computes the dimensionless kinematic-viscosity transfer rate from spec 04:
///
/// ```text
/// ν_kinematic   = viscosity / density
/// transfer_rate = clamp(C_flow * sqrt(max(g_local, 0.1) * L) * dt / (1.0 + ν_kinematic / ν_ref), 0.0, 1.0)
/// ```
///
/// Safe when `viscosity == 0.0` or `density == 0.0` (never divides by zero).
#[must_use]
pub fn fluid_transfer_rate(
    viscosity_pa_s: f32,
    density_kg_m3: f32,
    g_local_m_s2: f32,
    dt_seconds: f32,
) -> f32 {
    if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
        return 0.0;
    }
    let nu_kinematic = if density_kg_m3 > 0.0 && density_kg_m3.is_finite() {
        f64::from(viscosity_pa_s.max(0.0)) / f64::from(density_kg_m3)
    } else {
        0.0
    };
    let g_eff = f64::from(g_local_m_s2.max(0.1));
    let rate = FLUID_FLOW_COEFF * (g_eff * VOXEL_LENGTH_M).sqrt() * f64::from(dt_seconds)
        / (1.0 + nu_kinematic / FLUID_KINEMATIC_VISCOSITY_REF_M2_S);
    rate.clamp(0.0, 1.0) as f32
}

/// Computes the radial altitude (m) of `pos` under `gravity`.
///
/// - Under [`GravityField::Planetary`]: Euclidean distance `|pos - center|` in metres.
/// - Under [`GravityField::Uniform`]: projection along `-down` in metres.
/// - Under [`GravityField::Microgravity`]: `0.0`.
#[must_use]
pub fn radial_altitude_m(pos: WorldPos, gravity: GravityField) -> f64 {
    match gravity {
        GravityField::Microgravity => 0.0,
        GravityField::Uniform { down, .. } => {
            let (dx, dy, dz) = down.offset();
            -((i64::from(dx) * pos.x + i64::from(dy) * pos.y + i64::from(dz) * pos.z) as f64)
        }
        GravityField::Planetary { center, .. } => {
            let dx = (pos.x - center.x) as f64;
            let dy = (pos.y - center.y) as f64;
            let dz = (pos.z - center.z) as f64;
            (dx * dx + dy * dy + dz * dz).sqrt()
        }
    }
}

/// Computes local gravitational acceleration `g_local` (m/s²) at `pos`.
#[must_use]
pub fn local_gravity_m_s2(pos: WorldPos, gravity: GravityField) -> f32 {
    match gravity {
        GravityField::Microgravity => 0.0,
        GravityField::Uniform { accel_m_s2, .. } => accel_m_s2.max(0.0),
        GravityField::Planetary { center, mass_kg } => {
            if mass_kg <= 0.0 {
                return 0.0;
            }
            let dx = (pos.x - center.x) as f64;
            let dy = (pos.y - center.y) as f64;
            let dz = (pos.z - center.z) as f64;
            let r_sq = dx * dx + dy * dy + dz * dz;
            if r_sq < 1.0 {
                0.0
            } else {
                (GRAVITATIONAL_CONSTANT * mass_kg / r_sq) as f32
            }
        }
    }
}

/// Computes radial hydrostatic potential `Φ(pos) = radial_altitude(pos) + (fluid_level / 255.0) * L`.
#[must_use]
pub fn hydrostatic_potential_m(pos: WorldPos, fluid_level: u8, gravity: GravityField) -> f64 {
    radial_altitude_m(pos, gravity) + (f64::from(fluid_level) / 255.0) * VOXEL_LENGTH_M
}

/// Evaluates ideal-gas pressure `P = n * R * T / V` (Pa) for a 1 m³ voxel.
///
/// Gas mass is encoded as `m_gas = (fluid_level / 128.0) * ρ_ref * 1 m³`, yielding
/// molar count `n = m_gas / molar_mass` and pressure clamped to the encodable ceiling.
#[must_use]
pub fn ideal_gas_pressure_pa(
    fluid_level: u8,
    density_ref_kg_m3: f32,
    molar_mass_kg_per_mol: f32,
    temperature_k: f32,
) -> f32 {
    if fluid_level == 0
        || density_ref_kg_m3 <= 0.0
        || molar_mass_kg_per_mol <= 0.0
        || temperature_k <= 0.0
    {
        return 0.0;
    }
    let m_gas = (f64::from(fluid_level) / 128.0) * f64::from(density_ref_kg_m3) * VOXEL_LENGTH_M;
    let n_mol = m_gas / f64::from(molar_mass_kg_per_mol);
    let p_pa = n_mol * MOLAR_GAS_CONSTANT * f64::from(temperature_k) / VOXEL_LENGTH_M;
    p_pa.clamp(0.0, f64::from(MAX_ENCODABLE_PRESSURE_PA)) as f32
}

/// Updates `voxel.pressure` in place using the ideal-gas law when `voxel` holds a gas
/// (or zeroes `pressure` when `voxel` is vacuum). Returns `true` if `voxel.pressure` changed.
pub fn update_gas_pressure(voxel: &mut Voxel, materials: &MaterialRegistry) -> bool {
    let old = voxel.pressure;
    if voxel.material == 0 && voxel.fluid_level == 0 {
        voxel.pressure = 0;
        return voxel.pressure != old;
    }
    let Some(species) = voxel_fluid_species(voxel, materials) else {
        return false;
    };
    if !is_gas_voxel(voxel, species, materials) {
        return false;
    }
    let def = &materials[species];
    let molar_mass = material_molar_mass(def, species, materials);
    let p_pa = ideal_gas_pressure_pa(
        voxel.fluid_level,
        def.density,
        molar_mass,
        voxel_temperature_k(voxel),
    );
    set_voxel_pressure_pa(voxel, p_pa);
    voxel.pressure != old
}

/// Advances the unified radial fluid and ideal-gas solver by one tick.
pub fn step_fluid(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: FluidStepConfig,
    tick: u64,
) -> FluidStepStats {
    let sorted_coords = sort_chunks_morton(active);
    if sorted_coords.is_empty() {
        return FluidStepStats::default();
    }

    // 1. Radial inward liquid flow.
    let inward_transfers =
        collect_inward_liquid_moves(world, &sorted_coords, materials, config, tick);
    let downward_moves = apply_liquid_transfers(world, &inward_transfers, materials);

    // 2. Same-shell lateral liquid equalisation (unbiased multi-neighbour splitting).
    let lateral_transfers =
        collect_lateral_liquid_equalizations(world, &sorted_coords, materials, config, tick);
    let lateral_equalizations = apply_liquid_transfers(world, &lateral_transfers, materials);

    // 3. Radial buoyancy density sorting between immiscible fluids.
    let density_proposals = collect_density_swaps(world, &sorted_coords, materials, config);
    let density_swaps = apply_density_swaps(world, &density_proposals, materials);

    // 4. Periodic radial equipotential surface BFS sub-step.
    let pressure_equalizations =
        if tick.is_multiple_of(u64::from(config.equalize_every_n_ticks.max(1))) {
            let level_sets =
                collect_equipotential_sets(world, &sorted_coords, materials, config.gravity);
            let count = level_sets.len();
            apply_level_sets(world, &level_sets);
            count
        } else {
            0
        };

    // 5. Ideal-gas pressure update (`P = n * R * T / V`) and pressure-gradient gas flow.
    let mut gas_pressure_updates = refresh_all_gas_pressures(world, &sorted_coords, materials);
    let gas_proposals = collect_gas_pressure_moves(world, &sorted_coords, materials, config, tick);
    let (gas_transfers, post_gas_updates) = apply_gas_transfers(world, &gas_proposals, materials);
    gas_pressure_updates += post_gas_updates;

    FluidStepStats {
        downward_moves,
        lateral_equalizations,
        pressure_equalizations,
        density_swaps,
        gas_transfers,
        gas_pressure_updates,
    }
}

#[derive(Debug, Clone, Copy)]
struct FluidTransfer {
    from: WorldPos,
    to: WorldPos,
    species: MaterialId,
    amount: u8,
}

#[derive(Debug, Clone, Copy)]
struct DensitySwap {
    from: WorldPos,
    to: WorldPos,
    from_species: MaterialId,
    to_species: MaterialId,
    altitude_band: i64,
}

#[derive(Debug, Clone)]
struct FluidLevelSet {
    species: MaterialId,
    cells: Vec<(WorldPos, u8)>,
}

/// Returns the mobile fluid/gas species occupying `voxel`, or `None` for vacuum or structural solids.
///
/// Recognises canonical spec 03 encoding (`material == 0, fluid_type != 0, fluid_level > 0`) as
/// well as pre-#15 legacy encoding where `material` itself holds a liquid/gas ID.
pub(crate) fn voxel_fluid_species(
    voxel: &Voxel,
    materials: &MaterialRegistry,
) -> Option<MaterialId> {
    if voxel.fluid_level == 0 {
        return None;
    }
    if voxel.material == 0 {
        let ft = voxel_fluid_type(voxel);
        return (ft != 0 && materials.get(ft).is_some()).then_some(ft);
    }
    if let Some(def) = materials.get(voxel.material)
        && matches!(def.phase_at_293k, Phase::Liquid | Phase::Gas)
    {
        let ft = voxel_fluid_type(voxel);
        return Some(if ft != 0 && materials.get(ft).is_some() {
            ft
        } else {
            voxel.material
        });
    }
    None
}

/// Returns `true` if `voxel` is an impermeable structural solid blocking fluid flow.
pub(crate) fn is_solid_blocker(voxel: &Voxel, materials: &MaterialRegistry) -> bool {
    voxel.material != 0 && voxel_fluid_species(voxel, materials).is_none()
}

/// Returns `true` if a fluid voxel of `species` behaves as a gas at its current `(T, P)`.
pub(crate) fn is_gas_voxel(
    voxel: &Voxel,
    species: MaterialId,
    materials: &MaterialRegistry,
) -> bool {
    let Some(def) = materials.get(species) else {
        return false;
    };
    if def.phase_at_293k == Phase::Gas {
        return true;
    }
    if def.boiling_point > 0.0 {
        let t_k = voxel_temperature_k(voxel);
        let p_pa = voxel_pressure_pa(voxel);
        // At pressures above 1 atm, boiling point rises; at 0 Pa (unpressurised test liquids),
        // compare against 1 atm boiling point so room-temperature test liquids stay liquid.
        let effective_boil = if p_pa > STANDARD_PRESSURE_PA {
            let molar_mass = material_molar_mass(def, species, materials);
            let dh = f64::from(def.latent_heat_vaporization.max(0.0)) * f64::from(molar_mass);
            crate::phase::exact_clausius_clapeyron_k(
                f64::from(def.boiling_point),
                f64::from(def.melting_point.max(1.0)),
                dh,
                f64::from(p_pa),
            ) as f32
        } else {
            def.boiling_point
        };
        return t_k >= effective_boil;
    }
    false
}

fn neighbor_pos(pos: WorldPos, dir: Direction) -> WorldPos {
    let (dx, dy, dz) = dir.offset();
    WorldPos {
        x: pos.x + i64::from(dx),
        y: pos.y + i64::from(dy),
        z: pos.z + i64::from(dz),
    }
}

fn unbiased_start_index(pos: WorldPos, tick: u64, count: usize) -> usize {
    if count <= 1 {
        return 0;
    }
    let mut h = (pos.x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (pos.y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (pos.z as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ tick.wrapping_mul(0xD1B5_4A32_D192_ED03);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    (h as usize) % count
}

/// Splits `total_out` across `targets` proportionally to `weights`, respecting per-target
/// `free_cap`, without biasing any Cartesian axis.
///
/// When `allow_symmetric_remainder_hold` is true and every target already receives `>= 1` unit
/// while all weights are equal, any small remainder stays in the source cell to preserve exact
/// per-tick symmetry across equal neighbours.
fn split_outflow_unbiased(
    total_out: usize,
    targets: &[(WorldPos, f64, usize)], // (pos, weight, free_capacity)
    pos: WorldPos,
    tick: u64,
    allow_symmetric_remainder_hold: bool,
) -> Vec<(WorldPos, u8)> {
    let k = targets.len();
    if k == 0 || total_out == 0 {
        return Vec::new();
    }
    let sum_w: f64 = targets.iter().map(|(_, w, _)| *w).sum();
    if sum_w <= 0.0 {
        return Vec::new();
    }

    let mut alloc = vec![0usize; k];
    let mut fracs = vec![0.0f64; k];
    let mut assigned = 0usize;

    for i in 0..k {
        let exact = (total_out as f64) * (targets[i].1 / sum_w);
        let base = (exact.floor() as usize).min(targets[i].2);
        alloc[i] = base;
        fracs[i] = exact - (base as f64);
        assigned += base;
    }

    let mut remaining = total_out.saturating_sub(assigned);
    if remaining > 0 {
        let all_equal_weights = targets
            .first()
            .is_some_and(|first| targets.iter().all(|t| (t.1 - first.1).abs() <= 1e-9));
        let all_received_some = alloc.iter().all(|&a| a >= 1);

        if !(allow_symmetric_remainder_hold && all_equal_weights && all_received_some) {
            let rot = unbiased_start_index(pos, tick, k);
            let mut order: Vec<usize> = (0..k).map(|offset| (rot + offset) % k).collect();
            order.sort_by(|&a, &b| {
                fracs[b].total_cmp(&fracs[a]).then_with(|| {
                    let ra = (a + k - rot) % k;
                    let rb = (b + k - rot) % k;
                    ra.cmp(&rb)
                })
            });

            while remaining > 0 {
                let mut placed = false;
                for &idx in &order {
                    if alloc[idx] < targets[idx].2 {
                        alloc[idx] += 1;
                        remaining -= 1;
                        placed = true;
                        if remaining == 0 {
                            break;
                        }
                    }
                }
                if !placed {
                    break;
                }
            }
        }
    }

    targets
        .iter()
        .enumerate()
        .filter_map(|(i, &(to, _, _))| {
            let amt = alloc[i].min(usize::from(u8::MAX)) as u8;
            (amt > 0).then_some((to, amt))
        })
        .collect()
}

fn collect_inward_liquid_moves(
    world: &VoxelWorld,
    sorted_coords: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: FluidStepConfig,
    tick: u64,
) -> Vec<FluidTransfer> {
    if matches!(config.gravity, GravityField::Microgravity) {
        return Vec::new();
    }

    let per_chunk: Vec<Vec<FluidTransfer>> = sorted_coords
        .par_iter()
        .map(|&coord| {
            let mut local_moves = Vec::new();
            let Some(chunk) = world.get_chunk(coord) else {
                return local_moves;
            };
            let mut rng = chunk_rng(config.world_seed, coord, tick, SimSalt::FluidFlow);

            for index in 0..CHUNK_VOLUME {
                let local = LocalPos::from_index(index);
                let voxel = chunk.get(local);
                let Some(species) = voxel_fluid_species(&voxel, materials) else {
                    continue;
                };
                if is_gas_voxel(&voxel, species, materials) {
                    continue;
                }
                let pos = coord.to_world_pos(local);
                let g_local = local_gravity_m_s2(pos, config.gravity);
                if g_local < MICROGRAVITY_THRESHOLD_M_S2 {
                    continue;
                }

                let r_self = radial_altitude_m(pos, config.gravity);
                let mut inward_targets: Vec<(WorldPos, f64, usize)> = Vec::new();
                let mut total_free_cap = 0usize;

                for dir in Direction::all() {
                    let n_pos = neighbor_pos(pos, dir);
                    let r_n = radial_altitude_m(n_pos, config.gravity);
                    let drop = r_self - r_n;
                    if drop <= RADIAL_SHELL_HALF_WIDTH_M {
                        continue;
                    }
                    let n_voxel = world.get_voxel(n_pos);
                    if is_solid_blocker(&n_voxel, materials) {
                        continue;
                    }
                    let n_species = voxel_fluid_species(&n_voxel, materials);
                    if n_species.is_some() && n_species != Some(species) {
                        continue;
                    }
                    let free_cap = usize::from(u8::MAX.saturating_sub(n_voxel.fluid_level));
                    if free_cap == 0 {
                        continue;
                    }
                    total_free_cap += free_cap;
                    inward_targets.push((n_pos, drop, free_cap));
                }

                if inward_targets.is_empty() {
                    continue;
                }

                let def = &materials[species];
                let rate =
                    fluid_transfer_rate(def.viscosity, def.density, g_local, config.dt_seconds);
                let desired_f =
                    (f64::from(voxel.fluid_level) * f64::from(rate)).min(total_free_cap as f64);
                let mut total_out = desired_f.floor() as usize;
                let frac = desired_f - (total_out as f64);
                if frac > 0.0 && f64::from(rng.next_f32()) < frac {
                    total_out = (total_out + 1)
                        .min(usize::from(voxel.fluid_level))
                        .min(total_free_cap);
                }
                if total_out == 0 {
                    continue;
                }

                for (to, amount) in
                    split_outflow_unbiased(total_out, &inward_targets, pos, tick, false)
                {
                    local_moves.push(FluidTransfer {
                        from: pos,
                        to,
                        species,
                        amount,
                    });
                }
            }
            local_moves
        })
        .collect();

    per_chunk.into_iter().flatten().collect()
}

fn collect_lateral_liquid_equalizations(
    world: &VoxelWorld,
    sorted_coords: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: FluidStepConfig,
    tick: u64,
) -> Vec<FluidTransfer> {
    if matches!(config.gravity, GravityField::Microgravity) {
        return Vec::new();
    }

    let per_chunk: Vec<Vec<FluidTransfer>> = sorted_coords
        .par_iter()
        .map(|&coord| {
            let mut local_moves = Vec::new();
            let Some(chunk) = world.get_chunk(coord) else {
                return local_moves;
            };
            let mut rng = chunk_rng(
                config.world_seed ^ 0xA5A5_5A5A_1234_5678,
                coord,
                tick,
                SimSalt::FluidFlow,
            );

            for index in 0..CHUNK_VOLUME {
                let local = LocalPos::from_index(index);
                let voxel = chunk.get(local);
                let Some(species) = voxel_fluid_species(&voxel, materials) else {
                    continue;
                };
                if is_gas_voxel(&voxel, species, materials) {
                    continue;
                }

                let pos = coord.to_world_pos(local);
                let g_local = local_gravity_m_s2(pos, config.gravity);
                if g_local < MICROGRAVITY_THRESHOLD_M_S2 {
                    continue;
                }

                let r_self = radial_altitude_m(pos, config.gravity);
                let phi_self = hydrostatic_potential_m(pos, voxel.fluid_level, config.gravity);
                let mut targets: Vec<(WorldPos, f64, usize)> = Vec::new();
                let mut sum_phi_neighbors = 0.0f64;
                let mut total_free_cap = 0usize;

                for dir in Direction::all() {
                    let n_pos = neighbor_pos(pos, dir);
                    let r_n = radial_altitude_m(n_pos, config.gravity);
                    if (r_n - r_self).abs() > RADIAL_SHELL_HALF_WIDTH_M {
                        continue;
                    }
                    let n_voxel = world.get_voxel(n_pos);
                    if is_solid_blocker(&n_voxel, materials) {
                        continue;
                    }
                    let n_species = voxel_fluid_species(&n_voxel, materials);
                    if n_species.is_some() && n_species != Some(species) {
                        continue;
                    }
                    let n_level = if n_species == Some(species) {
                        n_voxel.fluid_level
                    } else {
                        0
                    };
                    let phi_n = hydrostatic_potential_m(n_pos, n_level, config.gravity);
                    let delta_phi = phi_self - phi_n;
                    if delta_phi <= 1e-6 {
                        continue;
                    }
                    let free_cap = usize::from(u8::MAX.saturating_sub(n_level));
                    if free_cap == 0 {
                        continue;
                    }
                    sum_phi_neighbors += phi_n;
                    total_free_cap += free_cap;
                    targets.push((n_pos, delta_phi, free_cap));
                }

                if targets.is_empty() {
                    continue;
                }

                let k = targets.len() as f64;
                let mean_phi = (phi_self + sum_phi_neighbors) / (k + 1.0);
                let eq_out_levels = ((phi_self - mean_phi) * 255.0).max(0.0);

                let def = &materials[species];
                let rate =
                    fluid_transfer_rate(def.viscosity, def.density, g_local, config.dt_seconds);
                let desired_f = (eq_out_levels * f64::from(rate))
                    .min(f64::from(voxel.fluid_level))
                    .min(total_free_cap as f64);

                let mut total_out = desired_f.floor() as usize;
                let frac = desired_f - (total_out as f64);
                if frac > 0.0 && f64::from(rng.next_f32()) < frac {
                    total_out = (total_out + 1)
                        .min(usize::from(voxel.fluid_level))
                        .min(total_free_cap);
                }
                if total_out == 0 {
                    continue;
                }

                for (to, amount) in split_outflow_unbiased(total_out, &targets, pos, tick, true) {
                    local_moves.push(FluidTransfer {
                        from: pos,
                        to,
                        species,
                        amount,
                    });
                }
            }
            local_moves
        })
        .collect();

    per_chunk.into_iter().flatten().collect()
}

fn collect_density_swaps(
    world: &VoxelWorld,
    sorted_coords: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: FluidStepConfig,
) -> Vec<DensitySwap> {
    if matches!(config.gravity, GravityField::Microgravity) {
        return Vec::new();
    }

    let per_chunk: Vec<Vec<DensitySwap>> = sorted_coords
        .par_iter()
        .map(|&coord| {
            let mut local_swaps = Vec::new();
            let Some(chunk) = world.get_chunk(coord) else {
                return local_swaps;
            };
            for index in 0..CHUNK_VOLUME {
                let local = LocalPos::from_index(index);
                let voxel = chunk.get(local);
                let Some(species) = voxel_fluid_species(&voxel, materials) else {
                    continue;
                };
                if is_gas_voxel(&voxel, species, materials) {
                    continue;
                }
                let pos = coord.to_world_pos(local);
                let g_local = local_gravity_m_s2(pos, config.gravity);
                if g_local < MICROGRAVITY_THRESHOLD_M_S2 {
                    continue;
                }
                let r_self = radial_altitude_m(pos, config.gravity);
                let density_self = materials[species].density;

                let mut best: Option<(WorldPos, MaterialId, f64)> = None;
                for dir in Direction::all() {
                    let n_pos = neighbor_pos(pos, dir);
                    let r_n = radial_altitude_m(n_pos, config.gravity);
                    let drop = r_self - r_n;
                    if drop <= RADIAL_SHELL_HALF_WIDTH_M {
                        continue;
                    }
                    let n_voxel = world.get_voxel(n_pos);
                    // Only swap with another mobile fluid/gas, never with a structural solid.
                    let Some(n_species) = voxel_fluid_species(&n_voxel, materials) else {
                        continue;
                    };
                    if n_species == species {
                        continue;
                    }
                    let density_n = materials[n_species].density;
                    if density_self <= density_n {
                        continue;
                    }
                    let replace = match best {
                        None => true,
                        Some((best_pos, _, best_drop)) => {
                            drop > best_drop + 1e-9
                                || ((drop - best_drop).abs() <= 1e-9
                                    && world_pos_morton_code(n_pos)
                                        < world_pos_morton_code(best_pos))
                        }
                    };
                    if replace {
                        best = Some((n_pos, n_species, drop));
                    }
                }

                if let Some((to, to_species, _)) = best {
                    local_swaps.push(DensitySwap {
                        from: pos,
                        to,
                        from_species: species,
                        to_species,
                        altitude_band: r_self.floor() as i64,
                    });
                }
            }
            local_swaps
        })
        .collect();

    let mut swaps: Vec<DensitySwap> = per_chunk.into_iter().flatten().collect();
    swaps.sort_unstable_by_key(|s| {
        (
            s.altitude_band,
            world_pos_morton_code(s.from),
            world_pos_morton_code(s.to),
        )
    });
    swaps
}

fn apply_density_swaps(
    world: &mut VoxelWorld,
    swaps: &[DensitySwap],
    materials: &MaterialRegistry,
) -> usize {
    let mut claimed: FxHashSet<WorldPos> = FxHashSet::default();
    let mut applied = 0usize;

    for swap in swaps {
        if claimed.contains(&swap.from) || claimed.contains(&swap.to) {
            continue;
        }
        let mut from = world.get_voxel(swap.from);
        let mut to = world.get_voxel(swap.to);
        if voxel_fluid_species(&from, materials) != Some(swap.from_species)
            || voxel_fluid_species(&to, materials) != Some(swap.to_species)
        {
            continue;
        }
        // Normalize both swapped fluid cells to canonical spec 03 representation.
        from.material = 0;
        set_voxel_fluid_type(&mut from, swap.from_species);
        to.material = 0;
        set_voxel_fluid_type(&mut to, swap.to_species);

        let _ = world.set_voxel(swap.from, to);
        let _ = world.set_voxel(swap.to, from);
        claimed.insert(swap.from);
        claimed.insert(swap.to);
        applied += 1;
    }

    applied
}

fn collect_equipotential_sets(
    world: &VoxelWorld,
    sorted_coords: &[ChunkCoord],
    materials: &MaterialRegistry,
    gravity: GravityField,
) -> Vec<FluidLevelSet> {
    if matches!(gravity, GravityField::Microgravity) {
        return Vec::new();
    }

    let mut visited = FxHashSet::default();
    let mut sets = Vec::new();

    for &coord in sorted_coords {
        let Some(chunk) = world.get_chunk(coord) else {
            continue;
        };
        for index in 0..CHUNK_VOLUME {
            let local = LocalPos::from_index(index);
            let start = coord.to_world_pos(local);
            if visited.contains(&start) {
                continue;
            }
            let start_voxel = chunk.get(local);
            let Some(species) = voxel_fluid_species(&start_voxel, materials) else {
                continue;
            };
            if is_gas_voxel(&start_voxel, species, materials) {
                continue;
            }

            let r_start = radial_altitude_m(start, gravity);
            let mut queue = VecDeque::new();
            queue.push_back(start);
            visited.insert(start);
            let mut component: Vec<(WorldPos, f64, u8)> = Vec::new();

            while let Some(pos) = queue.pop_front() {
                let voxel = world.get_voxel(pos);
                if voxel_fluid_species(&voxel, materials) != Some(species) {
                    continue;
                }
                let r_pos = radial_altitude_m(pos, gravity);
                component.push((pos, r_pos, voxel.fluid_level));
                if component.len() >= MAX_EQUIPOTENTIAL_CELLS {
                    break;
                }
                for dir in Direction::all() {
                    let n_pos = neighbor_pos(pos, dir);
                    if visited.contains(&n_pos) {
                        continue;
                    }
                    let r_n = radial_altitude_m(n_pos, gravity);
                    if (r_n - r_start).abs() > RADIAL_SHELL_HALF_WIDTH_M {
                        continue;
                    }
                    let next = world.get_voxel(n_pos);
                    if voxel_fluid_species(&next, materials) == Some(species)
                        && !is_gas_voxel(&next, species, materials)
                    {
                        visited.insert(n_pos);
                        queue.push_back(n_pos);
                    }
                }
            }

            if component.len() <= 1 {
                continue;
            }

            // Sort component deterministically by Morton code.
            component.sort_unstable_by_key(|(p, _, _)| world_pos_morton_code(*p));

            let n = component.len();
            let total_levels: usize = component.iter().map(|(_, _, lvl)| usize::from(*lvl)).sum();
            let phi_avg: f64 = component
                .iter()
                .map(|(_, r, lvl)| *r + (f64::from(*lvl) / 255.0) * VOXEL_LENGTH_M)
                .sum::<f64>()
                / (n as f64);

            let mut ideals = Vec::with_capacity(n);
            let mut assigned = Vec::with_capacity(n);
            let mut sum_assigned = 0usize;

            for &(_, r, _) in &component {
                let ideal = ((phi_avg - r) * 255.0).clamp(0.0, 255.0);
                let base = ideal.floor() as u8;
                ideals.push(ideal);
                assigned.push(base);
                sum_assigned += usize::from(base);
            }

            // Conserve exact integer total_levels while honouring radial equipotential.
            if sum_assigned < total_levels {
                let mut rem = total_levels - sum_assigned;
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| {
                    let fa = ideals[a] - f64::from(assigned[a]);
                    let fb = ideals[b] - f64::from(assigned[b]);
                    fb.total_cmp(&fa).then_with(|| a.cmp(&b))
                });
                while rem > 0 {
                    let mut progressed = false;
                    for &idx in &order {
                        if assigned[idx] < u8::MAX {
                            assigned[idx] += 1;
                            rem -= 1;
                            progressed = true;
                            if rem == 0 {
                                break;
                            }
                        }
                    }
                    if !progressed {
                        break;
                    }
                }
            } else if sum_assigned > total_levels {
                let mut excess = sum_assigned - total_levels;
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| {
                    let fa = ideals[a] - f64::from(assigned[a]);
                    let fb = ideals[b] - f64::from(assigned[b]);
                    fa.total_cmp(&fb).then_with(|| a.cmp(&b))
                });
                while excess > 0 {
                    let mut progressed = false;
                    for &idx in &order {
                        if assigned[idx] > 0 {
                            assigned[idx] -= 1;
                            excess -= 1;
                            progressed = true;
                            if excess == 0 {
                                break;
                            }
                        }
                    }
                    if !progressed {
                        break;
                    }
                }
            }

            let cells: Vec<(WorldPos, u8)> = component
                .into_iter()
                .zip(assigned)
                .map(|((pos, _, _), lvl)| (pos, lvl))
                .collect();
            sets.push(FluidLevelSet { species, cells });
        }
    }

    sets
}

fn apply_liquid_transfers(
    world: &mut VoxelWorld,
    transfers: &[FluidTransfer],
    materials: &MaterialRegistry,
) -> usize {
    let mut applied = 0usize;

    for transfer in transfers {
        if transfer.amount == 0 {
            continue;
        }
        let mut from = world.get_voxel(transfer.from);
        let mut to = world.get_voxel(transfer.to);

        if voxel_fluid_species(&from, materials) != Some(transfer.species) {
            continue;
        }
        if is_solid_blocker(&to, materials) {
            continue;
        }
        let to_species = voxel_fluid_species(&to, materials);
        if to_species.is_some() && to_species != Some(transfer.species) {
            continue;
        }

        let free_cap = u8::MAX.saturating_sub(if to_species.is_some() {
            to.fluid_level
        } else {
            0
        });
        let actual = transfer.amount.min(from.fluid_level).min(free_cap);
        if actual == 0 {
            continue;
        }

        let prev_to_level = if to_species.is_some() {
            to.fluid_level
        } else {
            0
        };
        let from_temp = voxel_temperature_k(&from);
        let to_temp = voxel_temperature_k(&to);

        from.material = 0;
        from.fluid_level -= actual;
        if from.fluid_level == 0 {
            from.fluid_type = 0;
            from.pressure = 0;
        } else {
            set_voxel_fluid_type(&mut from, transfer.species);
        }

        let new_to_level = prev_to_level + actual;
        let mixed_temp = if prev_to_level == 0 {
            from_temp
        } else {
            (f32::from(prev_to_level) * to_temp + f32::from(actual) * from_temp)
                / f32::from(new_to_level)
        };
        to.material = 0;
        set_voxel_fluid_type(&mut to, transfer.species);
        to.fluid_level = new_to_level;
        set_voxel_temperature_k(&mut to, mixed_temp);

        let _ = world.set_voxel(transfer.from, from);
        let _ = world.set_voxel(transfer.to, to);
        applied += 1;
    }

    applied
}

fn apply_level_sets(world: &mut VoxelWorld, sets: &[FluidLevelSet]) {
    for set in sets {
        for &(pos, target_level) in &set.cells {
            let mut voxel = world.get_voxel(pos);
            voxel.material = 0;
            voxel.fluid_level = target_level;
            if voxel.fluid_level == 0 {
                voxel.fluid_type = 0;
                voxel.pressure = 0;
            } else {
                set_voxel_fluid_type(&mut voxel, set.species);
            }
            let _ = world.set_voxel(pos, voxel);
        }
    }
}

fn refresh_all_gas_pressures(
    world: &mut VoxelWorld,
    sorted_coords: &[ChunkCoord],
    materials: &MaterialRegistry,
) -> usize {
    let mut updates = 0usize;
    for &coord in sorted_coords {
        let mut modified: Vec<(LocalPos, Voxel)> = Vec::new();
        {
            let Some(chunk) = world.get_chunk(coord) else {
                continue;
            };
            for index in 0..CHUNK_VOLUME {
                let local = LocalPos::from_index(index);
                let mut voxel = chunk.get(local);
                if update_gas_pressure(&mut voxel, materials) {
                    modified.push((local, voxel));
                }
            }
        }
        if !modified.is_empty()
            && let Some(chunk) = world.get_chunk_mut(coord)
        {
            for (local, voxel) in modified {
                let _ = chunk.set(local, voxel);
                updates += 1;
            }
        }
    }
    updates
}

fn collect_gas_pressure_moves(
    world: &VoxelWorld,
    sorted_coords: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: FluidStepConfig,
    tick: u64,
) -> Vec<FluidTransfer> {
    let per_chunk: Vec<Vec<FluidTransfer>> = sorted_coords
        .par_iter()
        .map(|&coord| {
            let mut local_moves = Vec::new();
            let Some(chunk) = world.get_chunk(coord) else {
                return local_moves;
            };
            let mut rng = chunk_rng(
                config.world_seed ^ 0x5151_A9A9_F00D_CAFE,
                coord,
                tick,
                SimSalt::FluidFlow,
            );

            for index in 0..CHUNK_VOLUME {
                let local = LocalPos::from_index(index);
                let voxel = chunk.get(local);
                let Some(species) = voxel_fluid_species(&voxel, materials) else {
                    continue;
                };
                if !is_gas_voxel(&voxel, species, materials) {
                    continue;
                }
                let def = &materials[species];
                let molar_mass = material_molar_mass(def, species, materials);
                let p_self = f64::from(ideal_gas_pressure_pa(
                    voxel.fluid_level,
                    def.density,
                    molar_mass,
                    voxel_temperature_k(&voxel),
                ));
                if p_self <= 0.0 {
                    continue;
                }

                let pos = coord.to_world_pos(local);
                let mut targets: Vec<(WorldPos, f64, usize)> = Vec::new();
                let mut sum_p_neighbors = 0.0f64;
                let mut total_free_cap = 0usize;

                for dir in Direction::all() {
                    let n_pos = neighbor_pos(pos, dir);
                    let n_voxel = world.get_voxel(n_pos);
                    if is_solid_blocker(&n_voxel, materials) {
                        continue;
                    }
                    let n_species = voxel_fluid_species(&n_voxel, materials);
                    if n_species.is_some() && n_species != Some(species) {
                        continue;
                    }
                    let n_level = if n_species == Some(species) {
                        n_voxel.fluid_level
                    } else {
                        0
                    };
                    let p_n = if n_level == 0 {
                        0.0
                    } else {
                        f64::from(ideal_gas_pressure_pa(
                            n_level,
                            def.density,
                            molar_mass,
                            voxel_temperature_k(&n_voxel),
                        ))
                    };
                    let delta_p = p_self - p_n;
                    if delta_p <= 16.0 {
                        continue;
                    }
                    let free_cap = usize::from(u8::MAX.saturating_sub(n_level));
                    if free_cap == 0 {
                        continue;
                    }
                    sum_p_neighbors += p_n;
                    total_free_cap += free_cap;
                    targets.push((n_pos, delta_p, free_cap));
                }

                if targets.is_empty() {
                    continue;
                }

                let k = targets.len() as f64;
                let mean_p = (p_self + sum_p_neighbors) / (k + 1.0);
                // Fraction of gas mass to move to approach local pressure equilibrium.
                let frac_eq = ((p_self - mean_p) / p_self).clamp(0.0, 1.0);
                let dt_scale = (f64::from(config.dt_seconds.max(0.0)) * 10.0).clamp(0.05, 0.5);
                let desired_f = (f64::from(voxel.fluid_level) * frac_eq * dt_scale)
                    .min(f64::from(voxel.fluid_level))
                    .min(total_free_cap as f64);

                let mut total_out = desired_f.floor() as usize;
                let frac = desired_f - (total_out as f64);
                if frac > 0.0 && f64::from(rng.next_f32()) < frac {
                    total_out = (total_out + 1)
                        .min(usize::from(voxel.fluid_level))
                        .min(total_free_cap);
                }
                if total_out == 0 {
                    continue;
                }

                for (to, amount) in split_outflow_unbiased(total_out, &targets, pos, tick, true) {
                    local_moves.push(FluidTransfer {
                        from: pos,
                        to,
                        species,
                        amount,
                    });
                }
            }
            local_moves
        })
        .collect();

    per_chunk.into_iter().flatten().collect()
}

fn apply_gas_transfers(
    world: &mut VoxelWorld,
    transfers: &[FluidTransfer],
    materials: &MaterialRegistry,
) -> (usize, usize) {
    let mut applied = 0usize;
    let mut pressure_updates = 0usize;

    for transfer in transfers {
        if transfer.amount == 0 {
            continue;
        }
        let mut from = world.get_voxel(transfer.from);
        let mut to = world.get_voxel(transfer.to);

        if voxel_fluid_species(&from, materials) != Some(transfer.species) {
            continue;
        }
        if is_solid_blocker(&to, materials) {
            continue;
        }
        let to_species = voxel_fluid_species(&to, materials);
        if to_species.is_some() && to_species != Some(transfer.species) {
            continue;
        }

        let prev_to_level = if to_species.is_some() {
            to.fluid_level
        } else {
            0
        };
        let free_cap = u8::MAX.saturating_sub(prev_to_level);
        let actual = transfer.amount.min(from.fluid_level).min(free_cap);
        if actual == 0 {
            continue;
        }

        let from_temp = voxel_temperature_k(&from);
        let to_temp = voxel_temperature_k(&to);

        from.material = 0;
        from.fluid_level -= actual;
        if from.fluid_level == 0 {
            from.fluid_type = 0;
            from.pressure = 0;
        } else {
            set_voxel_fluid_type(&mut from, transfer.species);
        }
        if update_gas_pressure(&mut from, materials) {
            pressure_updates += 1;
        }

        let new_to_level = prev_to_level + actual;
        let mixed_temp = if prev_to_level == 0 {
            from_temp
        } else {
            (f32::from(prev_to_level) * to_temp + f32::from(actual) * from_temp)
                / f32::from(new_to_level)
        };
        to.material = 0;
        set_voxel_fluid_type(&mut to, transfer.species);
        to.fluid_level = new_to_level;
        set_voxel_temperature_k(&mut to, mixed_temp);
        if update_gas_pressure(&mut to, materials) {
            pressure_updates += 1;
        }

        let _ = world.set_voxel(transfer.from, from);
        let _ = world.set_voxel(transfer.to, to);
        applied += 1;
    }

    (applied, pressure_updates)
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;
    use proptest::prelude::*;

    use super::{FluidStepConfig, fluid_transfer_rate, ideal_gas_pressure_pa, step_fluid};

    fn si_fluid_materials() -> MaterialRegistry {
        const SI_TOML: &str = r#"
[materials.stone]
id = 1
density = 2500.0
phase_at_293k = "Solid"
melting_point = 1500.0
boiling_point = 3000.0
thermal_conductivity = 2.5
specific_heat = 800.0
latent_heat_fusion = 400000.0
latent_heat_vaporization = 5000000.0
viscosity = 0.0
hardness = 3.0
tensile_strength = 5000000.0
compressive_strength = 100000000.0
slide_angle = 0.785
sound_absorption = [0.1, 0.1, 0.1]
sound_speed = 3000.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.5, 0.5, 0.5], roughness = 0.9, metallic = 0.0, emission = 0.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.wood]
id = 2
density = 700.0
phase_at_293k = "Solid"
melting_point = 873.0
boiling_point = 1200.0
ignition_point = 520.0
thermal_conductivity = 0.12
specific_heat = 1700.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
hardness = 0.35
tensile_strength = 40000000.0
compressive_strength = 50000000.0
slide_angle = 0.785
sound_absorption = [0.35, 0.28, 0.2]
sound_speed = 3300.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.42, 0.27, 0.14], roughness = 0.92, metallic = 0.0, emission = 0.0, ior = 1.45, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.oil]
id = 3
density = 800.0
phase_at_293k = "Liquid"
melting_point = 240.0
boiling_point = 550.0
thermal_conductivity = 0.15
specific_heat = 2000.0
latent_heat_fusion = 150000.0
latent_heat_vaporization = 250000.0
viscosity = 0.05
hardness = 0.0
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.0
sound_absorption = [0.05, 0.04, 0.03]
sound_speed = 1300.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.1, 0.08, 0.05], roughness = 0.1, metallic = 0.0, emission = 0.0, ior = 1.47, opacity = 0.8, absorption = [0.2, 0.2, 0.2], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.water]
id = 4
density = 1000.0
phase_at_293k = "Liquid"
melting_point = 273.15
boiling_point = 373.15
thermal_conductivity = 0.6
specific_heat = 4184.0
latent_heat_fusion = 334000.0
latent_heat_vaporization = 2257000.0
viscosity = 0.001
hardness = 0.0
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.0
sound_absorption = [0.05, 0.04, 0.03]
sound_speed = 1480.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.08, 0.18, 0.28], roughness = 0.02, metallic = 0.0, emission = 0.0, ior = 1.333, opacity = 0.4, absorption = [0.02, 0.01, 0.005], subsurface = 0.15, subsurface_color = [0.1, 0.2, 0.3], _padding = 0.0 }

[materials.air]
id = 5
density = 1.225
phase_at_293k = "Gas"
melting_point = 60.0
boiling_point = 78.8
thermal_conductivity = 0.026
specific_heat = 1005.0
latent_heat_fusion = 25000.0
latent_heat_vaporization = 199000.0
viscosity = 0.0000181
hardness = 0.0
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.0
sound_absorption = [0.01, 0.01, 0.02]
sound_speed = 343.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [1.0, 1.0, 1.0], roughness = 1.0, metallic = 0.0, emission = 0.0, ior = 1.0003, opacity = 0.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }
"#;
        MaterialRegistry::from_toml_str(SI_TOML).expect("parse SI fluid materials")
    }

    #[test]
    fn viscosity_transfer_rate_handles_zero_and_scales_with_kinematic_viscosity() {
        let inviscid = fluid_transfer_rate(0.0, 1000.0, 9.81, 0.05);
        let water = fluid_transfer_rate(0.001, 1000.0, 9.81, 0.05);
        let lava = fluid_transfer_rate(260.0, 2600.0, 9.81, 0.05);
        assert!(inviscid > water);
        assert!(water > lava * 100.0);
        assert!(lava > 0.0);
    }

    #[test]
    fn ideal_gas_pressure_scales_linearly_with_temperature() {
        let p_cold = ideal_gas_pressure_pa(128, 1.225, 0.028_97, 293.15);
        let p_hot = ideal_gas_pressure_pa(128, 1.225, 0.028_97, 586.30);
        assert!((p_cold - 103_064.0).abs() < 100.0, "got {p_cold}");
        assert!(((p_hot / p_cold) - 2.0).abs() < 1e-4);
    }

    #[test]
    fn fluid_flows_downward_first() {
        let materials = si_fluid_materials();
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let source = WorldPos { x: 0, y: 1, z: 0 };
        let _ = world.set_voxel(
            source,
            Voxel {
                material: 0,
                fluid_type: 4,
                fluid_level: 200,
                ..Voxel::VACUUM
            },
        );

        let stats = step_fluid(
            &mut world,
            &[coord],
            &materials,
            FluidStepConfig::default(),
            1,
        );
        let below = WorldPos { x: 0, y: 0, z: 0 };
        assert!(stats.downward_moves >= 1);
        assert!(world.get_voxel(below).fluid_level > 0);
        assert!(world.get_voxel(source).fluid_level < 200);
    }

    #[test]
    fn pressure_equalization_flattens_connected_surface() {
        let materials = si_fluid_materials();
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        for x in 0..=1 {
            let _ = world.set_voxel(
                WorldPos { x, y: -1, z: 0 },
                Voxel {
                    material: 1,
                    ..Voxel::VACUUM
                },
            );
        }
        let _ = world.set_voxel(
            WorldPos { x: 0, y: 0, z: 0 },
            Voxel {
                material: 0,
                fluid_type: 4,
                fluid_level: 255,
                ..Voxel::VACUUM
            },
        );
        let _ = world.set_voxel(
            WorldPos { x: 1, y: 0, z: 0 },
            Voxel {
                material: 0,
                fluid_type: 4,
                fluid_level: 0,
                ..Voxel::VACUUM
            },
        );

        let stats = step_fluid(
            &mut world,
            &[coord],
            &materials,
            FluidStepConfig::default(),
            4,
        );
        assert!(stats.pressure_equalizations >= 1);
        let a = world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).fluid_level;
        let b = world.get_voxel(WorldPos { x: 1, y: 0, z: 0 }).fluid_level;
        assert!((i16::from(a) - i16::from(b)).abs() <= 1);
    }

    proptest! {
        #[test]
        fn sealed_fluid_pair_conserves_total_volume(left in any::<u8>(), right in any::<u8>()) {
            let materials = si_fluid_materials();
            let mut world = VoxelWorld::new();
            let coord = ChunkCoord { x: 0, y: 0, z: 0 };
            for x in [-1_i64, 0, 1, 2] {
                let _ = world.set_voxel(
                    WorldPos { x, y: -1, z: 0 },
                    Voxel {
                        material: 1,
                        ..Voxel::VACUUM
                    },
                );
            }
            for wall in [
                WorldPos { x: -1, y: 0, z: 0 },
                WorldPos { x: 2, y: 0, z: 0 },
                WorldPos { x: 0, y: 0, z: -1 },
                WorldPos { x: 0, y: 0, z: 1 },
                WorldPos { x: 1, y: 0, z: -1 },
                WorldPos { x: 1, y: 0, z: 1 },
            ] {
                let _ = world.set_voxel(
                    wall,
                    Voxel {
                        material: 1,
                        ..Voxel::VACUUM
                    },
                );
            }
            let _ = world.set_voxel(
                WorldPos { x: 0, y: 0, z: 0 },
                Voxel {
                    material: 0,
                    fluid_type: if left > 0 { 4 } else { 0 },
                    fluid_level: left,
                    ..Voxel::VACUUM
                },
            );
            let _ = world.set_voxel(
                WorldPos { x: 1, y: 0, z: 0 },
                Voxel {
                    material: 0,
                    fluid_type: if right > 0 { 4 } else { 0 },
                    fluid_level: right,
                    ..Voxel::VACUUM
                },
            );

            let total_before = u16::from(left) + u16::from(right);
            let _ = step_fluid(&mut world, &[coord], &materials, FluidStepConfig::default(), 4);
            let total_after = u16::from(world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).fluid_level)
                + u16::from(world.get_voxel(WorldPos { x: 1, y: 0, z: 0 }).fluid_level);
            prop_assert_eq!(total_after, total_before);
        }
    }
}
