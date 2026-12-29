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

use cosmos_core::coord::{CHUNK_SIZE, CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::sim::{SimSalt, chunk_rng, next_unit_f32};
use cosmos_core::voxel::{
    MAX_ENCODABLE_PRESSURE_PASCAL, MaterialId, PASCALS_PER_PRESSURE_UNIT,
    STANDARD_ATMOSPHERE_PASCAL, VACUUM_MATERIAL_ID, Voxel, decode_liquid_fraction,
};
use cosmos_voxel::{ChunkData, VoxelWorld};

use crate::active::{adjacent_chunk, sort_chunks_morton, step_face, world_pos_morton_code};
use crate::phase::MOLAR_GAS_CONSTANT;
use crate::thermal::{GRAVITATIONAL_CONSTANT, GravityField, MICROGRAVITY_THRESHOLD_M_S2};

/// Dimensionless flow scaling constant `C_flow` from spec 04.
pub const FLUID_FLOW_COEFF: f64 = 0.5;

/// Reference kinematic viscosity `ν_ref` (m²/s) from spec 04.
pub const FLUID_KINEMATIC_VISCOSITY_REF_M2_S: f64 = 1.0e-4;

/// Linear mapping from gas `fluid_level` (`0..=255`) to `0..=2 * ρ_ref` (spec 03).
pub const GAS_LEVEL_TO_DENSITY_SCALE: f64 = 2.0 / 255.0;

/// Voxel edge length `L` in metres (1 voxel = 1 m exactly).
const VOXEL_LENGTH_M: f64 = 1.0;

/// Half-width (m) defining the same spherical radial shell band (`||r_n - r|| <= 0.5 m`).
pub const RADIAL_SHELL_HALF_WIDTH_M: f64 = 0.5;

/// Safety cap on cells visited in a single equipotential BFS flood-fill.
const MAX_EQUIPOTENTIAL_CELLS: usize = 4096;

/// Minimum liquid level required to spill laterally into a dry (vacuum or gas)
/// neighbour, modelling thin-film surface tension (~12.5% of a 1 m voxel) so a
/// single placed water cell forms a realistic shallow pool rather than 255 1-unit cells.
const MIN_LATERAL_SPILL_LEVEL: u8 = 32;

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
    /// Number of gas/vacuum voxels whose pressure was updated via the ideal-gas law.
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
#[allow(clippy::cast_possible_truncation)]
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
#[allow(clippy::cast_precision_loss)]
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
            dx.hypot(dy).hypot(dz)
        }
    }
}

/// Computes local gravitational acceleration `g_local` (m/s²) at `pos`.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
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
            let r_sq = dx.mul_add(dx, dy.mul_add(dy, dz * dz));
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
    decode_liquid_fraction(fluid_level).mul_add(VOXEL_LENGTH_M, radial_altitude_m(pos, gravity))
}

/// Evaluates ideal-gas pressure `P = n * R * T / V` (Pa) for a 1 m³ voxel.
///
/// Gas mass follows spec 03 (`fluid_level` in `0..=255` maps linearly to `0..=2 * ρ_ref`):
/// `m_gas = (2.0 * fluid_level / 255.0) * ρ_ref * 1 m³`, yielding molar count
/// `n = m_gas / molar_mass` and pressure clamped to [`MAX_ENCODABLE_PRESSURE_PASCAL`].
#[must_use]
#[allow(clippy::cast_possible_truncation)]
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
    let m_gas = f64::from(fluid_level)
        * GAS_LEVEL_TO_DENSITY_SCALE
        * f64::from(density_ref_kg_m3)
        * VOXEL_LENGTH_M;
    let n_mol = m_gas / f64::from(molar_mass_kg_per_mol);
    let p_pa = n_mol * MOLAR_GAS_CONSTANT * f64::from(temperature_k) / VOXEL_LENGTH_M;
    p_pa.clamp(0.0, f64::from(MAX_ENCODABLE_PRESSURE_PASCAL)) as f32
}

/// Thermodynamic state for one pressure stencil. A missing sample is an
/// impermeable cell. A vacuum has no species and can accept any gas.
#[derive(Clone, Copy, Default)]
struct PressureSample {
    species: MaterialId,
    level: u8,
    pressure_pa: f32,
    source: bool,
}

impl PressureSample {
    // The ideal value is used on both sides of each gradient. Only the
    // persistent voxel pressure is rounded to the storage resolution.
    fn read(voxel: Voxel, materials: &MaterialRegistry) -> Option<Self> {
        let Some(species) = voxel_fluid_species(voxel, materials) else {
            return (voxel.material == VACUUM_MATERIAL_ID).then(Self::default);
        };
        let def = &materials[species];
        Some(Self {
            species,
            level: voxel.fluid_level,
            pressure_pa: ideal_gas_pressure_pa(
                voxel.fluid_level,
                def.density,
                def.molar_mass,
                voxel.temperature_kelvin(),
            ),
            source: is_gas_voxel(voxel, species, materials),
        })
    }

    fn refresh(self, voxel: &mut Voxel) -> bool {
        if !self.source && voxel.fluid_level != 0 {
            return false;
        }
        let before = *voxel;
        voxel.set_pressure_pascal(self.pressure_pa);
        *voxel != before
    }
}

/// Refreshes the stored pressure of gas or vacuum. Returns whether it changed.
pub fn update_gas_pressure(voxel: &mut Voxel, materials: &MaterialRegistry) -> bool {
    PressureSample::read(*voxel, materials).is_some_and(|sample| sample.refresh(voxel))
}

/// Advances the unified radial fluid and ideal-gas solver by one tick.
pub fn step_fluid(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: FluidStepConfig,
    tick: u64,
) -> FluidStepStats {
    step_fluid_with_wakes(world, active, materials, config, tick).0
}

/// Advances the unified radial fluid and ideal-gas solver by one tick and returns
/// any neighbouring [`ChunkCoord`]s that received cross-chunk liquid transfers.
pub fn step_fluid_with_wakes(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: FluidStepConfig,
    tick: u64,
) -> (FluidStepStats, Vec<ChunkCoord>) {
    let sorted_coords = sort_chunks_morton(active);
    if sorted_coords.is_empty() {
        return (FluidStepStats::default(), Vec::new());
    }

    let mut stats = FluidStepStats::default();
    let mut cross_chunk_wakes = FxHashSet::default();
    // One proposal list per chunk containing liquid. A blocked pool can
    // still spread or settle even when all its proposal lists are empty.
    let inward = collect_inward_liquid_moves(world, &sorted_coords, materials, config, tick);
    if !inward.is_empty() {
        stats.downward_moves =
            apply_liquid_transfers(world, inward, materials, &mut cross_chunk_wakes);

        // Keep the full active set. Inward flow can wet a dry neighbour
        // before lateral flow, buoyancy and surface settling see it.
        let lateral =
            collect_lateral_liquid_equalizations(world, &sorted_coords, materials, config, tick);
        stats.lateral_equalizations =
            apply_liquid_transfers(world, lateral, materials, &mut cross_chunk_wakes);

        let swaps = collect_density_swaps(world, &sorted_coords, materials, config);
        stats.density_swaps = apply_density_swaps(world, &swaps, materials);

        if tick.is_multiple_of(u64::from(config.equalize_every_n_ticks.max(1))) {
            let sets = collect_equipotential_sets(world, &sorted_coords, materials, config.gravity);
            stats.pressure_equalizations = sets.len();
            apply_level_sets(world, &sets);
        }
    }

    (stats.gas_transfers, stats.gas_pressure_updates) =
        step_gas(world, &sorted_coords, materials, config, tick);

    let mut wakes: Vec<ChunkCoord> = cross_chunk_wakes.into_iter().collect();
    wakes.sort_unstable_by_key(|c| (c.x, c.y, c.z));

    (stats, wakes)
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
/// well as legacy encoding where `material` holds a liquid/gas ID alongside `fluid_level > 0`.
pub(crate) fn voxel_fluid_species(
    voxel: Voxel,
    materials: &MaterialRegistry,
) -> Option<MaterialId> {
    if voxel.fluid_level == 0 {
        return None;
    }
    if voxel.material == VACUUM_MATERIAL_ID {
        let ft = voxel.fluid_type;
        return (ft != VACUUM_MATERIAL_ID && materials.get(ft).is_some()).then_some(ft);
    }
    if let Some(def) = materials.get(voxel.material)
        && matches!(
            def.phase_at_293k,
            Phase::Liquid | Phase::Gas | Phase::Plasma
        )
    {
        let ft = voxel.fluid_type;
        return Some(if ft != VACUUM_MATERIAL_ID && materials.get(ft).is_some() {
            ft
        } else {
            voxel.material
        });
    }
    None
}

/// Returns `true` if `voxel` is an impermeable structural solid blocking fluid flow.
pub(crate) fn is_solid_blocker(voxel: Voxel, materials: &MaterialRegistry) -> bool {
    voxel.material != VACUUM_MATERIAL_ID && voxel_fluid_species(voxel, materials).is_none()
}

/// Returns `true` if a fluid voxel of `species` behaves as a gas/plasma at its current `(T, P)`.
#[allow(clippy::cast_possible_truncation)]
#[must_use]
pub fn is_gas_voxel(voxel: Voxel, species: MaterialId, materials: &MaterialRegistry) -> bool {
    let Some(def) = materials.get(species) else {
        return false;
    };
    if matches!(def.phase_at_293k, Phase::Gas | Phase::Plasma) {
        return true;
    }
    if def.boiling_point > 0.0 {
        let t_k = voxel.temperature_kelvin();
        let p_pa = voxel.pressure_pascal();
        // At pressures above 1 atm, boiling point rises via Clausius-Clapeyron; at unpressurised
        // `0 Pa` liquid fixtures, compare against the 1 atm boiling point so room-temperature
        // liquids remain liquid.
        let effective_boil = if p_pa > STANDARD_ATMOSPHERE_PASCAL {
            let dh = f64::from(def.latent_heat_vaporization.max(0.0)) * f64::from(def.molar_mass);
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

const fn neighbor_pos(pos: WorldPos, dir: Direction) -> WorldPos {
    let (dx, dy, dz) = dir.offset();
    WorldPos {
        x: pos.x + dx as i64,
        y: pos.y + dy as i64,
        z: pos.z + dz as i64,
    }
}

fn fetch_face_neighbors(world: &VoxelWorld, coord: ChunkCoord) -> [Option<&ChunkData>; 6] {
    Direction::all().map(|dir| world.get_chunk(adjacent_chunk(coord, dir)))
}

// Use the same wrapping and face order for voxel and pressure stencils.
fn face_sample<T>(
    local: LocalPos,
    dir: Direction,
    neighbor: Option<&ChunkData>,
    inside: impl FnOnce(LocalPos) -> Option<T>,
    outside: impl FnOnce(Voxel) -> Option<T>,
) -> Option<T> {
    let (at, crossed) = step_face(local, dir);
    if crossed {
        outside(neighbor?.get(at))
    } else {
        inside(at)
    }
}

fn neighbor_voxel_fast(
    chunk: &ChunkData,
    neighbors: &[Option<&ChunkData>; 6],
    local: LocalPos,
    dir: Direction,
    dir_idx: usize,
) -> Option<Voxel> {
    face_sample(
        local,
        dir,
        neighbors[dir_idx],
        |at| Some(chunk.get(at)),
        Some,
    )
}

fn liquid_cells<'a>(
    chunk: &'a ChunkData,
    materials: &'a MaterialRegistry,
) -> impl Iterator<Item = (LocalPos, Voxel, MaterialId)> + 'a {
    chunk.ext.as_deref().into_iter().flat_map(move |ext| {
        ext.fluid_level
            .iter()
            .enumerate()
            .filter_map(move |(index, &level)| {
                if level == 0 {
                    return None;
                }
                // Permanent gases cannot be liquid at any pressure supported by
                // is_gas_voxel. Avoid decoding atmosphere on every liquid sweep.
                let fluid = ext.fluid_type[index];
                if fluid != VACUUM_MATERIAL_ID
                    && materials
                        .get(fluid)
                        .is_some_and(|def| matches!(def.phase_at_293k, Phase::Gas | Phase::Plasma))
                {
                    return None;
                }
                let local = LocalPos::from_index(index);
                let voxel = chunk.get(local);
                let species = voxel_fluid_species(voxel, materials)?;
                (!is_gas_voxel(voxel, species, materials)).then_some((local, voxel, species))
            })
    })
}

#[allow(clippy::cast_possible_truncation)]
const fn unbiased_start_index(pos: WorldPos, tick: u64, count: usize) -> usize {
    if count <= 1 {
        return 0;
    }
    let mut h = pos.x.cast_unsigned().wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ pos.y.cast_unsigned().wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ pos.z.cast_unsigned().wrapping_mul(0x94D0_49BB_1331_11EB)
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
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn split_outflow_unbiased(
    total_out: usize,
    targets: &[(WorldPos, f64, usize)],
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

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
fn collect_inward_liquid_moves(
    world: &VoxelWorld,
    sorted_coords: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: FluidStepConfig,
    tick: u64,
) -> Vec<Vec<FluidTransfer>> {
    if matches!(config.gravity, GravityField::Microgravity) {
        return Vec::new();
    }

    let per_chunk: Vec<_> = sorted_coords
        .par_iter()
        .map(|&coord| {
            let chunk = world.get_chunk(coord)?;
            let mut local_moves = None;
            let neighbors = fetch_face_neighbors(world, coord);
            let mut rng = chunk_rng(config.world_seed, coord, tick, SimSalt::FluidFlow);

            for (local, voxel, species) in liquid_cells(chunk, materials) {
                let moves = local_moves.get_or_insert_with(Vec::new);
                let pos = coord.to_world_pos(local);
                let g_local = local_gravity_m_s2(pos, config.gravity);
                if g_local < MICROGRAVITY_THRESHOLD_M_S2 {
                    continue;
                }

                let r_self = radial_altitude_m(pos, config.gravity);
                let mut inward_targets: Vec<(WorldPos, f64, usize)> = Vec::new();
                let mut total_free_cap = 0usize;

                for (dir_idx, dir) in Direction::all().into_iter().enumerate() {
                    let n_pos = neighbor_pos(pos, dir);
                    let r_n = radial_altitude_m(n_pos, config.gravity);
                    let drop = r_self - r_n;
                    if drop <= RADIAL_SHELL_HALF_WIDTH_M {
                        continue;
                    }
                    let Some(n_voxel) = neighbor_voxel_fast(chunk, &neighbors, local, dir, dir_idx)
                    else {
                        continue;
                    };
                    if is_solid_blocker(n_voxel, materials) {
                        continue;
                    }
                    let n_species = voxel_fluid_species(n_voxel, materials);
                    let n_is_gas = n_species.is_some_and(|s| is_gas_voxel(n_voxel, s, materials));
                    if n_species.is_some() && n_species != Some(species) && !n_is_gas {
                        continue;
                    }
                    let n_level = if n_species == Some(species) {
                        n_voxel.fluid_level
                    } else {
                        0
                    };
                    let free_cap = usize::from(u8::MAX.saturating_sub(n_level));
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
                let total_out = if voxel.fluid_level <= 12 {
                    // Drain tiny free-falling droplets cleanly rather than leaving 1-unit
                    // floating remnants lingering in mid-air via exponential decay.
                    usize::from(voxel.fluid_level).min(total_free_cap)
                } else {
                    let desired_f =
                        (f64::from(voxel.fluid_level) * f64::from(rate)).min(total_free_cap as f64);
                    let mut out = desired_f.floor() as usize;
                    let frac = desired_f - (out as f64);
                    if frac > 0.0 && f64::from(next_unit_f32(&mut rng)) < frac {
                        out = (out + 1)
                            .min(usize::from(voxel.fluid_level))
                            .min(total_free_cap);
                    }
                    out
                };
                if total_out == 0 {
                    continue;
                }

                for (to, amount) in
                    split_outflow_unbiased(total_out, &inward_targets, pos, tick, false)
                {
                    moves.push(FluidTransfer {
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

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
fn collect_lateral_liquid_equalizations(
    world: &VoxelWorld,
    sorted_coords: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: FluidStepConfig,
    tick: u64,
) -> Vec<Vec<FluidTransfer>> {
    sorted_coords
        .par_iter()
        .map(|&coord| {
            let mut local_moves = Vec::new();
            let Some(chunk) = world.get_chunk(coord) else {
                return local_moves;
            };
            let neighbors = fetch_face_neighbors(world, coord);
            let mut rng = chunk_rng(
                config.world_seed ^ 0xA5A5_5A5A_1234_5678,
                coord,
                tick,
                SimSalt::FluidFlow,
            );

            for (local, voxel, species) in liquid_cells(chunk, materials) {
                let pos = coord.to_world_pos(local);
                let g_local = local_gravity_m_s2(pos, config.gravity);
                if g_local < MICROGRAVITY_THRESHOLD_M_S2 {
                    continue;
                }

                let r_self = radial_altitude_m(pos, config.gravity);
                let phi_self =
                    decode_liquid_fraction(voxel.fluid_level).mul_add(VOXEL_LENGTH_M, r_self);
                let mut targets: Vec<(WorldPos, f64, usize)> = Vec::new();
                let mut sum_phi_neighbors = 0.0f64;
                let mut total_free_cap = 0usize;

                for (dir_idx, dir) in Direction::all().into_iter().enumerate() {
                    let n_pos = neighbor_pos(pos, dir);
                    let r_n = radial_altitude_m(n_pos, config.gravity);
                    if (r_n - r_self).abs() > RADIAL_SHELL_HALF_WIDTH_M {
                        continue;
                    }
                    let Some(n_voxel) = neighbor_voxel_fast(chunk, &neighbors, local, dir, dir_idx)
                    else {
                        continue;
                    };
                    if is_solid_blocker(n_voxel, materials) {
                        continue;
                    }
                    let n_species = voxel_fluid_species(n_voxel, materials);
                    let n_is_gas = n_species.is_some_and(|s| is_gas_voxel(n_voxel, s, materials));
                    if n_species.is_some() && n_species != Some(species) && !n_is_gas {
                        continue;
                    }
                    if n_species != Some(species) && voxel.fluid_level < MIN_LATERAL_SPILL_LEVEL {
                        continue;
                    }
                    let n_level = if n_species == Some(species) {
                        n_voxel.fluid_level
                    } else {
                        0
                    };
                    let phi_n = decode_liquid_fraction(n_level).mul_add(VOXEL_LENGTH_M, r_n);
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
                if frac > 0.0 && f64::from(next_unit_f32(&mut rng)) < frac {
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
        .collect()
}

#[allow(clippy::cast_possible_truncation)]
fn collect_density_swaps(
    world: &VoxelWorld,
    sorted_coords: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: FluidStepConfig,
) -> Vec<DensitySwap> {
    let per_chunk: Vec<Vec<DensitySwap>> = sorted_coords
        .par_iter()
        .map(|&coord| {
            let mut local_swaps = Vec::new();
            let Some(chunk) = world.get_chunk(coord) else {
                return local_swaps;
            };
            let neighbors = fetch_face_neighbors(world, coord);
            for (local, _, species) in liquid_cells(chunk, materials) {
                let pos = coord.to_world_pos(local);
                let g_local = local_gravity_m_s2(pos, config.gravity);
                if g_local < MICROGRAVITY_THRESHOLD_M_S2 {
                    continue;
                }
                let r_self = radial_altitude_m(pos, config.gravity);
                let density_self = materials[species].density;

                let mut best: Option<(WorldPos, MaterialId, f64)> = None;
                for (dir_idx, dir) in Direction::all().into_iter().enumerate() {
                    let n_pos = neighbor_pos(pos, dir);
                    let r_n = radial_altitude_m(n_pos, config.gravity);
                    let drop = r_self - r_n;
                    if drop <= RADIAL_SHELL_HALF_WIDTH_M {
                        continue;
                    }
                    let Some(n_voxel) = neighbor_voxel_fast(chunk, &neighbors, local, dir, dir_idx)
                    else {
                        continue;
                    };
                    // Only swap with another mobile fluid/gas, never with a structural solid.
                    let Some(n_species) = voxel_fluid_species(n_voxel, materials) else {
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
        if voxel_fluid_species(from, materials) != Some(swap.from_species)
            || voxel_fluid_species(to, materials) != Some(swap.to_species)
        {
            continue;
        }
        // Normalise both swapped fluid cells to canonical spec 03 representation.
        from.material = VACUUM_MATERIAL_ID;
        from.fluid_type = swap.from_species;
        to.material = VACUUM_MATERIAL_ID;
        to.fluid_type = swap.to_species;

        let _ = world.set_voxel(swap.from, to);
        let _ = world.set_voxel(swap.to, from);
        claimed.insert(swap.from);
        claimed.insert(swap.to);
        applied += 1;
    }

    applied
}

/// Fill the lowest available volume quanta first. Each cell contributes 255
/// successive slots, spaced 1/255 m apart. A common integer head includes
/// all slots below it, even when some cells have drained or reached capacity.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn settle_surface(component: &[(WorldPos, f64, u8)]) -> Vec<(WorldPos, u8)> {
    let total: usize = component
        .iter()
        .map(|&(_, _, level)| usize::from(level))
        .sum();
    let bottom = component.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
    let beds: Vec<_> = component
        .iter()
        .map(|c| (c.1 - bottom) * f64::from(u8::MAX) / VOXEL_LENGTH_M)
        .collect();
    // Rust's saturating float-to-u8 conversion implements the cell bounds.
    let level = |head: u16, bed: f64| (f64::from(head) - bed.ceil()) as u8;
    let mut low = 0;
    // The shell spans at most one metre of bed elevation plus one metre of water.
    let mut high = 2 * u16::from(u8::MAX) + 1;
    while high - low > 1 {
        let mid = u16::midpoint(low, high);
        let filled: usize = beds.iter().map(|&bed| usize::from(level(mid, bed))).sum();
        if filled <= total {
            low = mid;
        } else {
            high = mid;
        }
    }
    let mut remaining = total;
    let mut candidates = Vec::new();
    let mut cells = Vec::with_capacity(component.len());
    for (index, (&(pos, _, _), bed)) in component.iter().zip(beds).enumerate() {
        let fill = level(low, bed);
        remaining -= usize::from(fill);
        cells.push((pos, fill));
        if level(high, bed) > fill {
            candidates.push((bed + f64::from(fill), index));
        }
    }
    if remaining > 0 {
        // The next head adds strictly more than the remainder. Break ties
        // by deterministic BFS order, independent of worker completion time.
        let (lowest, _, _) = candidates.select_nth_unstable_by(remaining, |a, b| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        });
        for &mut (_, index) in lowest {
            cells[index].1 += 1;
        }
    }
    cells
}

fn collect_equipotential_sets(
    world: &VoxelWorld,
    sorted_coords: &[ChunkCoord],
    materials: &MaterialRegistry,
    gravity: GravityField,
) -> Vec<FluidLevelSet> {
    let mut visited = FxHashSet::default();
    let mut sets = Vec::new();

    for &coord in sorted_coords {
        let Some(chunk) = world.get_chunk(coord) else {
            continue;
        };
        for (local, _, species) in liquid_cells(chunk, materials) {
            let start = coord.to_world_pos(local);
            if !visited.insert(start) {
                continue;
            }
            let r_start = radial_altitude_m(start, gravity);
            let mut queue = VecDeque::new();
            queue.push_back(start);
            let mut component: Vec<(WorldPos, f64, u8)> = Vec::new();

            while let Some(pos) = queue.pop_front() {
                let voxel = world.get_voxel(pos);
                if voxel_fluid_species(voxel, materials) != Some(species) {
                    continue;
                }
                let r_pos = radial_altitude_m(pos, gravity);
                component.push((pos, r_pos, voxel.fluid_level));
                for dir in Direction::all() {
                    if component.len() + queue.len() >= MAX_EQUIPOTENTIAL_CELLS {
                        break;
                    }
                    let n_pos = neighbor_pos(pos, dir);
                    if visited.contains(&n_pos) {
                        continue;
                    }
                    let r_n = radial_altitude_m(n_pos, gravity);
                    if (r_n - r_start).abs() > RADIAL_SHELL_HALF_WIDTH_M {
                        continue;
                    }
                    let next = world.get_voxel(n_pos);
                    if voxel_fluid_species(next, materials) == Some(species)
                        && !is_gas_voxel(next, species, materials)
                    {
                        visited.insert(n_pos);
                        queue.push_back(n_pos);
                    }
                }
            }

            if component.len() <= 1 {
                continue;
            }

            let cells = if component.iter().all(|c| c.2 == u8::MAX) {
                component
                    .into_iter()
                    .map(|(pos, _, level)| (pos, level))
                    .collect()
            } else {
                settle_surface(&component)
            };
            sets.push(FluidLevelSet { species, cells });
        }
    }

    sets
}

fn move_levels(
    from: &mut Voxel,
    to: &mut Voxel,
    amount: u8,
    species: MaterialId,
    prev_to_level: u8,
    displaced_gas: Option<(MaterialId, u8, f32, f32)>,
) -> u8 {
    let free_cap = u8::MAX.saturating_sub(prev_to_level);
    let actual = amount.min(from.fluid_level).min(free_cap);
    if actual == 0 {
        return 0;
    }

    let from_temp = from.temperature_kelvin();
    let to_temp = to.temperature_kelvin();

    from.material = VACUUM_MATERIAL_ID;
    from.fluid_level -= actual;
    if from.fluid_level == 0 {
        if let Some((gas_id, gas_level, gas_temp, gas_pressure)) = displaced_gas {
            from.fluid_type = gas_id;
            from.fluid_level = gas_level;
            from.set_temperature_kelvin(gas_temp);
            from.set_pressure_pascal(gas_pressure);
        } else {
            from.fluid_type = VACUUM_MATERIAL_ID;
            from.set_pressure_pascal(0.0);
        }
    } else {
        from.fluid_type = species;
    }

    let new_to_level = prev_to_level + actual;
    let mixed_temp = if prev_to_level == 0 {
        from_temp
    } else {
        f32::from(prev_to_level).mul_add(to_temp, f32::from(actual) * from_temp)
            / f32::from(new_to_level)
    };
    to.material = VACUUM_MATERIAL_ID;
    to.fluid_type = species;
    to.fluid_level = new_to_level;
    to.set_temperature_kelvin(mixed_temp);

    actual
}

fn apply_liquid_transfers(
    world: &mut VoxelWorld,
    transfers: Vec<Vec<FluidTransfer>>,
    materials: &MaterialRegistry,
    cross_chunk_wakes: &mut FxHashSet<ChunkCoord>,
) -> usize {
    let mut applied = 0usize;

    for transfer in transfers.into_iter().flatten() {
        if transfer.amount == 0 {
            continue;
        }
        let mut from = world.get_voxel(transfer.from);
        let mut to = world.get_voxel(transfer.to);

        if voxel_fluid_species(from, materials) != Some(transfer.species) {
            continue;
        }
        if is_solid_blocker(to, materials) {
            continue;
        }
        let to_species = voxel_fluid_species(to, materials);
        let to_is_gas = to_species.is_some_and(|s| is_gas_voxel(to, s, materials));
        if to_species.is_some() && to_species != Some(transfer.species) && !to_is_gas {
            continue;
        }
        let displaced_gas = if to_is_gas {
            to_species.map(|gas_id| {
                (
                    gas_id,
                    to.fluid_level,
                    to.temperature_kelvin(),
                    to.pressure_pascal(),
                )
            })
        } else {
            None
        };

        let prev_to_level = if to_species == Some(transfer.species) {
            to.fluid_level
        } else {
            0
        };
        if move_levels(
            &mut from,
            &mut to,
            transfer.amount,
            transfer.species,
            prev_to_level,
            displaced_gas,
        ) == 0
        {
            continue;
        }

        let _ = world.set_voxel(transfer.from, from);
        let _ = world.set_voxel(transfer.to, to);
        let (from_coord, _) = transfer.from.to_chunk_and_local();
        let (to_coord, _) = transfer.to.to_chunk_and_local();
        if to_coord != from_coord {
            cross_chunk_wakes.insert(to_coord);
        }
        applied += 1;
    }

    applied
}

fn apply_level_sets(world: &mut VoxelWorld, sets: &[FluidLevelSet]) {
    for set in sets {
        for &(pos, target_level) in &set.cells {
            let prev = world.get_voxel(pos);
            let mut voxel = prev;
            voxel.material = VACUUM_MATERIAL_ID;
            voxel.fluid_level = target_level;
            if voxel.fluid_level == 0 {
                voxel.fluid_type = VACUUM_MATERIAL_ID;
                voxel.set_pressure_pascal(0.0);
            } else {
                voxel.fluid_type = set.species;
            }
            if voxel != prev {
                let _ = world.set_voxel(pos, voxel);
            }
        }
    }
}

#[derive(Default)]
struct GasPlan {
    updates: Vec<(LocalPos, Voxel)>,
    transfers: Vec<FluidTransfer>,
}

fn step_gas(
    world: &mut VoxelWorld,
    sorted_coords: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: FluidStepConfig,
    tick: u64,
) -> (usize, usize) {
    let plans: Vec<_> = sorted_coords
        .par_iter()
        .map(|&coord| {
            let mut plan = GasPlan::default();
            let Some(chunk) = world.get_chunk(coord) else {
                return plan;
            };
            let Some(ext) = chunk.ext.as_deref() else {
                return plan;
            };
            let samples: Vec<_> = (0..CHUNK_VOLUME)
                .map(|index| {
                    // A dry solid never participates in the pressure stencil.
                    if ext.fluid_level[index] == 0 && chunk.material[index] != VACUUM_MATERIAL_ID {
                        return None;
                    }
                    let local = LocalPos::from_index(index);
                    let mut voxel = chunk.get(local);
                    let mut sample = PressureSample::read(voxel, materials)?;
                    if sample.refresh(&mut voxel) {
                        plan.updates.push((local, voxel));
                        // Refreshing pressure can raise the boiling point before flow.
                        if sample.source {
                            sample.source = is_gas_voxel(voxel, sample.species, materials);
                        }
                    }
                    Some(sample)
                })
                .collect();
            plan.transfers = gas_transfers(world, coord, &samples, materials, config, tick);
            plan
        })
        .collect();

    // Finish all pressure writes before applying any transfers. An adjacent
    // chunk's ideal pressure depends only on its level, species and temperature,
    // so even a cross-chunk proposal can be computed before these writes.
    let mut updates = 0;
    for (&coord, plan) in sorted_coords.iter().zip(&plans) {
        updates += plan.updates.len();
        for &(local, voxel) in &plan.updates {
            let _ = world.set_voxel_non_visual(coord.to_world_pos(local), voxel);
        }
    }
    let mut moved = 0;
    for plan in plans {
        let (count, changed) = apply_gas_transfers(world, &plan.transfers, materials);
        moved += count;
        updates += changed;
    }
    (moved, updates)
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn gas_transfers(
    world: &VoxelWorld,
    coord: ChunkCoord,
    samples: &[Option<PressureSample>],
    materials: &MaterialRegistry,
    config: FluidStepConfig,
    tick: u64,
) -> Vec<FluidTransfer> {
    let mut local_moves = Vec::new();
    let neighbors = fetch_face_neighbors(world, coord);
    let mut rng = chunk_rng(
        config.world_seed ^ 0x5151_A9A9_F00D_CAFE,
        coord,
        tick,
        SimSalt::FluidFlow,
    );

    for (index, &sample) in samples.iter().enumerate() {
        let Some(cell) = sample.filter(|cell| cell.source) else {
            continue;
        };
        let local = LocalPos::from_index(index);
        let species = cell.species;
        let p_self = f64::from(cell.pressure_pa);
        if p_self <= 0.0 {
            continue;
        }
        // Require a drop above both two level quanta and 5% of the source
        // pressure. Smaller barometric and thermal gradients are stable.
        let p_per_unit = p_self / f64::from(cell.level);
        let min_delta_p = (p_per_unit * 2.0)
            .max(p_self * 0.05)
            .max(f64::from(PASCALS_PER_PRESSURE_UNIT));
        // Test only adjacent pressures, so a distant vacuum pocket cannot
        // trigger a full transfer search. Seam cells need the face walk below.
        let interior = [local.x, local.y, local.z]
            .into_iter()
            .all(|v| v > 0 && usize::from(v) < CHUNK_SIZE - 1);
        let stable = |at: usize| {
            samples[at].is_none_or(|n| p_self - f64::from(n.pressure_pa) <= min_delta_p)
        };
        // X-major strides for face neighbours within this chunk.
        if interior
            && [1, CHUNK_SIZE, CHUNK_SIZE * CHUNK_SIZE]
                .into_iter()
                .all(|stride| stable(index - stride) && stable(index + stride))
        {
            continue;
        }

        let pos = coord.to_world_pos(local);
        let mut targets: Vec<(WorldPos, f64, usize)> = Vec::new();
        let mut sum_p_neighbors = 0.0f64;
        let mut total_free_cap = 0usize;

        for (dir_idx, dir) in Direction::all().into_iter().enumerate() {
            let Some(other) = face_sample(
                local,
                dir,
                neighbors[dir_idx],
                |at| samples[at.to_index()],
                |voxel| PressureSample::read(voxel, materials),
            ) else {
                continue;
            };
            if other.species != VACUUM_MATERIAL_ID && other.species != species {
                continue;
            }
            let n_level = other.level;
            let p_n = f64::from(other.pressure_pa);
            let delta_p = p_self - p_n;
            if delta_p <= min_delta_p {
                continue;
            }
            let free_cap = usize::from(u8::MAX.saturating_sub(n_level));
            if free_cap == 0 {
                continue;
            }
            let n_pos = neighbor_pos(pos, dir);
            sum_p_neighbors += p_n;
            total_free_cap += free_cap;
            targets.push((n_pos, delta_p, free_cap));
        }

        if targets.is_empty() {
            continue;
        }

        let k = targets.len() as f64;
        let mean_p = (p_self + sum_p_neighbors) / (k + 1.0);
        let frac_eq = ((p_self - mean_p) / p_self).clamp(0.0, 1.0);
        let dt_scale = (f64::from(config.dt_seconds.max(0.0)) * 10.0).clamp(0.05, 0.5);
        let desired_f = (f64::from(cell.level) * frac_eq * dt_scale)
            .min(f64::from(cell.level))
            .min(total_free_cap as f64);

        let mut total_out = desired_f.floor() as usize;
        let frac = desired_f - (total_out as f64);
        if frac > 0.0 && f64::from(next_unit_f32(&mut rng)) < frac {
            total_out = (total_out + 1)
                .min(usize::from(cell.level))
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
}

/// Transfer a single fluid into an empty or compatible cell.
/// Returns the volume quanta moved and the number of pressure changes.
pub fn transfer_fluid(
    from: &mut Voxel,
    to: &mut Voxel,
    amount: u8,
    materials: &MaterialRegistry,
) -> (u8, usize) {
    let Some(species) = voxel_fluid_species(*from, materials) else {
        return (0, 0);
    };
    if is_solid_blocker(*to, materials) {
        return (0, 0);
    }
    let prev = match voxel_fluid_species(*to, materials) {
        None => 0,
        Some(id) if id == species => to.fluid_level,
        _ => return (0, 0),
    };
    let gas = is_gas_voxel(*from, species, materials);
    let actual = move_levels(from, to, amount, species, prev, None);
    if actual == 0 || !gas {
        return (actual, 0);
    }
    let updates = usize::from(update_gas_pressure(from, materials))
        + usize::from(update_gas_pressure(to, materials));
    (actual, updates)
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

        if voxel_fluid_species(from, materials) != Some(transfer.species)
            || !is_gas_voxel(from, transfer.species, materials)
        {
            continue;
        }
        let (moved, updates) = transfer_fluid(&mut from, &mut to, transfer.amount, materials);
        if moved == 0 {
            continue;
        }
        pressure_updates += updates;

        let _ = world.set_voxel_non_visual(transfer.from, from);
        let _ = world.set_voxel_non_visual(transfer.to, to);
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

    fn test_materials() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials")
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
        assert!((p_cold - 103_468.0).abs() < 150.0, "got {p_cold}");
        assert!(((p_hot / p_cold) - 2.0).abs() < 1e-4);
    }

    #[test]
    fn raised_boiling_point_stops_gas_outflow_before_planning() {
        let materials = test_materials();
        let water = materials.id_of("water").expect("water");
        let mut world = VoxelWorld::new();
        let source = WorldPos { x: 1, y: 1, z: 1 };
        let hot = Voxel::VACUUM
            .with_fluid(water, 128)
            .with_temperature_kelvin(380.0);
        assert!(super::is_gas_voxel(hot, water, &materials));
        let _ = world.set_voxel(source, hot);
        let stats = step_fluid(
            &mut world,
            &[source.to_chunk_and_local().0],
            &materials,
            FluidStepConfig {
                gravity: super::GravityField::Microgravity,
                ..FluidStepConfig::default()
            },
            1,
        );
        let compressed = world.get_voxel(source);
        assert!(!super::is_gas_voxel(compressed, water, &materials));
        assert_eq!(stats.gas_pressure_updates, 1);
        assert_eq!(stats.gas_transfers, 0);
        assert_eq!(compressed.fluid_level, hot.fluid_level);
    }

    #[test]
    fn neighbouring_gas_cells_keep_their_own_pressure_and_species() {
        let materials = test_materials();
        let air = materials.id_of("air").expect("air");
        let oxygen = materials.id_of("oxygen").expect("oxygen");
        let stone = materials.id_of("stone").expect("stone");
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        world.get_or_create_chunk(coord).material.fill(stone);

        // Pressure changes between neighbours of the same gas stay below
        // the flow threshold. Each successive state changes just one field.
        let cold = Voxel::VACUUM.with_fluid(air, 128);
        let mut settled = cold;
        assert!(super::update_gas_pressure(&mut settled, &materials));
        let warm = settled.with_temperature_kelvin(294.0);
        let dense = warm.with_fluid(air, 129);
        let other = dense.with_fluid(oxygen, 129);
        let mut blocked = other;
        blocked.material = stone;
        let row = [cold, cold, settled, warm, dense, other, other, blocked];
        let position = |i| WorldPos {
            x: i64::try_from(i).unwrap() + 2,
            y: 3,
            z: 4,
        };
        for (i, voxel) in row.into_iter().enumerate() {
            let _ = world.set_voxel(position(i), voxel);
        }
        world.clear_render_dirty();
        let stats = step_fluid(
            &mut world,
            &[coord],
            &materials,
            FluidStepConfig::default(),
            1,
        );
        assert_eq!(stats.gas_transfers, 0);
        let mut updates = 0;
        for (i, mut voxel) in row.into_iter().enumerate() {
            updates += usize::from(super::update_gas_pressure(&mut voxel, &materials));
            assert_eq!(world.get_voxel(position(i)), voxel);
        }
        assert_eq!(stats.gas_pressure_updates, updates);
        assert!(world.render_dirty().is_empty());
    }

    #[test]
    fn a_uniform_source_chunk_can_still_vent_across_a_seam() {
        let materials = test_materials();
        let air = materials.id_of("air").expect("air");
        let mut world = VoxelWorld::new();
        let source = WorldPos { x: -1, y: 7, z: 8 };
        let target = WorldPos { x: 0, ..source };
        let coord = source.to_chunk_and_local().0;
        // Every non-solid cell inside this chunk has the source pressure.
        // Only the vacuum across the positive X face can accept gas.
        world
            .get_or_create_chunk(coord)
            .material
            .fill(materials.id_of("stone").expect("stone"));
        let _ = world.get_or_create_chunk(target.to_chunk_and_local().0);
        let _ = world.set_voxel(source, Voxel::VACUUM.with_fluid(air, 128));
        let stats = step_fluid(
            &mut world,
            &[coord],
            &materials,
            FluidStepConfig::default(),
            1,
        );
        assert_eq!(stats.gas_transfers, 1);
        let remaining = world.get_voxel(source).fluid_level;
        let received = world.get_voxel(target).fluid_level;
        assert!(received > 0);
        assert_eq!(remaining + received, 128);
    }

    #[test]
    fn face_gradients_use_ideal_pressure_inside_and_across_chunks() {
        let materials = test_materials();
        let air = materials.id_of("air").expect("air");
        let wall = Voxel::solid(materials.id_of("stone").expect("stone"));
        // The ideal drop exceeds 5% by 4.75 Pa. Rounding each pressure
        // to 16 Pa before differencing would suppress the flow.
        let high = Voxel::VACUUM
            .with_fluid(air, 200)
            .with_temperature_kelvin(294.625);
        let low = Voxel::VACUUM
            .with_fluid(air, 188)
            .with_temperature_kelvin(297.75);
        for dir in super::Direction::all() {
            let corner = WorldPos { x: 0, y: 0, z: 0 };
            let boundary = if matches!(
                dir,
                super::Direction::PosX | super::Direction::PosY | super::Direction::PosZ
            ) {
                super::neighbor_pos(corner, dir.opposite())
            } else {
                corner
            };
            let interior = WorldPos {
                x: 12,
                y: 13,
                z: 14,
            };
            for source in [interior, boundary] {
                let target = super::neighbor_pos(source, dir);
                let mut world = VoxelWorld::new();
                for pos in [source, target] {
                    for face in super::Direction::all() {
                        let _ = world.set_voxel(super::neighbor_pos(pos, face), wall);
                    }
                }
                let _ = world.set_voxel(source, high);
                let _ = world.set_voxel(target, low);
                let coords = [target.to_chunk_and_local().0, source.to_chunk_and_local().0];
                assert_eq!(coords[0] == coords[1], source == interior);
                let stats = step_fluid(
                    &mut world,
                    &coords,
                    &materials,
                    FluidStepConfig::default(),
                    1,
                );
                assert_eq!(stats.gas_transfers, 1, "{dir:?}");
                let from = world.get_voxel(source);
                let to = world.get_voxel(target);
                assert!(from.fluid_level < high.fluid_level);
                assert_eq!(
                    high.fluid_level - from.fluid_level,
                    to.fluid_level - low.fluid_level
                );
            }
        }
    }

    #[test]
    fn fluid_flows_downward_first() {
        let materials = test_materials();
        let water = materials.id_of("water").expect("water");
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let source = WorldPos { x: 0, y: 1, z: 0 };
        let _ = world.set_voxel(source, Voxel::VACUUM.with_fluid(water, 200));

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
    fn water_crossing_a_chunk_face_spreads_in_the_same_step() {
        let materials = test_materials();
        let water = materials.id_of("water").expect("water");
        let stone = materials.id_of("stone").expect("stone");
        let mut world = VoxelWorld::new();
        let source = WorldPos { x: 4, y: 0, z: 4 };
        let below = WorldPos { y: -1, ..source };
        let side = WorldPos { x: 5, ..below };
        let active = [source, below].map(|p| p.to_chunk_and_local().0);
        for coord in active {
            world.get_or_create_chunk(coord).material.fill(stone);
        }
        let _ = world.set_voxel(source, Voxel::VACUUM.with_fluid(water, u8::MAX));
        let _ = world.set_voxel(below, Voxel::VACUUM);
        let _ = world.set_voxel(side, Voxel::VACUUM);
        // Give the falling water time to exceed the minimum spill level.
        let config = FluidStepConfig {
            dt_seconds: 0.1,
            ..FluidStepConfig::default()
        };
        let (stats, wakes) =
            super::step_fluid_with_wakes(&mut world, &active, &materials, config, 1);
        assert_eq!(wakes, [active[1]]);
        assert_eq!(stats.downward_moves, 1);
        assert_eq!(stats.lateral_equalizations, 1);
        assert!(world.get_voxel(side).fluid_level > 0);
        let total = [source, below, side]
            .map(|p| u16::from(world.get_voxel(p).fluid_level))
            .into_iter()
            .sum::<u16>();
        assert_eq!(total, u16::from(u8::MAX));
    }

    #[test]
    fn liquid_falls_and_spreads_through_ambient_atmosphere_conserving_mass() {
        let materials = test_materials();
        let water = materials.id_of("water").expect("water");
        let air = materials.id_of("air").expect("air");
        let stone = materials.id_of("stone").expect("stone");
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };

        // Floor at y = 2 and ambient air everywhere above it (matching planetary terrain).
        for z in 4..13 {
            for x in 4..13 {
                let _ = world.set_voxel(WorldPos { x, y: 2, z }, Voxel::solid(stone));
                for y in 3..9 {
                    let _ = world.set_voxel(
                        WorldPos { x, y, z },
                        Voxel::new(0, air, u8::MAX, 293.15, 101_325.0),
                    );
                }
            }
        }
        // Place a 2-block water pillar above the floor.
        let top = WorldPos { x: 8, y: 5, z: 8 };
        let mid = WorldPos { x: 8, y: 4, z: 8 };
        let _ = world.set_voxel(top, Voxel::new(0, water, u8::MAX, 293.15, 101_325.0));
        let _ = world.set_voxel(mid, Voxel::new(0, water, u8::MAX, 293.15, 101_325.0));

        for tick in 1..=60 {
            let _ = step_fluid(
                &mut world,
                &[coord],
                &materials,
                FluidStepConfig::default(),
                tick,
            );
        }

        // The suspended top cell must drain completely and water must spread laterally at y = 3.
        let top_after = world.get_voxel(top);
        assert_ne!(
            top_after.fluid_type, water,
            "suspended water column should drain downward through air"
        );
        let floor_center = world.get_voxel(WorldPos { x: 8, y: 3, z: 8 });
        let floor_side = world.get_voxel(WorldPos { x: 9, y: 3, z: 8 });
        assert_eq!(floor_center.fluid_type, water);
        assert!(floor_center.fluid_level > 0);
        assert_eq!(
            floor_side.fluid_type, water,
            "water must spread laterally into adjacent air cells on the floor"
        );
        assert!(floor_side.fluid_level > 0);

        let mut total_water = 0u32;
        for z in 4..13 {
            for y in 3..9 {
                for x in 4..13 {
                    let v = world.get_voxel(WorldPos { x, y, z });
                    if v.material == 0 && v.fluid_type == water {
                        total_water += u32::from(v.fluid_level);
                    }
                }
            }
        }
        assert_eq!(
            total_water,
            u32::from(u8::MAX) * 2,
            "liquid flow through air must conserve total water mass"
        );
    }

    #[test]
    fn sloping_shore_conserves_volume_at_dry_and_saturated_bounds() {
        let beds = [0.0, 0.2, 0.4, 0.6, 0.8];
        for fill in [1, 40, 128, 230, 254] {
            let component: Vec<_> = beds
                .iter()
                .enumerate()
                .map(|(x, &r)| {
                    (
                        WorldPos {
                            x: i64::try_from(x).unwrap(),
                            y: 0,
                            z: 0,
                        },
                        r,
                        fill,
                    )
                })
                .collect();
            let cells = super::settle_surface(&component);
            let volume: usize = cells.iter().map(|c| usize::from(c.1)).sum();
            assert_eq!(volume, beds.len() * usize::from(fill));
            for (i, &(_, a)) in cells.iter().enumerate() {
                for (j, &(_, b)) in cells.iter().enumerate() {
                    if a > 0 && b < u8::MAX {
                        assert!(
                            f64::mul_add(beds[i], 255.0, f64::from(a))
                                <= f64::mul_add(beds[j], 255.0, f64::from(b)) + 1.000_001
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pressure_equalization_flattens_connected_surface() {
        let materials = test_materials();
        let stone = materials.id_of("stone").expect("stone");
        let water = materials.id_of("water").expect("water");
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        for x in 0..=1 {
            let _ = world.set_voxel(WorldPos { x, y: -1, z: 0 }, Voxel::solid(stone));
        }
        let _ = world.set_voxel(
            WorldPos { x: 0, y: 0, z: 0 },
            Voxel::VACUUM.with_fluid(water, 255),
        );
        let _ = world.set_voxel(WorldPos { x: 1, y: 0, z: 0 }, Voxel::VACUUM);

        let stats = step_fluid(
            &mut world,
            &[coord],
            &materials,
            FluidStepConfig::default(),
            4,
        );
        assert_eq!(stats.downward_moves, 0);
        assert!(stats.lateral_equalizations > 0);
        assert!(stats.pressure_equalizations >= 1);
        let a = world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).fluid_level;
        let b = world.get_voxel(WorldPos { x: 1, y: 0, z: 0 }).fluid_level;
        assert!((i16::from(a) - i16::from(b)).abs() <= 1);
    }

    proptest! {
        #[test]
        fn sealed_fluid_pair_conserves_total_volume(left in any::<u8>(), right in any::<u8>()) {
            let materials = test_materials();
            let stone = materials.id_of("stone").expect("stone");
            let water = materials.id_of("water").expect("water");
            let mut world = VoxelWorld::new();
            let coord = ChunkCoord { x: 0, y: 0, z: 0 };
            for x in [-1_i64, 0, 1, 2] {
                let _ = world.set_voxel(WorldPos { x, y: -1, z: 0 }, Voxel::solid(stone));
            }
            for wall in [
                WorldPos { x: -1, y: 0, z: 0 },
                WorldPos { x: 2, y: 0, z: 0 },
                WorldPos { x: 0, y: 0, z: -1 },
                WorldPos { x: 0, y: 0, z: 1 },
                WorldPos { x: 1, y: 0, z: -1 },
                WorldPos { x: 1, y: 0, z: 1 },
            ] {
                let _ = world.set_voxel(wall, Voxel::solid(stone));
            }
            let _ = world.set_voxel(
                WorldPos { x: 0, y: 0, z: 0 },
                if left > 0 { Voxel::VACUUM.with_fluid(water, left) } else { Voxel::VACUUM },
            );
            let _ = world.set_voxel(
                WorldPos { x: 1, y: 0, z: 0 },
                if right > 0 { Voxel::VACUUM.with_fluid(water, right) } else { Voxel::VACUUM },
            );

            let total_before = u16::from(left) + u16::from(right);
            let _ = step_fluid(&mut world, &[coord], &materials, FluidStepConfig::default(), 4);
            let total_after = u16::from(world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).fluid_level)
                + u16::from(world.get_voxel(WorldPos { x: 1, y: 0, z: 0 }).fluid_level);
            prop_assert_eq!(total_after, total_before);
        }
    }
}
