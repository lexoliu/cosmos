//! Pressure-adjusted Clausius-Clapeyron lookup tables and mass- & enthalpy-conserving
//! solid-liquid-gas phase change.

use rayon::prelude::*;
use rustc_hash::FxHashSet;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::material::{MaterialDef, MaterialRegistry, Phase};
use cosmos_core::voxel::{
    MAX_ENCODABLE_PRESSURE_PASCAL, MAX_ENCODABLE_TEMPERATURE_KELVIN, MaterialId,
    STANDARD_ATMOSPHERE_PASCAL, Voxel,
};
use cosmos_voxel::VoxelWorld;

use crate::active::checkerboard_groups_from_slice;
use crate::thermal::{
    ThermalState, VoxelPhase, effective_voxel_phase, exact_kelvin, voxel_exact_temperature_k,
    voxel_mass_kg,
};

/// Universal molar gas constant `R` in J/(mol·K).
pub const MOLAR_GAS_CONSTANT: f64 = 8.314_462_618;

/// Minimum pressure floor (Pa) for Clausius-Clapeyron logarithmic lookup.
pub const MIN_CC_PRESSURE_PA: f64 = 1.0;

/// Maximum pressure ceiling (Pa) for Clausius-Clapeyron logarithmic lookup (`2^20 Pa ≈ 1.05 MPa`).
pub const MAX_CC_PRESSURE_PA: f64 = 1_048_576.0;

/// Number of log2-pressure knots stored per material in [`ClausiusClapeyronTable`].
const CC_LUT_KNOTS: usize = 129;

const CC_LUT_SEGMENTS_F64: f64 = 128.0;
const LOG2_P_MIN: f64 = 0.0; // log2(1.0 Pa)
const LOG2_P_MAX: f64 = 20.0; // log2(1_048_576.0 Pa)

/// Compact per-material Clausius-Clapeyron boiling-point lookup table.
///
/// Precomputed at startup from `MaterialRegistry`:
/// ```text
/// ln(P / P0) = -(latent_heat_vaporisation * molar_mass / R) * (1 / T_boil - 1 / T_boil_ref)
/// ```
/// Stores `1 / T_boil(P)` at 129 knots uniformly spaced in `log2(P)` across
/// `[1 Pa, 1 048 576 Pa]`. Because `1 / T_boil` is affine in `log2(P)`, linear
/// interpolation between knots reproduces exact Clausius-Clapeyron to `< 1e-5 K`.
#[derive(Debug, Clone)]
pub struct ClausiusClapeyronTable {
    entries: Vec<MaterialBoilingCurve>,
}

#[derive(Debug, Clone)]
struct MaterialBoilingCurve {
    max_boiling_k: f32,
    melting_floor_k: f64,
    inv_t_knots: [f64; CC_LUT_KNOTS],
}

impl ClausiusClapeyronTable {
    /// Precomputes pressure-adjusted boiling curves for every material in `materials`.
    #[must_use]
    pub fn from_materials(materials: &MaterialRegistry) -> Self {
        let mut entries = Vec::with_capacity(materials.len());
        for raw_id in 0..materials.len() {
            let id = MaterialId::try_from(raw_id).unwrap_or(MaterialId::MAX);
            let def = &materials[id];
            let t_ref = f64::from(def.boiling_point);
            let t_melt = f64::from(def.melting_point.max(0.0));
            let l_vap = f64::from(def.latent_heat_vaporization.max(0.0));
            let molar_mass = f64::from(def.molar_mass.max(0.0));
            let delta_h_mol = l_vap * molar_mass;

            let mut inv_t_knots = [0.0f64; CC_LUT_KNOTS];
            let has_boiling = t_ref > 0.0;

            if has_boiling {
                for (i, slot) in inv_t_knots.iter_mut().enumerate() {
                    let knot_index = f64::from(u32::try_from(i).unwrap_or(u32::MAX));
                    let frac = knot_index / CC_LUT_SEGMENTS_F64;
                    let log2_p = frac.mul_add(LOG2_P_MAX - LOG2_P_MIN, LOG2_P_MIN);
                    let p_pa = log2_p.exp2();
                    let t_boil = exact_clausius_clapeyron_k(t_ref, t_melt, delta_h_mol, p_pa);
                    *slot = 1.0 / t_boil;
                }
            }

            entries.push(MaterialBoilingCurve {
                // The curve is monotone in pressure. Its last knot bounds
                // condensation at every pressure representable by the table.
                max_boiling_k: if has_boiling {
                    f64_to_f32(inv_t_knots[CC_LUT_KNOTS - 1].recip())
                } else {
                    0.0
                },
                melting_floor_k: t_melt.max(1.0),
                inv_t_knots,
            });
        }
        Self { entries }
    }

    /// Evaluates the pressure-adjusted boiling point (K) for `material` at `pressure_pa`.
    ///
    /// Returns `0.0` if the material defines no boiling transition.
    #[must_use]
    pub fn boiling_point_k(&self, material: MaterialId, pressure_pa: f32) -> f32 {
        let Some(curve) = self.entries.get(usize::from(material)) else {
            return 0.0;
        };
        if curve.max_boiling_k == 0.0 {
            return 0.0;
        }
        let p = f64::from(pressure_pa).clamp(MIN_CC_PRESSURE_PA, MAX_CC_PRESSURE_PA);
        let log2_p = p.log2().clamp(LOG2_P_MIN, LOG2_P_MAX);
        let scaled = (log2_p - LOG2_P_MIN) / (LOG2_P_MAX - LOG2_P_MIN) * CC_LUT_SEGMENTS_F64;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let idx =
            (scaled.floor().clamp(0.0, CC_LUT_SEGMENTS_F64 - 1.0) as usize).min(CC_LUT_KNOTS - 2);
        let frac = scaled - f64::from(u32::try_from(idx).unwrap_or(0));

        let inv_t = curve.inv_t_knots[idx].mul_add(1.0 - frac, curve.inv_t_knots[idx + 1] * frac);
        let t_k = if inv_t > 1e-9 {
            (1.0 / inv_t).clamp(
                curve.melting_floor_k,
                f64::from(MAX_ENCODABLE_TEMPERATURE_KELVIN),
            )
        } else {
            f64::from(MAX_ENCODABLE_TEMPERATURE_KELVIN)
        };
        f64_to_f32(t_k)
    }
}

/// Exact molar Clausius-Clapeyron boiling point (K) at pressure `pressure_pa`.
#[must_use]
pub fn exact_clausius_clapeyron_k(
    t_boil_ref_k: f64,
    t_melt_floor_k: f64,
    delta_h_vap_j_per_mol: f64,
    pressure_pa: f64,
) -> f64 {
    if t_boil_ref_k <= 0.0 {
        return 0.0;
    }
    let floor_k = t_melt_floor_k.max(1.0);
    let ceil_k = f64::from(MAX_ENCODABLE_TEMPERATURE_KELVIN);
    if delta_h_vap_j_per_mol <= 0.0 {
        return t_boil_ref_k.clamp(floor_k, ceil_k);
    }
    let p = pressure_pa.clamp(MIN_CC_PRESSURE_PA, MAX_CC_PRESSURE_PA);
    let ln_ratio = (p / f64::from(STANDARD_ATMOSPHERE_PASCAL)).ln();
    let inv_t =
        (-(MOLAR_GAS_CONSTANT / delta_h_vap_j_per_mol)).mul_add(ln_ratio, 1.0 / t_boil_ref_k);
    if inv_t <= 1.0 / ceil_k {
        ceil_k
    } else {
        (1.0 / inv_t).clamp(floor_k, ceil_k)
    }
}

/// Statistics returned by a phase-change pass.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PhaseChangeStats {
    /// Total voxels whose phase, temperature, or latent heat accumulator changed.
    pub changed_voxels: usize,
    /// Solid-to-liquid melting transitions completed.
    pub melted_voxels: usize,
    /// Liquid-to-solid freezing transitions completed.
    pub frozen_voxels: usize,
    /// Liquid-to-gas boiling transitions completed.
    pub boiled_voxels: usize,
    /// Gas-to-liquid condensation transitions completed.
    pub condensed_voxels: usize,
    /// Chunks whose state changed during this phase-change pass.
    pub changed_chunks: FxHashSet<ChunkCoord>,
}

/// Stateless phase-change entrypoint preserving compatibility with callers that
/// do not hold a persistent [`ThermalState`] or [`ClausiusClapeyronTable`].
pub fn step_phase_change(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
) -> PhaseChangeStats {
    let mut state = ThermalState::new();
    let cc_table = ClausiusClapeyronTable::from_materials(materials);
    step_phase_change_with_state(world, &mut state, active, materials, &cc_table)
}

/// Executes enthalpy- and mass-conserving phase transitions across `active` chunks
/// in deterministic 8-colour checkerboard Morton order.
pub fn step_phase_change_with_state(
    world: &mut VoxelWorld,
    state: &mut ThermalState,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
    cc_table: &ClausiusClapeyronTable,
) -> PhaseChangeStats {
    state.melted.clear();
    if active.is_empty() {
        return PhaseChangeStats::default();
    }

    let mut report = PhaseChangeStats::default();
    let groups = checkerboard_groups_from_slice(active);

    for group in &groups {
        if group.is_empty() {
            continue;
        }

        // Parallel candidate scan across non-adjacent chunks of this checkerboard colour,
        // preserving exact Morton chunk order.
        let candidates: Vec<(ChunkCoord, Vec<LocalPos>)> = group
            .par_iter()
            .map(|&coord| {
                let positions = scan_phase_candidates(world, state, coord, materials, cc_table);
                (coord, positions)
            })
            .collect();

        for (coord, positions) in candidates {
            for local in positions {
                let world_pos = coord.to_world_pos(local);
                apply_voxel_phase_change(
                    world,
                    state,
                    world_pos,
                    coord,
                    local,
                    materials,
                    cc_table,
                    &mut report,
                );
            }
        }
    }

    report
}

fn scan_phase_candidates(
    world: &VoxelWorld,
    state: &ThermalState,
    coord: ChunkCoord,
    materials: &MaterialRegistry,
    cc_table: &ClausiusClapeyronTable,
) -> Vec<LocalPos> {
    let Some(chunk) = world.get_chunk(coord) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let remainders = state.remainders(coord);
    for index in 0..CHUNK_VOLUME {
        let local = LocalPos::from_index(index);
        let voxel = chunk.get(local);
        let (phase, species) = effective_voxel_phase(&voxel, state, coord, local, materials);
        if phase == VoxelPhase::Vacuum || species == 0 {
            continue;
        }
        let Some(def) = materials.get(species) else {
            continue;
        };
        let latent = f64::from(chunk.latent_heat_j(local));
        if latent.abs() > 1e-12 {
            out.push(local);
            continue;
        }
        let t_melt = f64::from(def.melting_point);
        if phase == VoxelPhase::Solid && t_melt <= 0.0 {
            continue;
        }
        let mass = state.mass_in_phase(phase, def, voxel.fluid_level, coord, local);
        let t_k = exact_kelvin(
            voxel.temperature_kelvin(),
            remainders.map_or(0.0, |energy| energy[index]),
            mass * f64::from(def.specific_heat),
        );
        let needs_check = match phase {
            VoxelPhase::Vacuum => false,
            VoxelPhase::Solid => t_k > t_melt,
            VoxelPhase::Liquid => {
                if t_melt > 0.0 && t_k < t_melt {
                    true
                } else {
                    let world_pos = coord.to_world_pos(local);
                    let p_pa = effective_local_pressure_pa(world, world_pos, &voxel);
                    let t_boil = f64::from(cc_table.boiling_point_k(species, p_pa));
                    t_boil > 0.0 && t_k > t_boil
                }
            }
            VoxelPhase::Gas => {
                // Allow one rounding step for interpolation near the upper knot.
                if cc_table
                    .entries
                    .get(usize::from(species))
                    .is_none_or(|curve| t_k >= f64::from(curve.max_boiling_k.next_up()))
                {
                    continue;
                }
                let world_pos = coord.to_world_pos(local);
                let p_pa = effective_local_pressure_pa(world, world_pos, &voxel);
                let t_boil = f64::from(cc_table.boiling_point_k(species, p_pa));
                t_boil > 0.0 && t_k < t_boil
            }
        };
        if needs_check {
            out.push(local);
        }
    }
    out
}

struct VoxelPhaseContext<'a> {
    world_pos: WorldPos,
    coord: ChunkCoord,
    local: LocalPos,
    species: MaterialId,
    def: &'a MaterialDef,
    mass: f64,
    cap: f64,
    t_exact: f64,
    latent: f64,
    t_melt: f64,
    t_boil: f64,
    l_fus: f64,
    l_vap: f64,
    molar_mass: f64,
}

#[allow(clippy::too_many_arguments)]
fn apply_voxel_phase_change(
    world: &mut VoxelWorld,
    state: &mut ThermalState,
    world_pos: WorldPos,
    coord: ChunkCoord,
    local: LocalPos,
    materials: &MaterialRegistry,
    cc_table: &ClausiusClapeyronTable,
    report: &mut PhaseChangeStats,
) {
    // Allow up to 2 chained phase transitions in a single tick (e.g. Solid -> Liquid -> Gas).
    for _ in 0..2 {
        let mut voxel = world.get_voxel(world_pos);
        let (phase, species) = effective_voxel_phase(&voxel, state, coord, local, materials);
        if phase == VoxelPhase::Vacuum || species == 0 {
            break;
        }
        let Some(def) = materials.get(species) else {
            break;
        };
        let mass = state.mass_in_phase(phase, def, voxel.fluid_level, coord, local);
        let cap = mass * f64::from(def.specific_heat);
        if mass <= 0.0 || cap <= 0.0 {
            break;
        }

        let p_local = effective_local_pressure_pa(world, world_pos, &voxel);
        let ctx = VoxelPhaseContext {
            world_pos,
            coord,
            local,
            species,
            def,
            mass,
            cap,
            t_exact: state.temperature_with_capacity(&voxel, coord, local, cap),
            latent: read_chunk_latent_heat_j(world, coord, local),
            t_melt: f64::from(def.melting_point),
            t_boil: f64::from(cc_table.boiling_point_k(species, p_local)),
            l_fus: f64::from(def.latent_heat_fusion.max(0.0)),
            l_vap: f64::from(def.latent_heat_vaporization.max(0.0)),
            molar_mass: f64::from(def.molar_mass.max(1e-6)),
        };

        let should_continue = match phase {
            VoxelPhase::Vacuum => false,
            VoxelPhase::Solid => step_solid_phase(world, state, &mut voxel, &ctx, report),
            VoxelPhase::Liquid => step_liquid_phase(world, state, &mut voxel, &ctx, report),
            VoxelPhase::Gas => step_gas_phase(world, state, &mut voxel, &ctx, report),
        };
        if !should_continue {
            break;
        }
    }
}

fn step_solid_phase(
    world: &mut VoxelWorld,
    state: &mut ThermalState,
    voxel: &mut Voxel,
    ctx: &VoxelPhaseContext<'_>,
    report: &mut PhaseChangeStats,
) -> bool {
    if ctx.t_melt <= 0.0 || (ctx.t_exact <= ctx.t_melt && ctx.latent <= 0.0) {
        return false;
    }
    let new_latent = (ctx.t_exact - ctx.t_melt).mul_add(ctx.cap, ctx.latent);
    let required = ctx.mass * ctx.l_fus;
    if new_latent <= 0.0 {
        let t_new = (ctx.t_melt + new_latent / ctx.cap).max(0.0);
        clear_chunk_latent_heat_j(world, ctx.coord, ctx.local);
        write_exact_temperature(voxel, state, ctx.coord, ctx.local, t_new, ctx.cap);
        let _ = world.set_voxel(ctx.world_pos, *voxel);
        report.changed_voxels += 1;
        report.changed_chunks.insert(ctx.coord);
        return false;
    }
    if new_latent < required {
        write_chunk_latent_heat_j(world, ctx.coord, ctx.local, new_latent);
        write_exact_temperature(voxel, state, ctx.coord, ctx.local, ctx.t_melt, ctx.cap);
        let _ = world.set_voxel(ctx.world_pos, *voxel);
        report.changed_voxels += 1;
        report.changed_chunks.insert(ctx.coord);
        return false;
    }

    // Complete Solid -> Liquid melting transition, conserving mass and enthalpy.
    state.melted.push((ctx.world_pos, *voxel));
    let rem_e = new_latent - required;
    let t_new = (ctx.t_melt + rem_e / ctx.cap).max(0.0);
    voxel.material = 0;
    voxel.fluid_type = ctx.species;
    voxel.fluid_level = u8::MAX;
    state.set_vapor(ctx.coord, ctx.local, false);
    state.set_condensed_liquid(
        ctx.coord,
        ctx.local,
        matches!(ctx.def.phase_at_293k, Phase::Gas | Phase::Plasma),
    );
    clear_chunk_latent_heat_j(world, ctx.coord, ctx.local);
    state.set_mass_remainder_kg(ctx.coord, ctx.local, 0.0);
    write_exact_temperature(voxel, state, ctx.coord, ctx.local, t_new, ctx.cap);
    let _ = world.set_voxel(ctx.world_pos, *voxel);
    state.invalidate_chunk(ctx.coord);
    report.changed_voxels += 1;
    report.melted_voxels += 1;
    report.changed_chunks.insert(ctx.coord);
    true
}

fn step_liquid_phase(
    world: &mut VoxelWorld,
    state: &mut ThermalState,
    voxel: &mut Voxel,
    ctx: &VoxelPhaseContext<'_>,
    report: &mut PhaseChangeStats,
) -> bool {
    if ctx.t_melt > 0.0 && (ctx.t_exact < ctx.t_melt || ctx.latent < 0.0) {
        return step_liquid_freezing(world, state, voxel, ctx, report);
    }
    if ctx.t_boil > 0.0 && (ctx.t_exact > ctx.t_boil || ctx.latent > 0.0) {
        return step_liquid_boiling(world, state, voxel, ctx, report);
    }
    false
}

fn step_liquid_freezing(
    world: &mut VoxelWorld,
    state: &mut ThermalState,
    voxel: &mut Voxel,
    ctx: &VoxelPhaseContext<'_>,
    report: &mut PhaseChangeStats,
) -> bool {
    let new_latent = (ctx.t_exact - ctx.t_melt).mul_add(ctx.cap, ctx.latent);
    let required = ctx.mass * ctx.l_fus;
    if new_latent >= 0.0 {
        let t_new = (ctx.t_melt + new_latent / ctx.cap).max(0.0);
        clear_chunk_latent_heat_j(world, ctx.coord, ctx.local);
        write_exact_temperature(voxel, state, ctx.coord, ctx.local, t_new, ctx.cap);
        let _ = world.set_voxel(ctx.world_pos, *voxel);
        report.changed_voxels += 1;
        report.changed_chunks.insert(ctx.coord);
        return true;
    }
    if new_latent > -required {
        write_chunk_latent_heat_j(world, ctx.coord, ctx.local, new_latent);
        write_exact_temperature(voxel, state, ctx.coord, ctx.local, ctx.t_melt, ctx.cap);
        let _ = world.set_voxel(ctx.world_pos, *voxel);
        report.changed_voxels += 1;
        report.changed_chunks.insert(ctx.coord);
        return false;
    }

    // Only solidify into a full solid block when cell mass matches solid density
    // (partial cells hold at freezing slush without creating mass out of vacuum).
    let solid_mass = f64::from(ctx.def.density);
    if (ctx.mass - solid_mass).abs() <= 1e-3 * solid_mass.max(1.0) {
        let rem_e = new_latent + required;
        let t_new = (ctx.t_melt + rem_e / ctx.cap).max(0.0);
        voxel.material = ctx.species;
        voxel.fluid_type = 0;
        voxel.fluid_level = 0;
        state.set_vapor(ctx.coord, ctx.local, false);
        state.set_condensed_liquid(ctx.coord, ctx.local, false);
        clear_chunk_latent_heat_j(world, ctx.coord, ctx.local);
        state.set_mass_remainder_kg(ctx.coord, ctx.local, 0.0);
        write_exact_temperature(voxel, state, ctx.coord, ctx.local, t_new, ctx.cap);
        let _ = world.set_voxel(ctx.world_pos, *voxel);
        state.invalidate_chunk(ctx.coord);
        report.frozen_voxels += 1;
    } else {
        write_chunk_latent_heat_j(world, ctx.coord, ctx.local, new_latent);
        write_exact_temperature(voxel, state, ctx.coord, ctx.local, ctx.t_melt, ctx.cap);
        let _ = world.set_voxel(ctx.world_pos, *voxel);
    }
    report.changed_voxels += 1;
    report.changed_chunks.insert(ctx.coord);
    false
}

fn step_liquid_boiling(
    world: &mut VoxelWorld,
    state: &mut ThermalState,
    voxel: &mut Voxel,
    ctx: &VoxelPhaseContext<'_>,
    report: &mut PhaseChangeStats,
) -> bool {
    let new_latent = (ctx.t_exact - ctx.t_boil).mul_add(ctx.cap, ctx.latent);
    let required = ctx.mass * ctx.l_vap;
    if new_latent <= 0.0 {
        let t_new = (ctx.t_boil + new_latent / ctx.cap).max(0.0);
        clear_chunk_latent_heat_j(world, ctx.coord, ctx.local);
        write_exact_temperature(voxel, state, ctx.coord, ctx.local, t_new, ctx.cap);
        let _ = world.set_voxel(ctx.world_pos, *voxel);
        report.changed_voxels += 1;
        report.changed_chunks.insert(ctx.coord);
        return true;
    }
    if new_latent < required {
        write_chunk_latent_heat_j(world, ctx.coord, ctx.local, new_latent);
        write_exact_temperature(voxel, state, ctx.coord, ctx.local, ctx.t_boil, ctx.cap);
        let _ = world.set_voxel(ctx.world_pos, *voxel);
        report.changed_voxels += 1;
        report.changed_chunks.insert(ctx.coord);
        return false;
    }

    // Complete Liquid -> Gas boiling transition, conserving mass and enthalpy.
    let rem_e = new_latent - required;
    let t_new = (ctx.t_boil + rem_e / ctx.cap).max(0.0);
    let density = f64::from(ctx.def.density).max(1e-6);
    let gas_level = f64_to_u8_clamped(((ctx.mass / density) * 128.0).round(), 1, u8::MAX);
    let encoded_mass = density * (f64::from(gas_level) / 128.0);
    let mass_rem = ctx.mass - encoded_mass;
    let p_ideal = ((ctx.mass / ctx.molar_mass) * MOLAR_GAS_CONSTANT * t_new)
        .clamp(0.0, f64::from(MAX_ENCODABLE_PRESSURE_PASCAL));

    voxel.material = 0;
    voxel.fluid_type = ctx.species;
    voxel.fluid_level = gas_level;
    voxel.set_pressure_pascal(f64_to_f32(p_ideal));

    state.set_vapor(
        ctx.coord,
        ctx.local,
        !matches!(ctx.def.phase_at_293k, Phase::Gas | Phase::Plasma),
    );
    state.set_condensed_liquid(ctx.coord, ctx.local, false);
    state.set_mass_remainder_kg(ctx.coord, ctx.local, mass_rem);
    clear_chunk_latent_heat_j(world, ctx.coord, ctx.local);
    write_exact_temperature(voxel, state, ctx.coord, ctx.local, t_new, ctx.cap);
    let _ = world.set_voxel(ctx.world_pos, *voxel);
    state.invalidate_chunk(ctx.coord);
    report.changed_voxels += 1;
    report.boiled_voxels += 1;
    report.changed_chunks.insert(ctx.coord);
    false
}

fn step_gas_phase(
    world: &mut VoxelWorld,
    state: &mut ThermalState,
    voxel: &mut Voxel,
    ctx: &VoxelPhaseContext<'_>,
    report: &mut PhaseChangeStats,
) -> bool {
    if ctx.t_boil <= 0.0 || (ctx.t_exact >= ctx.t_boil && ctx.latent >= 0.0) {
        return false;
    }
    let new_latent = (ctx.t_exact - ctx.t_boil).mul_add(ctx.cap, ctx.latent);
    let required = ctx.mass * ctx.l_vap;
    if new_latent >= 0.0 {
        let t_new = (ctx.t_boil + new_latent / ctx.cap).max(0.0);
        clear_chunk_latent_heat_j(world, ctx.coord, ctx.local);
        write_exact_temperature(voxel, state, ctx.coord, ctx.local, t_new, ctx.cap);
        let _ = world.set_voxel(ctx.world_pos, *voxel);
        report.changed_voxels += 1;
        report.changed_chunks.insert(ctx.coord);
        return false;
    }
    if new_latent > -required {
        write_chunk_latent_heat_j(world, ctx.coord, ctx.local, new_latent);
        write_exact_temperature(voxel, state, ctx.coord, ctx.local, ctx.t_boil, ctx.cap);
        let _ = world.set_voxel(ctx.world_pos, *voxel);
        report.changed_voxels += 1;
        report.changed_chunks.insert(ctx.coord);
        return false;
    }

    // Complete Gas -> Liquid condensation transition, conserving mass and enthalpy.
    let rem_e = new_latent + required;
    let t_new = (ctx.t_boil + rem_e / ctx.cap).max(0.0);
    let density = f64::from(ctx.def.density).max(1e-6);
    let liq_level = f64_to_u8_clamped(((ctx.mass / density) * 255.0).round(), 1, u8::MAX);
    let encoded_mass = density * (f64::from(liq_level) / 255.0);
    let mass_rem = ctx.mass - encoded_mass;

    voxel.material = 0;
    voxel.fluid_type = ctx.species;
    voxel.fluid_level = liq_level;

    state.set_vapor(ctx.coord, ctx.local, false);
    state.set_condensed_liquid(
        ctx.coord,
        ctx.local,
        matches!(ctx.def.phase_at_293k, Phase::Gas | Phase::Plasma),
    );
    state.set_mass_remainder_kg(ctx.coord, ctx.local, mass_rem);
    clear_chunk_latent_heat_j(world, ctx.coord, ctx.local);
    write_exact_temperature(voxel, state, ctx.coord, ctx.local, t_new, ctx.cap);
    let _ = world.set_voxel(ctx.world_pos, *voxel);
    state.invalidate_chunk(ctx.coord);
    report.changed_voxels += 1;
    report.condensed_voxels += 1;
    report.changed_chunks.insert(ctx.coord);
    true
}

/// Melts a solid voxel into a potentially lower-density liquid with neighbour overflow.
///
/// Overflows excess liquid volume (`ρ_solid > ρ_liquid`) into adjacent open cells in
/// deterministic `Direction::all()` order while conserving total mass and enthalpy.
/// Returns the total mass (kg) placed into `world_pos` and its adjacent overflow cells.
pub fn melt_solid_with_overflow(
    world: &mut VoxelWorld,
    state: &mut ThermalState,
    world_pos: WorldPos,
    liquid_id: MaterialId,
    target_temp_k: f64,
    materials: &MaterialRegistry,
) -> f64 {
    let solid_voxel = world.get_voxel(world_pos);
    if solid_voxel.material == 0 {
        return 0.0;
    }
    let Some(solid_def) = materials.get(solid_voxel.material) else {
        return 0.0;
    };
    let Some(liquid_def) = materials.get(liquid_id) else {
        return 0.0;
    };
    let total_mass = f64::from(solid_def.density);
    let liq_density = f64::from(liquid_def.density).max(1e-6);
    let liq_cp = f64::from(liquid_def.specific_heat);

    let (coord, local) = world_pos.to_chunk_and_local();
    let self_mass = total_mass.min(liq_density);
    let self_level = f64_to_u8_clamped(((self_mass / liq_density) * 255.0).floor(), 1, u8::MAX);
    let self_encoded = liq_density * (f64::from(self_level) / 255.0);
    let mut excess_mass = (total_mass - self_encoded).max(0.0);

    let mut center_voxel = solid_voxel;
    center_voxel.material = 0;
    center_voxel.fluid_type = liquid_id;
    center_voxel.fluid_level = self_level;
    state.set_vapor(coord, local, false);
    state.set_condensed_liquid(
        coord,
        local,
        matches!(liquid_def.phase_at_293k, Phase::Gas | Phase::Plasma),
    );
    clear_chunk_latent_heat_j(world, coord, local);

    let overflow_placed = distribute_liquid_overflow(
        world,
        state,
        world_pos,
        liquid_id,
        liq_density,
        liq_cp,
        target_temp_k,
        &mut excess_mass,
        materials,
    );

    // Any remaining sub-quantum or confined mass stays accounted on the origin voxel.
    state.set_mass_remainder_kg(coord, local, excess_mass);
    let final_center_mass = self_encoded + excess_mass;
    write_exact_temperature(
        &mut center_voxel,
        state,
        coord,
        local,
        target_temp_k,
        final_center_mass * liq_cp,
    );
    let _ = world.set_voxel(world_pos, center_voxel);
    state.invalidate_chunk(coord);

    self_encoded + overflow_placed + excess_mass
}

#[allow(clippy::too_many_arguments)]
fn distribute_liquid_overflow(
    world: &mut VoxelWorld,
    state: &mut ThermalState,
    origin: WorldPos,
    liquid_id: MaterialId,
    liq_density: f64,
    liq_cp: f64,
    target_temp_k: f64,
    excess_mass: &mut f64,
    materials: &MaterialRegistry,
) -> f64 {
    let mut placed_mass = 0.0;
    if *excess_mass <= 1e-9 {
        return placed_mass;
    }

    for dir in Direction::all() {
        if *excess_mass <= 1e-9 {
            break;
        }
        let (dx, dy, dz) = dir.offset();
        let n_pos = WorldPos {
            x: origin.x + i64::from(dx),
            y: origin.y + i64::from(dy),
            z: origin.z + i64::from(dz),
        };
        let mut n_voxel = world.get_voxel(n_pos);
        if n_voxel.material != 0 {
            continue;
        }
        let n_fluid = n_voxel.fluid_type;
        if n_fluid != 0 && n_fluid != liquid_id {
            continue;
        }
        let free_levels = u8::MAX.saturating_sub(n_voxel.fluid_level);
        if free_levels == 0 {
            continue;
        }
        let free_mass = liq_density * (f64::from(free_levels) / 255.0);
        let add_mass = (*excess_mass).min(free_mass);
        let add_levels =
            f64_to_u8_clamped(((add_mass / liq_density) * 255.0).floor(), 0, free_levels);
        if add_levels == 0 {
            continue;
        }
        let actual_added = liq_density * (f64::from(add_levels) / 255.0);
        let (n_coord, n_local) = n_pos.to_chunk_and_local();
        let prev_mass = if n_fluid == liquid_id {
            voxel_mass_kg(&n_voxel, state, n_coord, n_local, materials)
        } else {
            0.0
        };
        let prev_t = if prev_mass > 0.0 {
            voxel_exact_temperature_k(&n_voxel, state, n_coord, n_local, materials)
        } else {
            target_temp_k
        };
        let mixed_mass = prev_mass + actual_added;
        let mixed_t = if mixed_mass > 0.0 {
            prev_mass.mul_add(prev_t, actual_added * target_temp_k) / mixed_mass
        } else {
            target_temp_k
        };

        n_voxel.fluid_type = liquid_id;
        n_voxel.fluid_level = n_voxel.fluid_level.saturating_add(add_levels);
        write_exact_temperature(
            &mut n_voxel,
            state,
            n_coord,
            n_local,
            mixed_t,
            mixed_mass * liq_cp,
        );
        let _ = world.set_voxel(n_pos, n_voxel);
        state.invalidate_chunk(n_coord);

        *excess_mass = (*excess_mass - actual_added).max(0.0);
        placed_mass += actual_added;
    }

    placed_mass
}

fn write_exact_temperature(
    voxel: &mut Voxel,
    state: &mut ThermalState,
    coord: ChunkCoord,
    local: LocalPos,
    exact_k: f64,
    heat_capacity_j_per_k: f64,
) {
    let clamped = exact_k.clamp(0.0, f64::from(MAX_ENCODABLE_TEMPERATURE_KELVIN));
    voxel.set_temperature_kelvin(f64_to_f32(clamped));
    let quantized_k = f64::from(voxel.temperature_kelvin());
    let residual_j = (clamped - quantized_k) * heat_capacity_j_per_k;
    state.set_sub_kelvin_energy_j(coord, local, residual_j);
}

fn effective_local_pressure_pa(world: &VoxelWorld, world_pos: WorldPos, voxel: &Voxel) -> f32 {
    let own = voxel.pressure_pascal();
    if own > 0.0 {
        return own;
    }
    // Check adjacent cells for ambient gas pressure pressing on a liquid surface.
    let mut max_neighbor_pa = 0.0f32;
    for dir in Direction::all() {
        let (dx, dy, dz) = dir.offset();
        let n_pos = WorldPos {
            x: world_pos.x + i64::from(dx),
            y: world_pos.y + i64::from(dy),
            z: world_pos.z + i64::from(dz),
        };
        let n_pa = world.get_voxel(n_pos).pressure_pascal();
        if n_pa > max_neighbor_pa {
            max_neighbor_pa = n_pa;
        }
    }
    if max_neighbor_pa > 0.0 {
        max_neighbor_pa
    } else {
        f64_to_f32(MIN_CC_PRESSURE_PA)
    }
}

fn read_chunk_latent_heat_j(world: &VoxelWorld, coord: ChunkCoord, local: LocalPos) -> f64 {
    world
        .get_chunk(coord)
        .map_or(0.0, |chunk| f64::from(chunk.latent_heat_j(local)))
}

fn write_chunk_latent_heat_j(
    world: &mut VoxelWorld,
    coord: ChunkCoord,
    local: LocalPos,
    joules: f64,
) {
    if joules.abs() <= 1e-12 || !joules.is_finite() {
        clear_chunk_latent_heat_j(world, coord, local);
        return;
    }
    let val = f64_to_f32(joules);
    if !val.is_finite() || val == 0.0 {
        clear_chunk_latent_heat_j(world, coord, local);
        return;
    }
    let _ = world.with_chunk_mut(coord, |chunk| {
        chunk.set_latent_heat_j(local, val);
    });
}

fn clear_chunk_latent_heat_j(world: &mut VoxelWorld, coord: ChunkCoord, local: LocalPos) {
    if world
        .get_chunk(coord)
        .is_some_and(|chunk| chunk.latent_heat_j(local) != 0.0)
    {
        let _ = world.with_chunk_mut(coord, |chunk| {
            chunk.clear_latent_heat_j(local);
        });
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn f64_to_u8_clamped(value: f64, min: u8, max: u8) -> u8 {
    value.clamp(f64::from(min), f64::from(max)) as u8
}

#[allow(clippy::cast_possible_truncation)]
const fn f64_to_f32(value: f64) -> f32 {
    value as f32
}
