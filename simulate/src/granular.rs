//! Two-stage deterministic radial granular solver.
//!
//! - **Stage A (parallel)**: each active chunk independently proposes inward radial
//!   falls (`-r_hat`) or diagonal radial-tangent slides exceeding the material's
//!   angle of repose (`MaterialDef.slide_angle` in SI radians), tie-breaking diagonals
//!   with `chunk_rng(world_seed, coord, tick, SimSalt::GranularSlide)`.
//! - **Stage B (sequential deterministic merge)**: all proposals across all chunks
//!   are sorted strictly by `(radial_altitude_band_ascending, MortonCode(from), MortonCode(to))`
//!   so inner radial shells settle first (generalising bottom-to-top traversal to
//!   spherical planets) and destination conflicts resolve identically regardless of
//!   input chunk order or rayon thread count.

use rayon::prelude::*;
use rustc_hash::FxHashSet;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::sim::{SimSalt, chunk_rng, rand_core::Rng};
use cosmos_core::voxel::{VACUUM_MATERIAL_ID, Voxel};
use cosmos_voxel::VoxelWorld;

use crate::active::{ActiveChunks, SimKind, world_pos_morton_code};
use crate::fluid::{RADIAL_SHELL_HALF_WIDTH_M, local_gravity_m_s2, radial_altitude_m};
use crate::thermal::{GravityField, MICROGRAVITY_THRESHOLD_M_S2};

/// Configuration for a two-stage granular simulation tick.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct GranularStepConfig {
    /// Gravitational field defining radial inward direction and microgravity cutoff.
    pub gravity: GravityField,
    /// World seed for deterministic `SimSalt::GranularSlide` RNG.
    pub world_seed: u64,
    /// Authoritative simulation tick index for deterministic `SimSalt::GranularSlide` RNG.
    pub tick: u64,
}

/// Summary counters returned by [`step_granular`] and [`step_granular_with_config`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GranularStepStats {
    /// Number of direct radial-inward falls applied.
    pub downward_swaps: usize,
    /// Number of diagonal radial-tangent slides applied.
    pub diagonal_swaps: usize,
    /// Number of Stage A proposals rejected due to destination or source conflicts in Stage B.
    pub rejected_conflicts: usize,
}

#[derive(Debug, Clone, Copy)]
struct GranularProposal {
    from: WorldPos,
    to: WorldPos,
    diagonal: bool,
    radial_altitude_band: i64,
}

/// Steps granular solids using default uniform `-Y` gravity and seed `0`.
pub fn step_granular(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
) -> GranularStepStats {
    step_granular_with_config(world, active, materials, GranularStepConfig::default())
}

/// Steps granular solids using the two-stage radial deterministic solver.
pub fn step_granular_with_config(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: GranularStepConfig,
) -> GranularStepStats {
    let mut chunks = ActiveChunks::new();
    for &coord in active {
        chunks.activate(SimKind::Granular, coord);
    }
    step_granular_with_swaps(world, &chunks, materials, config, |_, _| true)
}

/// Commit displacements in deterministic order.
///
/// The owner receives both pre-swap cells. It may reject a destination
/// occupied by a moving body or exchange the cells' auxiliary state.
pub fn step_granular_with_swaps(
    world: &mut VoxelWorld,
    active: &ActiveChunks,
    materials: &MaterialRegistry,
    config: GranularStepConfig,
    mut accept: impl FnMut((WorldPos, Voxel), (WorldPos, Voxel)) -> bool,
) -> GranularStepStats {
    let sorted_coords = active.sorted_morton(SimKind::Granular);
    if sorted_coords.is_empty() || matches!(config.gravity, GravityField::Microgravity) {
        return GranularStepStats::default();
    }

    // Stage A (parallel): each chunk independently proposes moves without mutating world.
    let per_chunk: Vec<Vec<GranularProposal>> = sorted_coords
        .par_iter()
        .map(|&coord| {
            collect_chunk_proposals(
                world,
                coord,
                active.grain_cells(coord).as_deref(),
                materials,
                config,
            )
        })
        .collect();

    let mut proposals: Vec<GranularProposal> = per_chunk.into_iter().flatten().collect();

    // Stage B (sequential deterministic merge): sort strictly by
    // (radial_altitude_band ascending, sign-biased MortonCode(from), sign-biased MortonCode(to)).
    proposals.sort_unstable_by_key(|p| {
        (
            p.radial_altitude_band,
            world_pos_morton_code(p.from),
            world_pos_morton_code(p.to),
        )
    });

    let mut claimed = FxHashSet::default();
    let mut downward_swaps = 0usize;
    let mut diagonal_swaps = 0usize;
    let mut rejected_conflicts = 0usize;

    for proposal in proposals {
        if claimed.contains(&proposal.from) || claimed.contains(&proposal.to) {
            rejected_conflicts += 1;
            continue;
        }

        let from_voxel = world.get_voxel(proposal.from);
        let to_voxel = world.get_voxel(proposal.to);

        if from_voxel.material == VACUUM_MATERIAL_ID
            || !materials
                .get(from_voxel.material)
                .is_some_and(|def| def.granular)
            || !can_fall_into(from_voxel, to_voxel, materials)
            || !accept((proposal.from, from_voxel), (proposal.to, to_voxel))
        {
            rejected_conflicts += 1;
            continue;
        }

        let from_heat = world.latent_heat_j(proposal.from);
        let to_heat = world.latent_heat_j(proposal.to);
        let _ = world.set_voxel(proposal.from, to_voxel);
        let _ = world.set_voxel(proposal.to, from_voxel);
        if from_heat.to_bits() != to_heat.to_bits() {
            world.set_latent_heat_j(proposal.to, from_heat);
            world.set_latent_heat_j(proposal.from, to_heat);
        }
        claimed.extend([proposal.from, proposal.to]);

        if proposal.diagonal {
            diagonal_swaps += 1;
        } else {
            downward_swaps += 1;
        }
    }

    GranularStepStats {
        downward_swaps,
        diagonal_swaps,
        rejected_conflicts,
    }
}

#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn collect_chunk_proposals(
    world: &VoxelWorld,
    coord: ChunkCoord,
    cells: Option<&[LocalPos]>,
    materials: &MaterialRegistry,
    config: GranularStepConfig,
) -> Vec<GranularProposal> {
    let mut proposals = Vec::new();
    let Some(chunk) = world.get_chunk(coord) else {
        return proposals;
    };

    let mut rng = chunk_rng(
        config.world_seed,
        coord,
        config.tick,
        SimSalt::GranularSlide,
    );

    for index in 0..cells.map_or(CHUNK_VOLUME, <[LocalPos]>::len) {
        let local = cells.map_or_else(|| LocalPos::from_index(index), |slice| slice[index]);
        let voxel = chunk.get(local);
        if voxel.material == VACUUM_MATERIAL_ID {
            continue;
        }
        let Some(def) = materials.get(voxel.material) else {
            continue;
        };
        if !def.granular {
            continue;
        }

        let pos = coord.to_world_pos(local);
        let g_local = local_gravity_m_s2(pos, config.gravity);
        if g_local < MICROGRAVITY_THRESHOLD_M_S2 {
            continue;
        }

        let r_self = radial_altitude_m(pos, config.gravity);
        let altitude_band = r_self.floor() as i64;

        // 1. Collect strictly radial-inward cardinal neighbours, choosing the steepest drop first.
        let mut inward_candidates: Vec<(Direction, WorldPos, f64)> = Vec::new();
        let mut primary_down: Option<(Direction, f64)> = None;

        for dir in Direction::all() {
            let n_pos = step_dir(pos, dir);
            let drop = r_self - radial_altitude_m(n_pos, config.gravity);
            if drop > 0.0 {
                let better_primary = match primary_down {
                    None => true,
                    Some((_, best_drop)) => drop > best_drop + 1e-9,
                };
                if better_primary {
                    primary_down = Some((dir, drop));
                }
            }
            if drop > RADIAL_SHELL_HALF_WIDTH_M {
                inward_candidates.push((dir, n_pos, drop));
            }
        }

        inward_candidates.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| world_pos_morton_code(a.1).cmp(&world_pos_morton_code(b.1)))
        });

        let mut fell_inward = false;
        for &(_, target_pos, _) in &inward_candidates {
            // Missing terrain has unknown support. Do not open a hole in
            // the world merely by sliding a grain across the loaded edge.
            if world.get_chunk(target_pos.to_chunk_and_local().0).is_some()
                && can_fall_into(voxel, world.get_voxel(target_pos), materials)
            {
                proposals.push(GranularProposal {
                    from: pos,
                    to: target_pos,
                    diagonal: false,
                    radial_altitude_band: altitude_band,
                });
                fell_inward = true;
                break;
            }
        }
        if fell_inward {
            continue;
        }

        // 2. Diagonal radial-tangent slide when local slope exceeds angle of repose (SI radians).
        let Some((down_dir, _)) = primary_down else {
            continue;
        };
        let repose_rad = def.slide_angle.max(0.0);
        let mut eligible_diagonals: Vec<WorldPos> = Vec::new();

        for tangent_dir in tangent_directions(down_dir) {
            let side_pos = step_dir(pos, tangent_dir);
            let diag_pos = step_dir(side_pos, down_dir);
            let drop_diag = r_self - radial_altitude_m(diag_pos, config.gravity);
            if drop_diag <= 0.0 {
                continue;
            }
            let slope_rad = drop_diag.atan2(1.0) as f32;
            if slope_rad <= repose_rad {
                continue;
            }
            if world.get_chunk(side_pos.to_chunk_and_local().0).is_some()
                && world.get_chunk(diag_pos.to_chunk_and_local().0).is_some()
                && can_fall_into(voxel, world.get_voxel(side_pos), materials)
                && can_fall_into(voxel, world.get_voxel(diag_pos), materials)
            {
                eligible_diagonals.push(diag_pos);
            }
        }

        if !eligible_diagonals.is_empty() {
            eligible_diagonals.sort_unstable_by_key(|&p| world_pos_morton_code(p));
            let pick = (rng.next_u64() as usize) % eligible_diagonals.len();
            proposals.push(GranularProposal {
                from: pos,
                to: eligible_diagonals[pick],
                diagonal: true,
                radial_altitude_band: altitude_band,
            });
        }
    }

    proposals
}

const fn step_dir(pos: WorldPos, dir: Direction) -> WorldPos {
    let (dx, dy, dz) = dir.offset();
    WorldPos {
        x: pos.x + dx as i64,
        y: pos.y + dy as i64,
        z: pos.z + dz as i64,
    }
}

const fn tangent_directions(down: Direction) -> [Direction; 4] {
    match down {
        Direction::PosY | Direction::NegY => [
            Direction::PosX,
            Direction::NegX,
            Direction::PosZ,
            Direction::NegZ,
        ],
        Direction::PosX | Direction::NegX => [
            Direction::PosY,
            Direction::NegY,
            Direction::PosZ,
            Direction::NegZ,
        ],
        Direction::PosZ | Direction::NegZ => [
            Direction::PosX,
            Direction::NegX,
            Direction::PosY,
            Direction::NegY,
        ],
    }
}

/// Whether a grain can displace this cell under local gravity. Shared by
/// continuous detachment and the repose-angle solver.
#[must_use]
pub fn can_fall_into(source: Voxel, target: Voxel, materials: &MaterialRegistry) -> bool {
    let source_density = materials
        .get(source.material)
        .map_or(0.0, |def| def.density);
    if target.material == VACUUM_MATERIAL_ID {
        if target.fluid_level == 0 {
            return true;
        }
        let fluid_id = target.fluid_type;
        return fluid_id == VACUUM_MATERIAL_ID
            || materials
                .get(fluid_id)
                .is_none_or(|def| source_density > def.density);
    }
    if target.fluid_level > 0
        && let Some(def) = materials.get(target.material)
        && matches!(
            def.phase_at_293k,
            Phase::Liquid | Phase::Gas | Phase::Plasma
        )
    {
        return source_density > def.density;
    }
    false
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::{GranularStepConfig, step_granular, step_granular_with_config};

    fn test_materials() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials")
    }

    #[test]
    fn granular_voxel_falls_downward_into_air() {
        let materials = test_materials();
        let dirt = materials.id_of("dirt").expect("dirt");
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let start = WorldPos { x: 0, y: 1, z: 0 };
        let end = WorldPos { x: 0, y: 0, z: 0 };
        let _ = world.set_voxel(start, Voxel::solid(dirt));

        let stats = step_granular(&mut world, &[coord], &materials);
        assert!(stats.downward_swaps >= 1);
        assert_eq!(world.get_voxel(end).material, dirt);
        assert_eq!(world.get_voxel(start).material, 0);
    }

    #[test]
    fn local_slide_crosses_an_edge_without_waking_a_distant_cavern() {
        use crate::active::{ActiveChunks, SimKind};
        let materials = test_materials();
        let dirt = Voxel::solid(materials.id_of("sand").unwrap());
        let mut world = VoxelWorld::new();
        let open = WorldPos {
            x: 31,
            y: 31,
            z: 10,
        };
        let loose = WorldPos {
            x: 32,
            y: 32,
            z: 10,
        };
        let distant = WorldPos {
            x: 48,
            y: 39,
            z: 10,
        };
        world.set_voxel(open, Voxel::VACUUM);
        world.set_voxel(WorldPos { y: 32, ..open }, Voxel::VACUUM);
        world.set_voxel(loose, dirt);
        world.set_voxel(distant, dirt);
        let mut active = ActiveChunks::new();
        let (coord, local) = open.to_chunk_and_local();
        active.activate_with_boundary_neighbors(SimKind::Granular, coord, local);
        let step = |world: &mut VoxelWorld, active: &ActiveChunks| {
            super::step_granular_with_swaps(
                world,
                active,
                &materials,
                GranularStepConfig::default(),
                |_, _| true,
            )
        };
        let stats = step(&mut world, &active);
        assert_eq!(stats.diagonal_swaps, 1);
        assert_eq!(world.get_voxel(open), dirt);
        assert_eq!(world.get_voxel(distant), dirt);
        active.activate(SimKind::Granular, distant.to_chunk_and_local().0);
        step(&mut world, &active);
        assert!(world.get_voxel(distant).is_vacuum());
    }

    #[test]
    fn unloaded_terrain_cannot_receive_a_grain() {
        let materials = test_materials();
        let dirt = Voxel::solid(materials.id_of("dirt").unwrap());
        let mut world = VoxelWorld::new();
        let edge = WorldPos { x: 1, y: 32, z: 2 };
        let coord = edge.to_chunk_and_local().0;
        world.set_voxel(edge, dirt);
        let stats = step_granular(&mut world, &[coord], &materials);
        assert_eq!(stats.downward_swaps + stats.diagonal_swaps, 0);
        assert_eq!(world.len(), 1);
        assert_eq!(world.get_voxel(edge), dirt);
    }

    const REPOSE_TOML: &str = r#"
[materials.air]
id = 1
display_name_key = "material.air"
density = 1.225
phase_at_293k = "Gas"
melting_point = 60.0
boiling_point = 78.8
molar_mass = 0.02897
thermal_conductivity = 0.026
specific_heat = 1005.0
latent_heat_fusion = 25000.0
latent_heat_vaporization = 199000.0
viscosity = 0.0000181
emissivity = 0.0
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

[materials.stone]
id = 2
display_name_key = "material.stone"
density = 2500.0
phase_at_293k = "Solid"
melting_point = 1500.0
boiling_point = 3000.0
molar_mass = 0.06008
thermal_conductivity = 2.0
specific_heat = 800.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
emissivity = 0.9
hardness = 3.0
tensile_strength = 5000000.0
compressive_strength = 100000000.0
slide_angle = 1.57
sound_absorption = [0.1, 0.1, 0.1]
sound_speed = 3000.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.5, 0.5, 0.5], roughness = 0.9, metallic = 0.0, emission = 0.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.sand]
id = 3
display_name_key = "material.sand"
density = 1600.0
phase_at_293k = "Solid"
melting_point = 1700.0
boiling_point = 2900.0
molar_mass = 0.06008
thermal_conductivity = 0.3
specific_heat = 830.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
emissivity = 0.85
hardness = 0.2
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.55
sound_absorption = [0.3, 0.35, 0.4]
sound_speed = 900.0
granular = true
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.8, 0.72, 0.52], roughness = 0.95, metallic = 0.0, emission = 0.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.wet_clay]
id = 4
display_name_key = "material.clay"
density = 1800.0
phase_at_293k = "Solid"
melting_point = 1600.0
boiling_point = 2900.0
molar_mass = 0.06008
thermal_conductivity = 0.5
specific_heat = 900.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
emissivity = 0.9
hardness = 0.3
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 1.1
sound_absorption = [0.3, 0.35, 0.4]
sound_speed = 1100.0
granular = true
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.5, 0.4, 0.35], roughness = 0.95, metallic = 0.0, emission = 0.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }
"#;

    #[test]
    fn steep_repose_angle_does_not_slide_while_shallow_sand_slides() {
        let materials = MaterialRegistry::from_toml_str(REPOSE_TOML).expect("parse materials");
        let stone = materials.id_of("stone").expect("stone");
        let sand = materials.id_of("sand").expect("sand");
        let wet_clay = materials.id_of("wet_clay").expect("wet_clay");
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };

        let mut sand_world = VoxelWorld::new();
        let _ = sand_world.set_voxel(WorldPos { x: 5, y: 5, z: 5 }, Voxel::solid(stone));
        let _ = sand_world.set_voxel(WorldPos { x: 5, y: 6, z: 5 }, Voxel::solid(sand));
        let sand_stats = step_granular_with_config(
            &mut sand_world,
            &[coord],
            &materials,
            GranularStepConfig {
                world_seed: 42,
                tick: 1,
                ..GranularStepConfig::default()
            },
        );
        assert_eq!(sand_stats.diagonal_swaps, 1);
        assert_eq!(
            sand_world.get_voxel(WorldPos { x: 5, y: 6, z: 5 }).material,
            0
        );

        let mut clay_world = VoxelWorld::new();
        let _ = clay_world.set_voxel(WorldPos { x: 5, y: 5, z: 5 }, Voxel::solid(stone));
        let _ = clay_world.set_voxel(WorldPos { x: 5, y: 6, z: 5 }, Voxel::solid(wet_clay));
        let clay_stats = step_granular_with_config(
            &mut clay_world,
            &[coord],
            &materials,
            GranularStepConfig {
                world_seed: 42,
                tick: 1,
                ..GranularStepConfig::default()
            },
        );
        assert_eq!(clay_stats.diagonal_swaps, 0);
        assert_eq!(
            clay_world.get_voxel(WorldPos { x: 5, y: 6, z: 5 }).material,
            wet_clay
        );
    }
}
