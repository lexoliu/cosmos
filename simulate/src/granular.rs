//! Two-stage deterministic radial granular solver.
//!
//! - **Stage A (parallel)**: each active chunk independently proposes inward radial
//!   falls (`-r_hat`) or diagonal radial-tangent slides exceeding the material's
//!   angle of repose (`MaterialDef.slide_angle` in radians), tie-breaking diagonals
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
use cosmos_core::voxel::Voxel;
use cosmos_voxel::VoxelWorld;

use crate::active::sort_chunks_morton;
use crate::compat::{
    SimSalt, chunk_rng, material_slide_angle_rad, voxel_fluid_type, world_pos_morton_code,
};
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
    if active.is_empty() || matches!(config.gravity, GravityField::Microgravity) {
        return GranularStepStats::default();
    }

    let sorted_coords = sort_chunks_morton(active);

    // Stage A (parallel): each chunk independently proposes moves without mutating world.
    let per_chunk: Vec<Vec<GranularProposal>> = sorted_coords
        .par_iter()
        .map(|&coord| collect_chunk_proposals(world, coord, materials, config))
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

    let mut claimed_sources: FxHashSet<WorldPos> = FxHashSet::default();
    let mut claimed_destinations: FxHashSet<WorldPos> = FxHashSet::default();
    let mut downward_swaps = 0usize;
    let mut diagonal_swaps = 0usize;
    let mut rejected_conflicts = 0usize;

    for proposal in proposals {
        if claimed_sources.contains(&proposal.from)
            || claimed_destinations.contains(&proposal.from)
            || claimed_destinations.contains(&proposal.to)
            || claimed_sources.contains(&proposal.to)
        {
            rejected_conflicts += 1;
            continue;
        }

        let from_voxel = world.get_voxel(proposal.from);
        let to_voxel = world.get_voxel(proposal.to);

        if from_voxel.material == 0
            || !materials
                .get(from_voxel.material)
                .is_some_and(|def| def.granular)
            || !can_fall_into(from_voxel, to_voxel, materials)
        {
            rejected_conflicts += 1;
            continue;
        }

        let _ = world.set_voxel(proposal.from, to_voxel);
        let _ = world.set_voxel(proposal.to, from_voxel);
        claimed_sources.insert(proposal.from);
        claimed_destinations.insert(proposal.to);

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

fn collect_chunk_proposals(
    world: &VoxelWorld,
    coord: ChunkCoord,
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

    for index in 0..CHUNK_VOLUME {
        let local = LocalPos::from_index(index);
        let voxel = chunk.get(local);
        if voxel.material == 0 {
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
            if can_fall_into(voxel, world.get_voxel(target_pos), materials) {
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

        // 2. Diagonal radial-tangent slide when local slope exceeds angle of repose (radians).
        let Some((down_dir, _)) = primary_down else {
            continue;
        };
        let repose_rad = material_slide_angle_rad(def);
        let mut eligible_diagonals: Vec<WorldPos> = Vec::new();

        for tangent_dir in tangent_directions(down_dir) {
            let side_pos = step_dir(pos, tangent_dir);
            let diag_pos = step_dir(side_pos, down_dir);
            let drop_diag = r_self - radial_altitude_m(diag_pos, config.gravity);
            if drop_diag <= 0.0 {
                continue;
            }
            // Local cliff slope across 1 m tangent step vs radial drop `drop_diag`.
            let slope_rad = drop_diag.atan2(1.0) as f32;
            if slope_rad <= repose_rad {
                continue;
            }
            if can_fall_into(voxel, world.get_voxel(side_pos), materials)
                && can_fall_into(voxel, world.get_voxel(diag_pos), materials)
            {
                eligible_diagonals.push(diag_pos);
            }
        }

        if !eligible_diagonals.is_empty() {
            // Canonicalise candidate order before seeded selection so choice is coordinate-pure.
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

fn step_dir(pos: WorldPos, dir: Direction) -> WorldPos {
    let (dx, dy, dz) = dir.offset();
    WorldPos {
        x: pos.x + i64::from(dx),
        y: pos.y + i64::from(dy),
        z: pos.z + i64::from(dz),
    }
}

fn tangent_directions(down: Direction) -> [Direction; 4] {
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

fn can_fall_into(source: Voxel, target: Voxel, materials: &MaterialRegistry) -> bool {
    let source_density = materials
        .get(source.material)
        .map_or(0.0, |def| def.density);
    if target.material == 0 {
        if target.fluid_level == 0 {
            return true;
        }
        let fluid_id = voxel_fluid_type(&target);
        return fluid_id == 0
            || materials
                .get(fluid_id)
                .is_none_or(|def| source_density > def.density);
    }
    // Legacy fluid-encoded target (pre-#15 callers).
    if target.fluid_level > 0
        && let Some(def) = materials.get(target.material)
        && matches!(def.phase_at_293k, Phase::Liquid | Phase::Gas)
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

    #[test]
    fn granular_voxel_falls_downward_into_air() {
        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials");
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let start = WorldPos { x: 0, y: 1, z: 0 };
        let end = WorldPos { x: 0, y: 0, z: 0 };
        let _ = world.set_voxel(
            start,
            Voxel {
                material: 2,
                ..Voxel::VACUUM
            },
        );

        let stats = step_granular(&mut world, &[coord], &materials);
        assert!(stats.downward_swaps >= 1);
        assert_eq!(world.get_voxel(end).material, 2);
        assert_eq!(world.get_voxel(start).material, 0);
    }

    #[test]
    fn steep_repose_angle_does_not_slide_while_shallow_sand_slides() {
        const TOML: &str = r#"
[materials.stone]
id = 1
density = 2500.0
phase_at_293k = "Solid"
melting_point = 1500.0
boiling_point = 3000.0
thermal_conductivity = 2.0
specific_heat = 800.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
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
id = 2
density = 1600.0
phase_at_293k = "Solid"
melting_point = 1700.0
boiling_point = 2900.0
thermal_conductivity = 0.3
specific_heat = 830.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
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
id = 3
density = 1800.0
phase_at_293k = "Solid"
melting_point = 1600.0
boiling_point = 2900.0
thermal_conductivity = 0.5
specific_heat = 900.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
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
        let materials = MaterialRegistry::from_toml_str(TOML).expect("parse materials");
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };

        // Sand perched on a single stone pillar slides diagonally (0.55 rad < pi/4).
        let mut sand_world = VoxelWorld::new();
        let _ = sand_world.set_voxel(
            WorldPos { x: 5, y: 5, z: 5 },
            Voxel {
                material: 1,
                ..Voxel::VACUUM
            },
        );
        let _ = sand_world.set_voxel(
            WorldPos { x: 5, y: 6, z: 5 },
            Voxel {
                material: 2,
                ..Voxel::VACUUM
            },
        );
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

        // Wet clay (repose 1.1 rad > pi/4) stays stable on the same pillar.
        let mut clay_world = VoxelWorld::new();
        let _ = clay_world.set_voxel(
            WorldPos { x: 5, y: 5, z: 5 },
            Voxel {
                material: 1,
                ..Voxel::VACUUM
            },
        );
        let _ = clay_world.set_voxel(
            WorldPos { x: 5, y: 6, z: 5 },
            Voxel {
                material: 3,
                ..Voxel::VACUUM
            },
        );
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
            3
        );
    }
}
