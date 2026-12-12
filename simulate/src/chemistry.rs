//! Symmetric 6-neighbour pairwise chemistry solver with heat-capacity enthalpy scaling.
//!
//! Evaluates each 6-connected voxel interface touching at least one active chunk
//! **exactly once**: owning chunks evaluate internal and active `+X, +Y, +Z` pairs
//! plus `-X, -Y, -Z` boundary faces whose neighbour chunk is not in `active`.
//! Matching reactions map `(reactant_a, reactant_b) -> (product_a, product_b)`
//! symmetrically regardless of voxel orientation and partition reaction enthalpy
//! across both voxels scaled by volumetric heat capacity `ΔT_i = (0.5 * ΔH) / (ρ_i * c_p_i * 1 m³)`.

use rayon::prelude::*;
use rustc_hash::FxHashSet;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::reaction::{Reaction, ReactionRegistry};
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_voxel::VoxelWorld;

use crate::active::sort_chunks_morton;
use crate::compat::{
    reaction_enthalpy_per_voxel_j, reaction_min_temp_k, set_voxel_fluid_type,
    set_voxel_temperature_k, voxel_fluid_type, voxel_temperature_k, world_pos_morton_code,
};
use crate::fluid::{is_gas_voxel, update_gas_pressure};

/// Summary counters returned by [`step_chemistry`] and [`step_chemistry_with_materials`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ChemistryStepStats {
    /// Number of pairwise chemical reactions applied this tick.
    pub applied_reactions: usize,
}

#[derive(Debug, Clone)]
struct ReactionCandidate {
    pos_a: WorldPos,
    pos_b: WorldPos,
    reaction: Reaction,
}

/// Evaluates pairwise 6-neighbour chemical reactions across `active` chunks without
/// material heat capacities (legacy wrapper applying raw `heat_delta` directly).
pub fn step_chemistry(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    reactions: &ReactionRegistry,
) -> ChemistryStepStats {
    step_chemistry_inner(world, active, reactions, None)
}

/// Evaluates symmetric 6-neighbour chemical reactions across `active` chunks, scaling
/// reaction enthalpy by each voxel's volumetric heat capacity `ρ * c_p * 1 m³`.
pub fn step_chemistry_with_materials(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    reactions: &ReactionRegistry,
    materials: &MaterialRegistry,
) -> ChemistryStepStats {
    step_chemistry_inner(world, active, reactions, Some(materials))
}

fn step_chemistry_inner(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    reactions: &ReactionRegistry,
    materials: Option<&MaterialRegistry>,
) -> ChemistryStepStats {
    if active.is_empty() {
        return ChemistryStepStats::default();
    }

    let sorted_coords = sort_chunks_morton(active);
    let active_set: FxHashSet<ChunkCoord> = sorted_coords.iter().copied().collect();

    // Stage A (parallel): collect each 6-connected active interface exactly once.
    let per_chunk: Vec<Vec<ReactionCandidate>> = sorted_coords
        .par_iter()
        .map(|&coord| collect_chunk_reactions(world, coord, &active_set, reactions))
        .collect();

    let mut candidates: Vec<ReactionCandidate> = per_chunk.into_iter().flatten().collect();

    // Canonicalise pair endpoints and sort deterministically by Morton code.
    for cand in &mut candidates {
        if world_pos_morton_code(cand.pos_b) < world_pos_morton_code(cand.pos_a) {
            std::mem::swap(&mut cand.pos_a, &mut cand.pos_b);
        }
    }
    candidates.sort_unstable_by_key(|c| {
        (
            world_pos_morton_code(c.pos_a),
            world_pos_morton_code(c.pos_b),
        )
    });

    // Stage B (sequential deterministic conflict-free application).
    let mut reacted: FxHashSet<WorldPos> = FxHashSet::default();
    let mut applied_reactions = 0usize;

    for cand in candidates {
        if reacted.contains(&cand.pos_a) || reacted.contains(&cand.pos_b) {
            continue;
        }

        let mut a = world.get_voxel(cand.pos_a);
        let mut b = world.get_voxel(cand.pos_b);
        let species_a = voxel_chemical_species(&a);
        let species_b = voxel_chemical_species(&b);
        if species_a == 0 || species_b == 0 {
            continue;
        }

        let min_temp_k = voxel_temperature_k(&a).min(voxel_temperature_k(&b));
        if min_temp_k < reaction_min_temp_k(&cand.reaction) {
            continue;
        }

        // Determine symmetric product mapping matching each reactant's actual side.
        let (prod_a, prod_b) = if species_a == cand.reaction.reactant_a
            && species_b == cand.reaction.reactant_b
        {
            (cand.reaction.product_a, cand.reaction.product_b)
        } else if species_a == cand.reaction.reactant_b && species_b == cand.reaction.reactant_a {
            (cand.reaction.product_b, cand.reaction.product_a)
        } else {
            continue;
        };

        let cap_a_before = materials.map_or(0.0, |m| voxel_heat_capacity_j_per_k(&a, m));
        let cap_b_before = materials.map_or(0.0, |m| voxel_heat_capacity_j_per_k(&b, m));

        assign_chemical_species(&mut a, prod_a, materials);
        assign_chemical_species(&mut b, prod_b, materials);

        let enthalpy_j = reaction_enthalpy_per_voxel_j(&cand.reaction);
        let half_q = 0.5 * enthalpy_j;

        if let Some(mats) = materials {
            let cap_a = {
                let after = voxel_heat_capacity_j_per_k(&a, mats);
                if after > 0.0 { after } else { cap_a_before }
            };
            let cap_b = {
                let after = voxel_heat_capacity_j_per_k(&b, mats);
                if after > 0.0 { after } else { cap_b_before }
            };
            if cap_a > 0.0 {
                let dt_a = (half_q / cap_a) as f32;
                let next_a = voxel_temperature_k(&a) + dt_a;
                set_voxel_temperature_k(&mut a, next_a);
            }
            if cap_b > 0.0 {
                let dt_b = (half_q / cap_b) as f32;
                let next_b = voxel_temperature_k(&b) + dt_b;
                set_voxel_temperature_k(&mut b, next_b);
            }
            if prod_a != 0 && is_gas_voxel(&a, prod_a, mats) {
                let _ = update_gas_pressure(&mut a, mats);
            }
            if prod_b != 0 && is_gas_voxel(&b, prod_b, mats) {
                let _ = update_gas_pressure(&mut b, mats);
            }
        } else {
            let heat = cand.reaction.heat_delta;
            a.temperature = apply_raw_heat_delta(a.temperature, heat / 2);
            b.temperature = apply_raw_heat_delta(b.temperature, heat - (heat / 2));
        }

        let _ = world.set_voxel(cand.pos_a, a);
        let _ = world.set_voxel(cand.pos_b, b);
        reacted.insert(cand.pos_a);
        reacted.insert(cand.pos_b);
        applied_reactions += 1;
    }

    ChemistryStepStats { applied_reactions }
}

fn collect_chunk_reactions(
    world: &VoxelWorld,
    coord: ChunkCoord,
    active_set: &FxHashSet<ChunkCoord>,
    reactions: &ReactionRegistry,
) -> Vec<ReactionCandidate> {
    let mut matches = Vec::new();
    let Some(chunk) = world.get_chunk(coord) else {
        return matches;
    };

    let neg_x_inactive = !active_set.contains(&ChunkCoord {
        x: coord.x - 1,
        ..coord
    });
    let neg_y_inactive = !active_set.contains(&ChunkCoord {
        y: coord.y - 1,
        ..coord
    });
    let neg_z_inactive = !active_set.contains(&ChunkCoord {
        z: coord.z - 1,
        ..coord
    });

    for index in 0..CHUNK_VOLUME {
        let local = LocalPos::from_index(index);
        let a = chunk.get(local);
        let species_a = voxel_chemical_species(&a);
        if species_a == 0 {
            continue;
        }
        let a_pos = coord.to_world_pos(local);

        // Owning chunk always evaluates +X, +Y, +Z interfaces.
        let mut neighbors = Vec::with_capacity(6);
        neighbors.push(WorldPos {
            x: a_pos.x + 1,
            y: a_pos.y,
            z: a_pos.z,
        });
        neighbors.push(WorldPos {
            x: a_pos.x,
            y: a_pos.y + 1,
            z: a_pos.z,
        });
        neighbors.push(WorldPos {
            x: a_pos.x,
            y: a_pos.y,
            z: a_pos.z + 1,
        });

        // Also evaluate -X, -Y, -Z boundary faces when the neighbour chunk is not active.
        if local.x == 0 && neg_x_inactive {
            neighbors.push(WorldPos {
                x: a_pos.x - 1,
                y: a_pos.y,
                z: a_pos.z,
            });
        }
        if local.y == 0 && neg_y_inactive {
            neighbors.push(WorldPos {
                x: a_pos.x,
                y: a_pos.y - 1,
                z: a_pos.z,
            });
        }
        if local.z == 0 && neg_z_inactive {
            neighbors.push(WorldPos {
                x: a_pos.x,
                y: a_pos.y,
                z: a_pos.z - 1,
            });
        }

        for b_pos in neighbors {
            let b = world.get_voxel(b_pos);
            let species_b = voxel_chemical_species(&b);
            if species_b == 0 {
                continue;
            }
            let min_temp = voxel_temperature_k(&a).min(voxel_temperature_k(&b));
            let query_temp = min_temp.floor().clamp(0.0, f32::from(u16::MAX)) as u16;
            if let Some(reaction) = reactions.find(species_a, species_b, query_temp)
                && min_temp >= reaction_min_temp_k(reaction)
            {
                matches.push(ReactionCandidate {
                    pos_a: a_pos,
                    pos_b: b_pos,
                    reaction: reaction.clone(),
                });
            }
        }
    }

    matches
}

fn voxel_chemical_species(voxel: &Voxel) -> MaterialId {
    if voxel.material != 0 {
        voxel.material
    } else if voxel.fluid_level > 0 {
        voxel_fluid_type(voxel)
    } else {
        0
    }
}

fn assign_chemical_species(
    voxel: &mut Voxel,
    species: MaterialId,
    materials: Option<&MaterialRegistry>,
) {
    if species == 0 {
        voxel.material = 0;
        voxel.fluid_type = 0;
        voxel.fluid_level = 0;
        voxel.pressure = 0;
        return;
    }

    let is_mobile = materials
        .and_then(|m| m.get(species))
        .is_some_and(|def| matches!(def.phase_at_293k, Phase::Liquid | Phase::Gas));

    if is_mobile {
        let phase = materials
            .and_then(|m| m.get(species))
            .map_or(Phase::Liquid, |d| d.phase_at_293k);
        voxel.material = 0;
        set_voxel_fluid_type(voxel, species);
        if voxel.fluid_level == 0 {
            voxel.fluid_level = match phase {
                Phase::Gas => 128,
                Phase::Liquid | Phase::Solid => u8::MAX,
            };
        }
    } else {
        voxel.material = species;
        voxel.fluid_type = 0;
        voxel.fluid_level = 0;
        voxel.pressure = 0;
    }
}

fn voxel_heat_capacity_j_per_k(voxel: &Voxel, materials: &MaterialRegistry) -> f64 {
    let species = voxel_chemical_species(voxel);
    if species == 0 {
        return 0.0;
    }
    let Some(def) = materials.get(species) else {
        return 0.0;
    };
    let mass_kg = if voxel.material != 0 {
        f64::from(def.density)
    } else if def.phase_at_293k == Phase::Gas {
        f64::from(def.density) * (f64::from(voxel.fluid_level) / 128.0)
    } else {
        f64::from(def.density) * (f64::from(voxel.fluid_level) / 255.0)
    };
    mass_kg * f64::from(def.specific_heat)
}

fn apply_raw_heat_delta(base: u16, delta: i32) -> u16 {
    if delta >= 0 {
        base.saturating_add(delta as u16)
    } else {
        base.saturating_sub((-delta) as u16)
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::reaction::{Reaction, ReactionRegistry};
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::{step_chemistry, step_chemistry_with_materials};

    #[test]
    fn chemistry_applies_neighbor_reaction_and_heat_delta() {
        let reactions = ReactionRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/reactions.toml"
        )))
        .expect("parse reactions");
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let _ = world.set_voxel(
            WorldPos { x: 0, y: 0, z: 0 },
            Voxel {
                material: 1,
                temperature: 1300,
                ..Voxel::VACUUM
            },
        );
        let _ = world.set_voxel(
            WorldPos { x: 1, y: 0, z: 0 },
            Voxel {
                material: 4,
                temperature: 1300,
                fluid_type: 4,
                fluid_level: u8::MAX,
                ..Voxel::VACUUM
            },
        );

        let stats = step_chemistry(&mut world, &[coord], &reactions);
        assert_eq!(stats.applied_reactions, 1);
        assert_eq!(world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).material, 2);
        assert!(world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).temperature < 1300);
    }

    #[test]
    fn chemistry_handles_negative_cross_chunk_boundary_and_symmetric_products() {
        let reactions = ReactionRegistry::new(vec![Reaction {
            reactant_a: 1,
            reactant_b: 4,
            min_temp: 1200,
            product_a: 2,
            product_b: 4,
            heat_delta: -200,
        }]);
        let mut world = VoxelWorld::new();
        // Place water at (0,0,0) in active chunk (0,0,0) and stone at (-1,0,0) in inactive chunk (-1,0,0).
        let _ = world.set_voxel(
            WorldPos { x: -1, y: 0, z: 0 },
            Voxel {
                material: 1,
                temperature: 1300,
                ..Voxel::VACUUM
            },
        );
        let _ = world.set_voxel(
            WorldPos { x: 0, y: 0, z: 0 },
            Voxel {
                material: 0,
                fluid_type: 4,
                fluid_level: u8::MAX,
                temperature: 1300,
                ..Voxel::VACUUM
            },
        );

        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials");

        // Only chunk (0,0,0) is active; must evaluate the -X cross-chunk interface with (-1,0,0)
        // AND keep product_a (dirt=2) on stone's cell (-1,0,0), not swapped onto water's cell!
        let stats = step_chemistry_with_materials(
            &mut world,
            &[ChunkCoord { x: 0, y: 0, z: 0 }],
            &reactions,
            &materials,
        );
        assert_eq!(stats.applied_reactions, 1);
        assert_eq!(world.get_voxel(WorldPos { x: -1, y: 0, z: 0 }).material, 2);
        assert_eq!(world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).material, 0);
        assert_eq!(world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).fluid_type, 4);
    }
}
