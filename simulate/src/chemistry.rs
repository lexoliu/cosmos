//! Symmetric 6-neighbour pairwise chemistry solver with heat-capacity enthalpy scaling.
//!
//! Evaluates each 6-connected voxel interface touching at least one active chunk
//! **exactly once**: owning chunks evaluate internal and active `+X, +Y, +Z` pairs
//! plus `-X, -Y, -Z` boundary faces whose neighbour chunk is not in `active`.
//! Matching reactions map `(reactant_a, reactant_b) -> (product_a, product_b)`
//! symmetrically via [`Reaction::products_for_pair`] and partition reaction enthalpy
//! across both voxels scaled by volumetric heat capacity `ΔT_i = (0.5 * ΔH) / (ρ_i * c_p_i * 1 m³)`.

use rayon::prelude::*;
use rustc_hash::FxHashSet;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::reaction::{Reaction, ReactionRegistry};
use cosmos_core::voxel::{MaterialId, VACUUM_MATERIAL_ID, Voxel};
use cosmos_voxel::VoxelWorld;

use crate::active::{sort_chunks_morton, world_pos_morton_code};
use crate::fluid::{GAS_LEVEL_TO_DENSITY_SCALE, is_gas_voxel, update_gas_pressure};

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

/// Evaluates symmetric 6-neighbour chemical reactions across `active` chunks using
/// a fallback heat capacity when no [`MaterialRegistry`] is provided.
///
/// Prefer [`step_chemistry_with_materials`] for exact SI `ρ * c_p` enthalpy scaling.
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

#[allow(clippy::cast_possible_truncation)]
fn step_chemistry_inner(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    reactions: &ReactionRegistry,
    materials: Option<&MaterialRegistry>,
) -> ChemistryStepStats {
    if active.is_empty() || reactions.is_empty() {
        return ChemistryStepStats::default();
    }

    // Both sides of an interface must reach a reaction's minimum
    // temperature. Exclude inert and cold voxels before reading neighbours.
    let mut thresholds: Vec<f32> = Vec::new();
    for reaction in reactions.iter() {
        for id in [reaction.reactant_a, reaction.reactant_b] {
            let index = usize::from(id);
            if index >= thresholds.len() {
                thresholds.resize(index + 1, f32::INFINITY);
            }
            thresholds[index] = thresholds[index].min(reaction.min_temp_k);
        }
    }
    let sorted_coords = sort_chunks_morton(active);
    let active_set: FxHashSet<ChunkCoord> = sorted_coords.iter().copied().collect();

    // Stage A (parallel): collect each 6-connected active interface exactly once.
    let per_chunk: Vec<Vec<ReactionCandidate>> = sorted_coords
        .par_iter()
        .map(|&coord| collect_chunk_reactions(world, coord, &active_set, reactions, &thresholds))
        .collect();

    let mut candidates: Vec<ReactionCandidate> = per_chunk.into_iter().flatten().collect();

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
        let species_a = voxel_chemical_species(a);
        let species_b = voxel_chemical_species(b);
        if species_a == VACUUM_MATERIAL_ID || species_b == VACUUM_MATERIAL_ID {
            continue;
        }

        let min_temp_k = a.temperature_kelvin().min(b.temperature_kelvin());
        if min_temp_k < cand.reaction.min_temp_k {
            continue;
        }

        let Some((prod_a, prod_b)) = cand.reaction.products_for_pair(species_a, species_b) else {
            continue;
        };

        let first_cap_before = materials.map_or(0.0, |m| voxel_heat_capacity_j_per_k(a, m));
        let second_cap_before = materials.map_or(0.0, |m| voxel_heat_capacity_j_per_k(b, m));

        assign_chemical_species(&mut a, prod_a, materials);
        assign_chemical_species(&mut b, prod_b, materials);

        let half_q = 0.5 * f64::from(cand.reaction.enthalpy_per_voxel_j);

        if let Some(mats) = materials {
            let cap_a = {
                let after = voxel_heat_capacity_j_per_k(a, mats);
                if after > 0.0 { after } else { first_cap_before }
            };
            let cap_b = {
                let after = voxel_heat_capacity_j_per_k(b, mats);
                if after > 0.0 {
                    after
                } else {
                    second_cap_before
                }
            };
            if cap_a > 0.0 {
                let dt_a = (half_q / cap_a) as f32;
                let next_a = a.temperature_kelvin() + dt_a;
                a.set_temperature_kelvin(next_a);
            }
            if cap_b > 0.0 {
                let dt_b = (half_q / cap_b) as f32;
                let next_b = b.temperature_kelvin() + dt_b;
                b.set_temperature_kelvin(next_b);
            }
            if prod_a != VACUUM_MATERIAL_ID && is_gas_voxel(a, prod_a, mats) {
                let _ = update_gas_pressure(&mut a, mats);
            }
            if prod_b != VACUUM_MATERIAL_ID && is_gas_voxel(b, prod_b, mats) {
                let _ = update_gas_pressure(&mut b, mats);
            }
        } else {
            // Fallback volumetric heat capacity (~2.0 MJ/K, representative of stone) when
            // invoked without `MaterialRegistry`.
            const FALLBACK_HEAT_CAPACITY_J_PER_K: f64 = 2_000_000.0;
            let dt = (half_q / FALLBACK_HEAT_CAPACITY_J_PER_K) as f32;
            let next_a = a.temperature_kelvin() + dt;
            let next_b = b.temperature_kelvin() + dt;
            a.set_temperature_kelvin(next_a);
            b.set_temperature_kelvin(next_b);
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
    thresholds: &[f32],
) -> Vec<ReactionCandidate> {
    let mut matches = Vec::new();
    let Some(chunk) = world.get_chunk(coord) else {
        return matches;
    };

    let check_west_seam = !active_set.contains(&ChunkCoord {
        x: coord.x - 1,
        ..coord
    });
    let check_down_seam = !active_set.contains(&ChunkCoord {
        y: coord.y - 1,
        ..coord
    });
    let check_north_seam = !active_set.contains(&ChunkCoord {
        z: coord.z - 1,
        ..coord
    });

    for index in 0..CHUNK_VOLUME {
        let local = LocalPos::from_index(index);
        let a = chunk.get(local);
        let species_a = voxel_chemical_species(a);
        let Some(&threshold) = thresholds.get(usize::from(species_a)) else {
            continue;
        };
        if a.temperature_kelvin() < threshold {
            continue;
        }
        let a_pos = coord.to_world_pos(local);
        for dir in Direction::all() {
            let owns_pair = match dir {
                Direction::PosX | Direction::PosY | Direction::PosZ => true,
                Direction::NegX => local.x == 0 && check_west_seam,
                Direction::NegY => local.y == 0 && check_down_seam,
                Direction::NegZ => local.z == 0 && check_north_seam,
            };
            if !owns_pair {
                continue;
            }
            let b_pos = dir.surface_offset(a_pos, 0, 1, 0);
            let b = world.get_voxel(b_pos);
            let species_b = voxel_chemical_species(b);
            if species_b == VACUUM_MATERIAL_ID {
                continue;
            }
            let min_temp = a.temperature_kelvin().min(b.temperature_kelvin());
            if let Some(reaction) = reactions.find(species_a, species_b, min_temp) {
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

const fn voxel_chemical_species(voxel: Voxel) -> MaterialId {
    if voxel.material != VACUUM_MATERIAL_ID {
        voxel.material
    } else if voxel.fluid_level > 0 {
        voxel.fluid_type
    } else {
        VACUUM_MATERIAL_ID
    }
}

fn assign_chemical_species(
    voxel: &mut Voxel,
    species: MaterialId,
    materials: Option<&MaterialRegistry>,
) {
    if species == VACUUM_MATERIAL_ID {
        voxel.material = VACUUM_MATERIAL_ID;
        voxel.fluid_type = VACUUM_MATERIAL_ID;
        voxel.fluid_level = 0;
        voxel.set_pressure_pascal(0.0);
        return;
    }

    let phase = materials
        .and_then(|m| m.get(species))
        .map_or(Phase::Solid, |def| def.phase_at_293k);

    if matches!(phase, Phase::Liquid | Phase::Gas | Phase::Plasma) {
        voxel.material = VACUUM_MATERIAL_ID;
        voxel.fluid_type = species;
        if voxel.fluid_level == 0 {
            voxel.fluid_level = match phase {
                Phase::Gas | Phase::Plasma => 128,
                Phase::Liquid | Phase::Solid => u8::MAX,
            };
        }
    } else {
        voxel.material = species;
        voxel.fluid_type = VACUUM_MATERIAL_ID;
        voxel.fluid_level = 0;
        voxel.set_pressure_pascal(0.0);
    }
}

fn voxel_heat_capacity_j_per_k(voxel: Voxel, materials: &MaterialRegistry) -> f64 {
    let species = voxel_chemical_species(voxel);
    if species == VACUUM_MATERIAL_ID {
        return 0.0;
    }
    let Some(def) = materials.get(species) else {
        return 0.0;
    };
    let mass_kg = if voxel.material != VACUUM_MATERIAL_ID {
        f64::from(def.density)
    } else if matches!(def.phase_at_293k, Phase::Gas | Phase::Plasma) {
        f64::from(def.density) * f64::from(voxel.fluid_level) * GAS_LEVEL_TO_DENSITY_SCALE
    } else {
        f64::from(def.density) * (f64::from(voxel.fluid_level) / 255.0)
    };
    mass_kg * f64::from(def.specific_heat)
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::reaction::ReactionRegistry;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::{step_chemistry, step_chemistry_with_materials};

    fn chemistry_assets() -> (MaterialRegistry, ReactionRegistry) {
        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials");
        let reactions = ReactionRegistry::from_toml_str_with_materials(
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/reactions.toml"
            )),
            &materials,
        )
        .expect("parse reactions");
        (materials, reactions)
    }

    #[test]
    fn chemistry_checks_both_temperatures_at_a_shared_chunk_edge() {
        let (materials, reactions) = chemistry_assets();
        let sand = materials.id_of("sand").unwrap();
        let lava = materials.id_of("lava").unwrap();
        let threshold = reactions.find(sand, lava, f32::MAX).unwrap().min_temp_k;
        let left = WorldPos { x: -1, y: 3, z: 2 };
        let right = WorldPos { x: 0, ..left };
        let coords = [left, right].map(|pos| pos.to_chunk_and_local().0);
        let mut world = VoxelWorld::new();
        let mut step = |a, b| {
            world.set_voxel(left, Voxel::solid(sand).with_temperature_kelvin(a));
            world.set_voxel(
                right,
                Voxel::VACUUM
                    .with_fluid(lava, u8::MAX)
                    .with_temperature_kelvin(b),
            );
            step_chemistry_with_materials(&mut world, &coords, &reactions, &materials)
                .applied_reactions
        };
        assert_eq!(step(threshold - 1., threshold), 0);
        assert_eq!(step(threshold, threshold - 1.), 0);
        assert_eq!(step(threshold, threshold), 1);
        assert_eq!(
            world.get_voxel(left).material,
            materials.id_of("glass").unwrap()
        );
        assert_eq!(
            world.get_voxel(right).material,
            materials.id_of("stone").unwrap()
        );
    }

    #[test]
    fn chemistry_applies_neighbor_reaction_and_heat_delta() {
        let (materials, reactions) = chemistry_assets();
        let lava = materials.id_of("lava").expect("lava");
        let water = materials.id_of("water").expect("water");
        let stone = materials.id_of("stone").expect("stone");
        let air = materials.id_of("air").expect("air");

        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let _ = world.set_voxel(
            WorldPos { x: 0, y: 0, z: 0 },
            Voxel::VACUUM
                .with_fluid(lava, u8::MAX)
                .with_temperature_kelvin(1300.0),
        );
        let _ = world.set_voxel(
            WorldPos { x: 1, y: 0, z: 0 },
            Voxel::VACUUM
                .with_fluid(water, u8::MAX)
                .with_temperature_kelvin(400.0),
        );

        let stats = step_chemistry(&mut world, &[coord], &reactions);
        assert_eq!(stats.applied_reactions, 1);
        assert_eq!(
            world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).material,
            stone
        );
        assert_eq!(world.get_voxel(WorldPos { x: 1, y: 0, z: 0 }).material, air);
        assert!(
            world
                .get_voxel(WorldPos { x: 0, y: 0, z: 0 })
                .temperature_kelvin()
                < 1300.0
        );
    }

    #[test]
    fn chemistry_handles_negative_cross_chunk_boundary_and_symmetric_products() {
        let (materials, reactions) = chemistry_assets();
        let lava = materials.id_of("lava").expect("lava");
        let water = materials.id_of("water").expect("water");
        let stone = materials.id_of("stone").expect("stone");
        let air = materials.id_of("air").expect("air");

        let mut world = VoxelWorld::new();
        // Lava in inactive chunk (-1, 0, 0), water in active chunk (0, 0, 0).
        let _ = world.set_voxel(
            WorldPos { x: -1, y: 0, z: 0 },
            Voxel::VACUUM
                .with_fluid(lava, u8::MAX)
                .with_temperature_kelvin(1300.0),
        );
        let _ = world.set_voxel(
            WorldPos { x: 0, y: 0, z: 0 },
            Voxel::VACUUM
                .with_fluid(water, u8::MAX)
                .with_temperature_kelvin(400.0),
        );

        let stats = step_chemistry_with_materials(
            &mut world,
            &[ChunkCoord { x: 0, y: 0, z: 0 }],
            &reactions,
            &materials,
        );
        assert_eq!(stats.applied_reactions, 1);
        assert_eq!(
            world.get_voxel(WorldPos { x: -1, y: 0, z: 0 }).material,
            stone
        );
        assert_eq!(world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).material, 0);
        assert_eq!(
            world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).fluid_type,
            air
        );
    }
}
