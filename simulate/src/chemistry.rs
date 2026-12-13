use rayon::prelude::*;

use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::reaction::ReactionRegistry;
use cosmos_voxel::VoxelWorld;

/// Summary counters returned by [`step_chemistry`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ChemistryStepStats {
    /// Number of interface chemical reactions applied this tick.
    pub applied_reactions: usize,
}

/// Steps pairwise interface chemical reactions across `active` chunks.
pub fn step_chemistry(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    reactions: &ReactionRegistry,
    materials: &MaterialRegistry,
) -> ChemistryStepStats {
    let updates = active
        .par_iter()
        .map(|&coord| collect_reactions(world, coord, reactions))
        .reduce(Vec::new, |mut acc, mut next| {
            acc.append(&mut next);
            acc
        });

    let mut applied_reactions = 0usize;
    for (a_pos, b_pos, reaction) in updates {
        let mut a = world.get_voxel(a_pos);
        let mut b = world.get_voxel(b_pos);
        let min_temp_k = a.temperature_kelvin().min(b.temperature_kelvin());
        if reactions.find(a.material, b.material, min_temp_k) != Some(&reaction) {
            continue;
        }
        let Some((product_a, product_b)) = reaction.products_for_pair(a.material, b.material)
        else {
            continue;
        };
        a.material = product_a;
        b.material = product_b;

        let half_enthalpy_j = 0.5 * reaction.enthalpy_per_voxel_j;
        let cap_a = (materials[product_a].density * materials[product_a].specific_heat).max(1.0);
        let cap_b = (materials[product_b].density * materials[product_b].specific_heat).max(1.0);
        a.set_temperature_kelvin(a.temperature_kelvin() + half_enthalpy_j / cap_a);
        b.set_temperature_kelvin(b.temperature_kelvin() + half_enthalpy_j / cap_b);

        let _ = world.set_voxel(a_pos, a);
        let _ = world.set_voxel(b_pos, b);
        applied_reactions += 1;
    }

    ChemistryStepStats { applied_reactions }
}

fn collect_reactions(
    world: &VoxelWorld,
    coord: ChunkCoord,
    reactions: &ReactionRegistry,
) -> Vec<(WorldPos, WorldPos, cosmos_core::reaction::Reaction)> {
    let mut matches = Vec::new();
    let Some(chunk) = world.get_chunk(coord) else {
        return matches;
    };

    for index in 0..cosmos_core::coord::CHUNK_VOLUME {
        let local = cosmos_core::coord::LocalPos::from_index(index);
        let a_pos = coord.to_world_pos(local);
        let a = chunk.get(local);
        if a.material == 0 {
            continue;
        }
        for b_pos in [
            WorldPos {
                x: a_pos.x + 1,
                y: a_pos.y,
                z: a_pos.z,
            },
            WorldPos {
                x: a_pos.x,
                y: a_pos.y + 1,
                z: a_pos.z,
            },
            WorldPos {
                x: a_pos.x,
                y: a_pos.y,
                z: a_pos.z + 1,
            },
        ] {
            let b = world.get_voxel(b_pos);
            if b.material == 0 {
                continue;
            }
            let min_temp_k = a.temperature_kelvin().min(b.temperature_kelvin());
            if let Some(reaction) = reactions.find(a.material, b.material, min_temp_k) {
                matches.push((a_pos, b_pos, reaction.clone()));
            }
        }
    }

    matches
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::reaction::ReactionRegistry;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::step_chemistry;

    #[test]
    fn chemistry_applies_neighbor_reaction_and_si_enthalpy() {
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
        let lava = materials.id_of("lava").expect("lava");
        let water = materials.id_of("water").expect("water");
        let stone = materials.id_of("stone").expect("stone");
        let air = materials.id_of("air").expect("air");

        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let _ = world.set_voxel(
            WorldPos { x: 0, y: 0, z: 0 },
            Voxel::solid(lava).with_temperature_kelvin(1300.0),
        );
        let _ = world.set_voxel(
            WorldPos { x: 1, y: 0, z: 0 },
            Voxel::solid(water)
                .with_fluid(water, u8::MAX)
                .with_temperature_kelvin(1300.0),
        );

        let stats = step_chemistry(&mut world, &[coord], &reactions, &materials);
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
}
