use rayon::prelude::*;

use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::reaction::ReactionRegistry;
use cosmos_voxel::VoxelWorld;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ChemistryStepStats {
    pub applied_reactions: usize,
}

pub fn step_chemistry(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    reactions: &ReactionRegistry,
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
        if reactions.find(a.material, b.material, a.temperature.min(b.temperature))
            != Some(&reaction)
        {
            continue;
        }
        a.material = reaction.product_a;
        b.material = reaction.product_b;
        let heat = reaction.heat_delta;
        a.temperature = apply_heat_delta(a.temperature, heat / 2);
        b.temperature = apply_heat_delta(b.temperature, heat - (heat / 2));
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
            if let Some(reaction) =
                reactions.find(a.material, b.material, a.temperature.min(b.temperature))
            {
                matches.push((a_pos, b_pos, reaction.clone()));
            }
        }
    }

    matches
}

fn apply_heat_delta(base: u16, delta: i32) -> u16 {
    if delta >= 0 {
        base.saturating_add(delta as u16)
    } else {
        base.saturating_sub((-delta) as u16)
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::reaction::ReactionRegistry;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::step_chemistry;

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
}
