use rayon::prelude::*;

use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::Voxel;
use cosmos_voxel::VoxelWorld;

/// Summary counters returned by [`step_granular`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GranularStepStats {
    /// Number of vertical falling swaps applied.
    pub downward_swaps: usize,
    /// Number of diagonal slope-slide swaps applied.
    pub diagonal_swaps: usize,
}

/// Steps falling and sliding granular solids across `active` chunks.
pub fn step_granular(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
) -> GranularStepStats {
    let swaps = active
        .par_iter()
        .map(|&coord| collect_chunk_swaps(world, coord, materials))
        .reduce(Vec::new, |mut acc, mut next| {
            acc.append(&mut next);
            acc
        });

    let mut downward_swaps = 0usize;
    let mut diagonal_swaps = 0usize;
    for (from, to, diagonal) in swaps {
        let from_voxel = world.get_voxel(from);
        let to_voxel = world.get_voxel(to);
        if from_voxel.material == 0 || from_voxel.material == to_voxel.material {
            continue;
        }
        let _ = world.set_voxel(from, to_voxel);
        let _ = world.set_voxel(to, from_voxel);
        if diagonal {
            diagonal_swaps += 1;
        } else {
            downward_swaps += 1;
        }
    }

    GranularStepStats {
        downward_swaps,
        diagonal_swaps,
    }
}

fn collect_chunk_swaps(
    world: &VoxelWorld,
    coord: ChunkCoord,
    materials: &MaterialRegistry,
) -> Vec<(WorldPos, WorldPos, bool)> {
    let mut swaps = Vec::new();
    let Some(chunk) = world.get_chunk(coord) else {
        return swaps;
    };

    for index in (0..cosmos_core::coord::CHUNK_VOLUME).rev() {
        let local = cosmos_core::coord::LocalPos::from_index(index);
        let pos = coord.to_world_pos(local);
        let voxel = chunk.get(local);
        if voxel.material == 0 || !materials[voxel.material].granular {
            continue;
        }

        let below = WorldPos {
            x: pos.x,
            y: pos.y - 1,
            z: pos.z,
        };
        let below_voxel = world.get_voxel(below);
        if can_fall_into(voxel, below_voxel, materials) {
            swaps.push((pos, below, false));
            continue;
        }

        let slide_bias = materials[voxel.material].slide_angle >= 30.0_f32.to_radians();
        if !slide_bias {
            continue;
        }
        for target in [
            WorldPos {
                x: pos.x + 1,
                y: pos.y - 1,
                z: pos.z,
            },
            WorldPos {
                x: pos.x - 1,
                y: pos.y - 1,
                z: pos.z,
            },
            WorldPos {
                x: pos.x,
                y: pos.y - 1,
                z: pos.z + 1,
            },
            WorldPos {
                x: pos.x,
                y: pos.y - 1,
                z: pos.z - 1,
            },
        ] {
            let target_voxel = world.get_voxel(target);
            if can_fall_into(voxel, target_voxel, materials) {
                swaps.push((pos, target, true));
                break;
            }
        }
    }

    swaps
}

fn can_fall_into(source: Voxel, target: Voxel, materials: &MaterialRegistry) -> bool {
    if target.material == 0 {
        return true;
    }
    if target.fluid_level > 0 {
        return materials[source.material].density > materials[target.material].density;
    }
    false
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::step_granular;

    #[test]
    fn granular_voxel_falls_downward_into_air() {
        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials");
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
}
