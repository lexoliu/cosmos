//! 6-connected occupied-voxel connectivity (`UnionFind`), impact fracture, and
//! momentum-conserving splitting into child [`VoxelBody`] instances.

use std::collections::VecDeque;

use petgraph::unionfind::UnionFind;
use rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, WorldPos};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::MaterialId;
use cosmos_voxel::ChunkData;

use crate::body::VoxelBody;
use crate::morton::{chunk_morton_key, local_morton_decode, world_morton_key};

/// Multi-chunk voxel collection threshold above which per-chunk voxel extraction offloads to `rayon`.
const PARALLEL_CHUNK_THRESHOLD: usize = 2;

/// Maximum number of voxels shattered directly by a single impact shockwave.
const MAX_IMPACT_SHATTER_VOXELS: usize = 32;

/// Finds all 6-connected components of occupied solid voxels (`material != 0`) in `body`,
/// spanning cross-chunk boundaries seamlessly.
///
/// Each component's voxels are ordered by sign-biased Morton code, and the list of components
/// is ordered deterministically by `(descending voxel count, ascending minimum Morton key)`.
#[must_use]
pub fn fracture_body_components(body: &VoxelBody) -> Vec<Vec<WorldPos>> {
    let occupied = collect_occupied_voxels_morton(body);
    partition_voxels_6_connected(&occupied)
}

/// Splits `body` into child [`VoxelBody`] instances if its occupied voxels form two or more
/// 6-connected components.
///
/// Each child preserves the world-space position of every constituent voxel under arbitrary
/// parent rotation, recomputes exact mass properties, and inherits:
/// - `v_child = v_parent + ω_parent × (world_com_child - world_com_parent)`
/// - `ω_child = ω_parent`
///
/// Total mass, total linear momentum, total angular momentum, and total kinetic energy are
/// conserved across the split. Returns an empty `Vec` if the body is empty or intact (1 component).
pub fn split_body_disconnected(
    body: &VoxelBody,
    materials: &MaterialRegistry,
    next_body_id: &mut u64,
) -> Vec<VoxelBody> {
    let components = fracture_body_components(body);
    if components.len() <= 1 {
        return Vec::new();
    }
    build_child_bodies_from_components(body, &components, materials, next_body_id)
}

/// Evaluates an impact stress (`Pa`) at `impact_voxel` on `body`.
///
/// When `impact_stress_pa` exceeds the impacted material's structural strength
/// (`max(compressive_strength, tensile_strength)`), the impacted voxel (and attenuated
/// shockwave neighbors under extreme overstress) detaches into debris fragment(s) and all
/// remaining voxels are re-evaluated for 6-connected structural splits.
///
/// Returns an empty `Vec` if `impact_voxel` is empty or stress does not exceed material strength;
/// otherwise returns all resulting child bodies (surviving structural pieces plus detached
/// debris) conserving 100% of parent mass, linear momentum, and angular momentum.
pub fn fracture_body_under_impact(
    body: &VoxelBody,
    impact_voxel: WorldPos,
    impact_stress_pa: f64,
    materials: &MaterialRegistry,
    next_body_id: &mut u64,
) -> Vec<VoxelBody> {
    let mat_id = body.get_voxel_material(impact_voxel);
    if mat_id == 0 || impact_stress_pa <= 0.0 {
        return Vec::new();
    }

    let strength_pa = voxel_strength_pa(materials, mat_id);
    if strength_pa <= 0.0 || impact_stress_pa <= strength_pa {
        return Vec::new();
    }

    let occupied = collect_occupied_voxels_morton(body);
    if occupied.len() <= 1 {
        return Vec::new();
    }

    let stress_ratio = impact_stress_pa / strength_pa;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let max_shatter = (stress_ratio.floor() as usize).clamp(1, MAX_IMPACT_SHATTER_VOXELS);

    // Deterministic 6-connected BFS shockwave propagating from impact_voxel.
    let mut shattered = FxHashSet::default();
    let mut queue = VecDeque::new();
    shattered.insert(impact_voxel);
    queue.push_back((impact_voxel, 0usize));

    while let Some((curr, dist)) = queue.pop_front() {
        if shattered.len() >= max_shatter {
            break;
        }
        let next_dist = dist + 1;
        #[allow(clippy::cast_precision_loss)]
        let local_stress = impact_stress_pa / (1.0 + next_dist as f64);
        let mut neighbors = neighbors_6_world(curr);
        neighbors.sort_unstable_by_key(|&wp| world_morton_key(wp));

        for nb in neighbors {
            if shattered.len() >= max_shatter {
                break;
            }
            if shattered.contains(&nb) {
                continue;
            }
            let nb_mat = body.get_voxel_material(nb);
            if nb_mat == 0 {
                continue;
            }
            let nb_strength = voxel_strength_pa(materials, nb_mat);
            if nb_strength > 0.0 && local_stress > nb_strength {
                shattered.insert(nb);
                queue.push_back((nb, next_dist));
            }
        }
    }

    let intact_voxels: Vec<WorldPos> = occupied
        .iter()
        .copied()
        .filter(|wp| !shattered.contains(wp))
        .collect();

    let mut components = partition_voxels_6_connected(&intact_voxels);

    // Each shattered voxel detaches as a single-voxel debris body so total mass and momentum
    // are strictly conserved across the fracture event.
    let mut shattered_sorted: Vec<WorldPos> = shattered.into_iter().collect();
    shattered_sorted.sort_unstable_by_key(|&wp| world_morton_key(wp));
    for wp in shattered_sorted {
        components.push(vec![wp]);
    }

    if components.len() <= 1 {
        return Vec::new();
    }

    build_child_bodies_from_components(body, &components, materials, next_body_id)
}

fn voxel_strength_pa(materials: &MaterialRegistry, material_id: MaterialId) -> f64 {
    let Some(mat) = materials.get(material_id) else {
        return 0.0;
    };
    f64::from(mat.compressive_strength.max(mat.tensile_strength))
}

fn collect_occupied_voxels_morton(body: &VoxelBody) -> Vec<WorldPos> {
    if body.chunks.is_empty() {
        return Vec::new();
    }

    let mut ordered_chunks: Vec<(u128, ChunkCoord, &ChunkData)> = body
        .chunks
        .iter()
        .map(|(&coord, chunk)| (chunk_morton_key(coord), coord, chunk))
        .collect();
    ordered_chunks.sort_unstable_by_key(|(key, _, _)| *key);

    if ordered_chunks.len() >= PARALLEL_CHUNK_THRESHOLD {
        let per_chunk: Vec<Vec<WorldPos>> = ordered_chunks
            .par_iter()
            .map(|&(_, coord, chunk)| collect_chunk_occupied_morton(coord, chunk))
            .collect();
        let total_len = per_chunk.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total_len);
        for chunk_voxels in per_chunk {
            all.extend(chunk_voxels);
        }
        all
    } else {
        let mut all = Vec::new();
        for (_, coord, chunk) in ordered_chunks {
            all.extend(collect_chunk_occupied_morton(coord, chunk));
        }
        all
    }
}

fn collect_chunk_occupied_morton(coord: ChunkCoord, chunk: &ChunkData) -> Vec<WorldPos> {
    let mut voxels = Vec::new();
    for morton in 0..CHUNK_VOLUME {
        let local = local_morton_decode(u16::try_from(morton).expect("chunk volume fits u16"));
        if chunk.material[local.to_index()] != 0 {
            voxels.push(coord.to_world_pos(local));
        }
    }
    voxels
}

fn partition_voxels_6_connected(occupied: &[WorldPos]) -> Vec<Vec<WorldPos>> {
    if occupied.is_empty() {
        return Vec::new();
    }

    let mut index_by_pos = FxHashMap::with_capacity_and_hasher(occupied.len(), FxBuildHasher);
    for (idx, &wp) in occupied.iter().enumerate() {
        index_by_pos.insert(wp, idx);
    }

    let mut uf = UnionFind::new(occupied.len());
    for (idx, &wp) in occupied.iter().enumerate() {
        // Union with positive-direction 6-neighbors (undirected graph, visits every edge once).
        let pos_neighbors = [
            WorldPos {
                x: wp.x + 1,
                y: wp.y,
                z: wp.z,
            },
            WorldPos {
                x: wp.x,
                y: wp.y + 1,
                z: wp.z,
            },
            WorldPos {
                x: wp.x,
                y: wp.y,
                z: wp.z + 1,
            },
        ];
        for nb in pos_neighbors {
            if let Some(&other_idx) = index_by_pos.get(&nb) {
                uf.union(idx, other_idx);
            }
        }
    }

    let mut groups: FxHashMap<usize, Vec<WorldPos>> = FxHashMap::default();
    for (idx, &wp) in occupied.iter().enumerate() {
        groups.entry(uf.find(idx)).or_default().push(wp);
    }

    let mut components: Vec<Vec<WorldPos>> = groups.into_values().collect();
    for comp in &mut components {
        comp.sort_unstable_by_key(|&wp| world_morton_key(wp));
    }
    components.sort_by(|a, b| {
        b.len()
            .cmp(&a.len())
            .then_with(|| world_morton_key(a[0]).cmp(&world_morton_key(b[0])))
    });
    components
}

fn build_child_bodies_from_components(
    parent: &VoxelBody,
    components: &[Vec<WorldPos>],
    materials: &MaterialRegistry,
    next_body_id: &mut u64,
) -> Vec<VoxelBody> {
    let parent_world_com = parent.world_center_of_mass();
    let parent_local_com = parent.center_of_mass;
    let parent_rot = parent.rotation.normalize();
    let parent_vel = parent.velocity;
    let parent_omega = parent.angular_velocity;

    let mut children = Vec::with_capacity(components.len());
    for (comp_idx, voxels) in components.iter().enumerate() {
        let child_id = if comp_idx == 0 {
            parent.id
        } else {
            let id = *next_body_id;
            *next_body_id += 1;
            id
        };

        let mut child = VoxelBody::new(child_id);
        for &wp in voxels {
            let mat = parent.get_voxel_material(wp);
            if mat != 0 {
                child.set_voxel_material(wp, mat);
            }
        }

        child.recompute_mass_properties(materials);
        child.rotation = parent_rot;

        let child_world_com =
            parent_world_com + parent_rot * (child.center_of_mass - parent_local_com);
        child.set_world_center_of_mass(child_world_com);

        let r_child = child_world_com - parent_world_com;
        child.velocity = parent_vel + parent_omega.cross(r_child);
        child.angular_velocity = parent_omega;

        children.push(child);
    }

    children
}

#[inline]
const fn neighbors_6_world(pos: WorldPos) -> [WorldPos; 6] {
    [
        WorldPos {
            x: pos.x + 1,
            y: pos.y,
            z: pos.z,
        },
        WorldPos {
            x: pos.x - 1,
            y: pos.y,
            z: pos.z,
        },
        WorldPos {
            x: pos.x,
            y: pos.y + 1,
            z: pos.z,
        },
        WorldPos {
            x: pos.x,
            y: pos.y - 1,
            z: pos.z,
        },
        WorldPos {
            x: pos.x,
            y: pos.y,
            z: pos.z + 1,
        },
        WorldPos {
            x: pos.x,
            y: pos.y,
            z: pos.z - 1,
        },
    ]
}
