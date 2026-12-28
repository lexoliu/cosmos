//! Structural connectivity follows stems. Touching foliage cannot transmit
//! the weight of one tree into its neighbour.

use std::collections::VecDeque;

use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::voxel::MaterialId;
use cosmos_physics::{VoxelBody, fracture_body_components};
use cosmos_planet::VegetationRegistry;
use cosmos_voxel::VoxelWorld;
use rustc_hash::FxHashSet;

use super::neighbor;

#[derive(Debug)]
pub struct TreeMaterials {
    wood: FxHashSet<MaterialId>,
    leaves: FxHashSet<MaterialId>,
    ground: FxHashSet<MaterialId>,
}

fn neighbors(pos: WorldPos) -> [WorldPos; 6] {
    Direction::all().map(|dir| neighbor(pos, dir))
}

impl TreeMaterials {
    pub(crate) fn new(vegetation: &VegetationRegistry, materials: &MaterialRegistry) -> Self {
        let wood: FxHashSet<_> = vegetation.iter().map(|tree| tree.trunk_material).collect();
        let leaves: FxHashSet<_> = vegetation
            .iter()
            .map(|tree| tree.leaf_material)
            .filter(|&id| id != 0)
            .collect();
        let ground = materials
            .iter()
            .filter_map(|(id, _, def)| {
                (id != 0
                    && def.phase_at_293k == Phase::Solid
                    && !wood.contains(&id)
                    && !leaves.contains(&id))
                .then_some(id)
            })
            .collect();
        Self {
            wood,
            leaves,
            ground,
        }
    }

    pub(crate) fn is_wood(&self, material: MaterialId) -> bool {
        self.wood.contains(&material)
    }

    pub(super) fn sever(
        &self,
        world: &VoxelWorld,
        placed: &FxHashSet<WorldPos>,
        center: WorldPos,
        cut: WorldPos,
        previous: MaterialId,
    ) -> Vec<Vec<WorldPos>> {
        let wood = |p| self.is_wood(world.get_voxel(p).material) && !placed.contains(&p);
        let mut pending = if self.is_wood(previous) {
            neighbors(cut).to_vec()
        } else {
            vec![neighbor(cut, Direction::radial_up(center, cut))]
        };
        // Use the same union-find fracture order as any other voxel body.
        // A cut can leave several limbs attached to one grounded trunk.
        let mut stems = VoxelBody::new(0);
        while let Some(pos) = pending.pop() {
            if wood(pos) && !stems.has_solid_voxel(pos) {
                stems.set_voxel_material(pos, world.get_voxel(pos).material);
                pending.extend(neighbors(pos));
            }
        }
        let mut severed = VoxelBody::new(0);
        let mut tips = Vec::new();
        for group in fracture_body_components(&stems) {
            let rooted = group.iter().any(|&p| {
                let below = neighbor(p, Direction::radial_up(center, p).opposite());
                // A root extending into a nonresident chunk has unknown support.
                world.get_chunk(below.to_chunk_and_local().0).is_none()
                    || self.ground.contains(&world.get_voxel(below).material)
                    || placed.contains(&below)
            });
            if !rooted {
                for p in group {
                    severed.set_voxel_material(p, world.get_voxel(p).material);
                    tips.push(p);
                }
            }
        }

        // Include a cap consisting of leaves alone above the last segment.
        tips.push(cut);
        self.assign_leaves(world, placed, &tips, &mut severed);
        fracture_body_components(&severed)
    }

    fn assign_leaves(
        &self,
        world: &VoxelWorld,
        placed: &FxHashSet<WorldPos>,
        tips: &[WorldPos],
        severed: &mut VoxelBody,
    ) {
        let mut frontier: Vec<_> = tips.iter().copied().flat_map(neighbors).collect();
        let mut foliage = FxHashSet::default();
        let mut anchored = VecDeque::new();
        let mut free = VecDeque::new();
        while let Some(p) = frontier.pop() {
            if placed.contains(&p)
                || !self.leaves.contains(&world.get_voxel(p).material)
                || !foliage.insert(p)
            {
                continue;
            }
            for q in neighbors(p) {
                if severed.has_solid_voxel(q) {
                    free.push_back((p, true));
                } else if self.is_wood(world.get_voxel(q).material) || placed.contains(&q) {
                    anchored.push_back((p, false));
                } else {
                    frontier.push(q);
                }
            }
        }

        // Two simultaneous breadth-first waves. Anchored paths win ties.
        // Leaves with no path to either kind of stem fall on their own.
        anchored.append(&mut free);
        while let Some((p, falls)) = anchored.pop_front() {
            if !foliage.remove(&p) {
                continue;
            }
            if falls {
                severed.set_voxel_material(p, world.get_voxel(p).material);
            }
            anchored.extend(neighbors(p).map(|q| (q, falls)));
        }
        for p in foliage {
            severed.set_voxel_material(p, world.get_voxel(p).material);
        }
    }
}
