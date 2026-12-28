//! Fixed-step detachment, flight and deposition of voxel terrain.
//!
//! The static grid owns a cell until detachment. In flight only the immutable
//! shape owns its state. A single ordered edit publishes the reverse transfer.

mod crown;
mod flight;

pub(crate) use flight::{floor, occupied_positions};

#[cfg(test)]
mod tests;

use std::sync::Arc;

use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::terrain::{FallingBody, FallingPose, FallingTerrain, TerrainCell, TerrainUpdate};
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_physics::{GravityField, VoxelBody};
use cosmos_simulate::granular::can_fall_into;
use cosmos_voxel::VoxelWorld;
use glam::DVec3;
use rustc_hash::FxHashSet;

use crate::simulation::world_pos_to_dvec3;

fn neighbor(pos: WorldPos, direction: Direction) -> WorldPos {
    direction.surface_offset(pos, 0, 1, 0)
}

const fn translate(base: WorldPos, offset: WorldPos) -> WorldPos {
    WorldPos {
        x: base.x + offset.x,
        y: base.y + offset.y,
        z: base.z + offset.z,
    }
}

const fn local(pos: WorldPos, origin: WorldPos) -> WorldPos {
    WorldPos {
        x: pos.x - origin.x,
        y: pos.y - origin.y,
        z: pos.z - origin.z,
    }
}

fn drain_positions(changed: &mut Vec<(WorldPos, Voxel)>) -> impl Iterator<Item = WorldPos> + '_ {
    changed.sort_unstable_by_key(|(p, _)| (p.x, p.y, p.z));
    changed.dedup_by_key(|(pos, _)| *pos);
    changed.drain(..).map(|(pos, _)| pos)
}

fn read(world: &VoxelWorld, placed: &FxHashSet<WorldPos>, pos: WorldPos) -> TerrainCell {
    TerrainCell {
        pos,
        voxel: world.get_voxel(pos),
        latent_heat_j: world.latent_heat_j(pos),
        placed: placed.contains(&pos),
    }
}

fn write(world: &mut VoxelWorld, placed: &mut FxHashSet<WorldPos>, cell: TerrainCell) -> Voxel {
    let previous = world.set_voxel(cell.pos, cell.voxel);
    if world.latent_heat_j(cell.pos).to_bits() != cell.latent_heat_j.to_bits() {
        world.set_latent_heat_j(cell.pos, cell.latent_heat_j);
    }
    if cell.placed {
        placed.insert(cell.pos);
    } else {
        placed.remove(&cell.pos);
    }
    previous
}

/// Authoritative terrain ownership and motion. No presentation state lives here.
#[derive(Debug)]
pub struct TerrainDynamics {
    trees: crown::TreeMaterials,
    /// Player-placed cells still belonging to the static grid.
    pub placed: FxHashSet<WorldPos>,
    motion: FallingTerrain,
    changed: Vec<(WorldPos, Voxel)>,
    last_sent: u64,
    stepped: bool,
    // A deposited grain has already moved in this tick's physics substeps.
    landed_grains: FxHashSet<WorldPos>,
    retired: Vec<u64>,
}

impl TerrainDynamics {
    pub(crate) fn new(
        materials: &MaterialRegistry,
        vegetation: &cosmos_planet::VegetationRegistry,
    ) -> Self {
        Self {
            trees: crown::TreeMaterials::new(vegetation, materials),
            placed: FxHashSet::default(),
            motion: FallingTerrain::default(),
            changed: Vec::new(),
            last_sent: 0,
            stepped: false,
            landed_grains: FxHashSet::default(),
            retired: Vec::new(),
        }
    }

    /// Deterministic order for checkpoints and world digests.
    #[must_use]
    pub fn placed_positions(&self) -> Vec<WorldPos> {
        let mut positions: Vec<_> = self.placed.iter().copied().collect();
        positions.sort_unstable_by_key(|p| (p.x, p.y, p.z));
        positions
    }

    /// True if placing a unit cube here would intersect a moving cell.
    #[must_use]
    pub fn occupies(&self, pos: WorldPos) -> bool {
        let p = world_pos_to_dvec3(pos);
        self.motion.bodies.iter().any(|body| {
            let local = p - DVec3::from_array(body.pose.position_m);
            body.cells.iter().any(|cell| {
                (local - world_pos_to_dvec3(cell.pos))
                    .abs()
                    .cmplt(DVec3::ONE)
                    .all()
            })
        })
    }

    pub(crate) fn swap(
        &mut self,
        (from, source): (WorldPos, Voxel),
        (to, target): (WorldPos, Voxel),
    ) -> bool {
        if self.landed_grains.contains(&from) || self.occupies(to) {
            return false;
        }
        let was_placed = self.placed.remove(&from);
        if self.placed.remove(&to) {
            self.placed.insert(from);
        }
        if was_placed {
            self.placed.insert(to);
        }
        self.changed.extend([(from, source), (to, target)]);
        true
    }

    /// Motion to persist alongside the static grid.
    #[must_use]
    pub const fn motion(&self) -> &FallingTerrain {
        &self.motion
    }

    /// Replace motion on world load, discarding the previous world's pending events.
    pub fn restore(&mut self, motion: FallingTerrain) {
        self.motion = motion;
        self.landed_grains.clear();
        self.discard_update();
    }

    /// End the local tick without materialising a network frame when no client listens.
    pub fn discard_update(&mut self) {
        self.changed.clear();
        self.retired.clear();
        self.last_sent = self.motion.last_id;
        self.stepped = false;
    }

    /// Previous state for each write, in simulation order.
    pub(crate) fn changes(&self) -> &[(WorldPos, Voxel)] {
        &self.changed
    }

    /// One snapshot for a newly connected observer.
    #[must_use]
    pub fn initial_update(&self) -> Option<TerrainUpdate> {
        (!self.motion.bodies.is_empty()).then(|| TerrainUpdate {
            spawned: self.motion.bodies.clone(),
            ..TerrainUpdate::default()
        })
    }

    pub(crate) fn record_edit(&mut self, pos: WorldPos, previous: Voxel) {
        self.changed.push((pos, previous));
    }

    /// Consumers that already publish full shape snapshots only need the grid.
    pub(crate) fn drain_edits(&mut self) -> impl Iterator<Item = WorldPos> + '_ {
        self.retired.clear();
        self.stepped = false;
        self.last_sent = self.motion.last_id;
        drain_positions(&mut self.changed)
    }

    /// Publish the final grid value once per edited cell. New shapes and
    /// retirements always travel in the same update as their terrain edits.
    pub fn take_update(&mut self, world: &VoxelWorld) -> Option<TerrainUpdate> {
        let stepped = std::mem::take(&mut self.stepped);
        if self.changed.is_empty() && self.retired.is_empty() && !stepped {
            return None;
        }
        let mut frame = TerrainUpdate {
            settled: std::mem::take(&mut self.retired),
            ..TerrainUpdate::default()
        };
        for body in &self.motion.bodies {
            if body.pose.id > self.last_sent {
                frame.spawned.push(body.clone());
            } else if stepped {
                frame.moved.push(body.pose);
            }
        }
        self.last_sent = self.motion.last_id;
        frame.edits = drain_positions(&mut self.changed)
            .map(|pos| read(world, &self.placed, pos))
            .collect();
        Some(frame)
    }

    /// Apply an ordered remote snapshot without advancing physics.
    pub fn apply_update(&mut self, world: &mut VoxelWorld, frame: &TerrainUpdate) {
        for &cell in &frame.edits {
            write(world, &mut self.placed, cell);
        }
        let bodies = &mut self.motion.bodies;
        if !frame.settled.is_empty() {
            let retired: FxHashSet<_> = frame.settled.iter().copied().collect();
            bodies.retain(|body| !retired.contains(&body.pose.id));
        }
        for body in &frame.spawned {
            let id = body.pose.id;
            self.motion.last_id = self.motion.last_id.max(id);
            match bodies.binary_search_by_key(&id, |b| b.pose.id) {
                Ok(index) => bodies[index] = body.clone(),
                Err(index) => bodies.insert(index, body.clone()),
            }
        }
        for &pose in &frame.moved {
            if let Ok(index) = bodies.binary_search_by_key(&pose.id, |b| b.pose.id) {
                bodies[index].pose = pose;
            }
        }
    }

    /// Re-evaluate support immediately after a solid is removed or placed.
    pub(crate) fn edit(
        &mut self,
        world: &mut VoxelWorld,
        materials: &MaterialRegistry,
        center: WorldPos,
        pos: WorldPos,
        previous: MaterialId,
    ) {
        let voxel = world.get_voxel(pos);
        if previous == voxel.material {
            return;
        }
        let up = Direction::radial_up(center, pos);
        if materials.get(voxel.material).is_some_and(|m| m.granular) {
            self.detach_column(world, materials, center, pos);
        }
        if previous == 0 {
            return;
        }
        let above = neighbor(pos, up);
        self.detach_column(world, materials, center, above);
        let trunk = world.get_voxel(above).material;
        if self.trees.is_wood(previous)
            || (self.trees.is_wood(trunk) && !self.placed.contains(&above))
        {
            for part in self.trees.sever(world, &self.placed, center, pos, previous) {
                self.detach(world, materials, &part);
                for cell in part {
                    let high = neighbor(cell, Direction::radial_up(center, cell));
                    self.detach_column(world, materials, center, high);
                }
            }
        }
    }

    fn detach_column(
        &mut self,
        world: &mut VoxelWorld,
        materials: &MaterialRegistry,
        center: WorldPos,
        mut pos: WorldPos,
    ) {
        loop {
            let voxel = world.get_voxel(pos);
            if !materials
                .get(voxel.material)
                .is_some_and(|def| def.granular)
            {
                return;
            }
            let up = Direction::radial_up(center, pos);
            let below = neighbor(pos, up.opposite());
            if world.get_chunk(below.to_chunk_and_local().0).is_none()
                || !can_fall_into(voxel, world.get_voxel(below), materials)
            {
                return;
            }
            self.detach(world, materials, &[pos]);
            pos = neighbor(pos, up);
        }
    }

    fn detach(
        &mut self,
        world: &mut VoxelWorld,
        materials: &MaterialRegistry,
        points: &[WorldPos],
    ) {
        let origin = points
            .iter()
            .copied()
            .reduce(|a, b| WorldPos {
                x: a.x.min(b.x),
                y: a.y.min(b.y),
                z: a.z.min(b.z),
            })
            .expect("a connected component contains at least one cell");
        self.motion.last_id += 1;
        let id = self.motion.last_id;
        let cells: Arc<[TerrainCell]> = points
            .iter()
            .map(|&pos| {
                let mut cell = read(world, &self.placed, pos);
                self.write_cell(
                    world,
                    TerrainCell {
                        pos,
                        voxel: Voxel::VACUUM,
                        latent_heat_j: 0.0,
                        placed: false,
                    },
                );
                cell.pos = local(pos, origin);
                cell
            })
            .collect();
        // A unit cube has an exact centre and needs no 32³ chunk allocation.
        let center_of_mass_m = if cells.len() == 1 {
            [0.5; 3]
        } else {
            VoxelBody::from_terrain_cells(id, &cells)
                .ensure_mass_properties(materials)
                .center_of_mass
                .to_array()
        };
        let position_m = world_pos_to_dvec3(origin).to_array();
        self.motion.bodies.push(FallingBody {
            origin,
            cells,
            center_of_mass_m,
            pose: FallingPose {
                id,
                position_m,
                previous_position_m: position_m,
                velocity_m_s: [0.; 3],
            },
        });
    }

    fn write_cell(&mut self, world: &mut VoxelWorld, cell: TerrainCell) {
        let previous = write(world, &mut self.placed, cell);
        self.record_edit(cell.pos, previous);
    }
}
