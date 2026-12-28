//! Swept grid contact for translating, grid-aligned voxel fragments.

use std::collections::VecDeque;

use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::terrain::{FallingBody, TerrainCell};
use cosmos_core::voxel::MaterialId;
use cosmos_physics::{DEFAULT_DRAG_COEFFICIENT, GravitySource, MediumSampler, VoxelWorldMedium};
use cosmos_voxel::VoxelWorld;
use rustc_hash::{FxHashMap, FxHashSet};

use super::{
    DVec3, GravityField, TerrainDynamics, can_fall_into, neighbor, read, translate,
    world_pos_to_dvec3,
};

#[expect(
    clippy::cast_possible_truncation,
    reason = "resident chunk coordinates fit within i64"
)]
pub fn floor(pos: DVec3) -> WorldPos {
    let [x, y, z] = pos.floor().to_array().map(|m| m as i64);
    WorldPos { x, y, z }
}

fn centroid(body: &FallingBody) -> DVec3 {
    DVec3::from_array(body.pose.position_m) + DVec3::from_array(body.center_of_mass_m)
}

fn height(body: &FallingBody, gravity: &GravityField) -> f64 {
    let center = centroid(body);
    gravity
        .dominant_source(center)
        .map_or(0.0, |source| source.altitude_m(center))
}

struct MovingSupport {
    origin: DVec3,
    velocity: DVec3,
}

struct Sweep<'a> {
    world: &'a VoxelWorld,
    materials: &'a MaterialRegistry,
    source: &'a GravitySource,
    moving: &'a FxHashMap<WorldPos, MovingSupport>,
    dt: f64,
}

impl Sweep<'_> {
    fn velocity(&self, body: &FallingBody) -> DVec3 {
        let medium = VoxelWorldMedium::new(self.world, self.materials, DVec3::ZERO);
        let mut mass = 0.0;
        let mut displaced = 0.0;
        let origin = DVec3::from_array(body.pose.position_m) + DVec3::splat(0.5);
        for cell in body.cells.iter() {
            let center = origin + world_pos_to_dvec3(cell.pos);
            // Each voxel occupies one cubic metre.
            mass += f64::from(self.materials[cell.voxel.material].density);
            displaced += medium.sample_medium(center).density_kg_m3;
        }
        let gravity = self.source.acceleration_at(centroid(body));
        let velocity = DVec3::from_array(body.pose.velocity_m_s);
        let buoyant = gravity * (1.0 - displaced / mass);
        // Integrate quadratic drag implicitly so a fast water entry cannot
        // reverse the velocity in a single step.
        let free = velocity + buoyant * self.dt;
        free / (0.5 * DEFAULT_DRAG_COEFFICIENT * displaced / mass * free.length())
            .mul_add(self.dt, 1.0)
    }

    /// Visit every cell crossed by the leading face, including substeps
    /// spanning more than a metre. Transverse axes follow voxel centres.
    fn advance(&self, body: &mut FallingBody) -> Option<WorldPos> {
        let start = DVec3::from_array(body.pose.position_m);
        let velocity = self.velocity(body);
        let delta = (DVec3::from_array(body.pose.velocity_m_s) + velocity) * (0.5 * self.dt);
        let up = Direction::radial_up(floor(self.source.center), floor(centroid(body)));
        let (x, y, z) = up.offset();
        let normal = DVec3::new(f64::from(x), f64::from(y), f64::from(z));
        let front = start + (DVec3::ONE - normal) * 0.5;
        let base = floor(front);
        let frac = (front - world_pos_to_dvec3(base)).to_array();
        let mut next = start + delta;
        let mut speed = velocity;
        for (grid, _) in base.ray_intervals(frac, delta.to_array()) {
            for cell in body.cells.iter() {
                let pos = translate(grid, cell.pos);
                // Never turn unstreamed terrain into vacuum or allocate an
                // empty chunk there. Resume with the same momentum on load.
                self.world.get_chunk(pos.to_chunk_and_local().0)?;
                if !can_fall_into(cell.voxel, self.world.get_voxel(pos), self.materials) {
                    return Some(neighbor(grid, up));
                }
                if let Some(support) = self.moving.get(&pos) {
                    let clearance =
                        (next + world_pos_to_dvec3(cell.pos) - support.origin).dot(normal);
                    if clearance < 1.0 {
                        next += normal * (1.0 - clearance);
                        let relative = (speed - support.velocity).dot(normal);
                        speed -= normal * relative.min(0.0);
                    }
                }
            }
        }
        body.pose.position_m = next.to_array();
        body.pose.velocity_m_s = speed.to_array();
        None
    }

    /// Reserve the complete landing against a read-only snapshot. Neither
    /// the grid nor the fragment changes if the available space is too small.
    fn displacement(
        &self,
        placed: &FxHashSet<WorldPos>,
        body: &FallingBody,
        grid: WorldPos,
    ) -> Option<Vec<TerrainCell>> {
        let mut seen = FxHashSet::default();
        let mut displaced = Vec::new();
        for (&cell, pos) in body.cells.iter().zip(target_cells(body, grid)) {
            self.world.get_chunk(pos.to_chunk_and_local().0)?;
            let old = read(self.world, placed, pos);
            if self.moving.contains_key(&pos)
                || !can_fall_into(cell.voxel, old.voxel, self.materials)
            {
                return None;
            }
            seen.insert(pos);
            if !old.voxel.is_vacuum() || old.latent_heat_j != 0.0 || old.placed {
                displaced.push(old);
            }
        }
        if displaced.is_empty() {
            return Some(displaced);
        }

        let mut visit = |pos: WorldPos| {
            if !seen.insert(pos) || self.moving.contains_key(&pos) {
                return None;
            }
            self.world.get_chunk(pos.to_chunk_and_local().0)?;
            let cell = read(self.world, placed, pos);
            (cell.voxel.material == 0).then_some(cell)
        };

        // A falling shape can still overlap its starting volume. Prefer
        // whole vacancies there before mixing any partial cells.
        let sources = target_cells(body, body.origin);
        let fringe =
            target_cells(body, grid).flat_map(|pos| Direction::all().map(|dir| neighbor(pos, dir)));
        let mut vacancies = Vec::new();
        let mut frontier = VecDeque::new();
        for cell in sources.chain(fringe).filter_map(&mut visit) {
            if vacant(&cell) {
                vacancies.push(cell.pos);
                if vacancies.len() == displaced.len() {
                    break;
                }
            } else if cell.voxel.fluid_level > 0 {
                frontier.push_back(cell);
            }
        }

        let mut count = displaced.len();
        if vacancies.len() < count {
            // In a refilled column the free surface may be several chunks
            // away. Propagate pressure through resident fluid, visiting the
            // upward neighbour first, then around any overhang.
            let mut packing = Packing::default();
            for cell in displaced {
                packing.push(cell, self.materials);
            }
            count = packing.cells.len();
            // Exhaust the immediate receivers before looking for distant space.
            if vacancies.len() < count {
                for &cell in &frontier {
                    if can_combine(&cell, self.materials) && packing.push(cell, self.materials) {
                        vacancies.push(cell.pos);
                        if vacancies.len() == count {
                            break;
                        }
                    }
                }
            }
            let center = floor(self.source.center);
            while vacancies.len() < count {
                let cell = frontier.pop_front()?;
                let up = Direction::radial_up(center, cell.pos);
                for dir in Direction::all() {
                    let Some(next) = visit(neighbor(cell.pos, dir)) else {
                        continue;
                    };
                    if vacant(&next)
                        || (can_combine(&next, self.materials)
                            && packing.push(next, self.materials))
                    {
                        vacancies.push(next.pos);
                        if vacancies.len() == count {
                            break;
                        }
                    }
                    if next.voxel.fluid_level > 0 {
                        if dir == up {
                            frontier.push_front(next);
                        } else {
                            frontier.push_back(next);
                        }
                    }
                }
            }
            displaced = packing.cells;
        }
        // Only displaced cells need new positions. Partially filled receivers
        // already carry their original grid coordinates.
        for (cell, pos) in displaced[..count].iter_mut().zip(vacancies) {
            cell.pos = pos;
        }
        displaced.retain(|cell| read(self.world, placed, cell.pos) != *cell);
        Some(displaced)
    }
}

impl TerrainDynamics {
    pub(crate) fn begin_tick(&mut self) {
        self.landed_grains.clear();
        self.stepped |= !self.motion.bodies.is_empty();
        for body in &mut self.motion.bodies {
            body.pose.previous_position_m = body.pose.position_m;
        }
    }

    pub(crate) fn advance(
        &mut self,
        world: &mut VoxelWorld,
        materials: &MaterialRegistry,
        gravity: &GravityField,
        dt: f64,
    ) {
        if self.motion.bodies.is_empty() {
            return;
        }
        let mut bodies = std::mem::take(&mut self.motion.bodies);
        bodies.sort_by(|a, b| height(a, gravity).total_cmp(&height(b, gravity)));
        let mut moving = FxHashMap::default();
        bodies.retain_mut(|body| {
            let Some(source) = gravity.dominant_source(centroid(body)) else {
                return true;
            };
            let sweep = Sweep {
                world,
                materials,
                source,
                moving: &moving,
                dt,
            };
            if let Some(grid) = sweep.advance(body)
                && let Some(displaced) = sweep.displacement(&self.placed, body, grid)
            {
                for cell in displaced {
                    self.write_cell(world, cell);
                }
                for (&cell, pos) in body.cells.iter().zip(target_cells(body, grid)) {
                    if materials[cell.voxel.material].granular {
                        self.landed_grains.insert(pos);
                    }
                    self.write_cell(world, TerrainCell { pos, ..cell });
                }
                if body.pose.id <= self.last_sent {
                    self.retired.push(body.pose.id);
                }
                return false;
            }
            let origin = DVec3::from_array(body.pose.position_m);
            for cell in body.cells.iter() {
                let p = origin + world_pos_to_dvec3(cell.pos);
                moving.insert(
                    floor(p + DVec3::splat(0.5)),
                    MovingSupport {
                        origin: p,
                        velocity: DVec3::from_array(body.pose.velocity_m_s),
                    },
                );
            }
            true
        });
        bodies.sort_unstable_by_key(|body| body.pose.id);
        self.motion.bodies = bodies;
    }
}

fn vacant(cell: &TerrainCell) -> bool {
    !cell.placed && cell.latent_heat_j == 0.0 && cell.voxel.is_vacuum()
}

fn can_combine(cell: &TerrainCell, materials: &MaterialRegistry) -> bool {
    !cell.placed
        && cell.latent_heat_j == 0.0
        && cell.voxel.material == 0
        && cell.voxel.fluid_level > 0
        && cell.voxel.fluid_level < u8::MAX
        && cell.voxel.fluid_type != 0
        && materials.get(cell.voxel.fluid_type).is_some()
}

/// Only one unfilled receiver per species and phase is needed. A successful
/// merge empties the incoming cell or fills the previous receiver.
#[derive(Default)]
struct Packing {
    cells: Vec<TerrainCell>,
    partial: FxHashMap<(MaterialId, bool), usize>,
}

impl Packing {
    /// Returns true if the cell's entire contents fit into an earlier cell.
    fn push(&mut self, mut cell: TerrainCell, materials: &MaterialRegistry) -> bool {
        if can_combine(&cell, materials) {
            let species = cell.voxel.fluid_type;
            let phase = |v| {
                (
                    species,
                    cosmos_simulate::fluid::is_gas_voxel(v, species, materials),
                )
            };
            let key = phase(cell.voxel);
            if let Some(index) = self.partial.remove(&key) {
                let receiver = &mut self.cells[index].voxel;
                cosmos_simulate::fluid::transfer_fluid(
                    &mut cell.voxel,
                    receiver,
                    u8::MAX,
                    materials,
                );
                if receiver.fluid_level < u8::MAX {
                    // The new temperature and pressure set the next boiling point.
                    self.partial.insert(phase(*receiver), index);
                }
                if cell.voxel.is_vacuum() {
                    return true;
                }
            }
            self.partial.insert(phase(cell.voxel), self.cells.len());
        }
        self.cells.push(cell);
        false
    }
}

pub fn occupied_positions(body: &FallingBody) -> impl Iterator<Item = WorldPos> + '_ {
    target_cells(
        body,
        floor(DVec3::from_array(body.pose.position_m) + DVec3::splat(0.5)),
    )
}

fn target_cells(body: &FallingBody, grid: WorldPos) -> impl Iterator<Item = WorldPos> + '_ {
    body.cells.iter().map(move |cell| translate(grid, cell.pos))
}
