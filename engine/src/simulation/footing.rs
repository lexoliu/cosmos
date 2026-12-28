//! Discrete player movement shared by the server, prediction and replay.

use cosmos_core::{coord::WorldPos, direction::Direction, material::MaterialRegistry};
use cosmos_voxel::VoxelWorld;
use glam::DVec3;

use super::{AuthoritativeSimulation, world_pos_to_dvec3};
use crate::player_sim::{body::Immersion, is_solid_voxel, normalise_pos};

impl AuthoritativeSimulation {
    /// Resolve one cardinal player input to a supported feet cell.
    /// The entire sweep must be resident, including the space above a riser.
    /// An obstructed step still consumes its input tick.
    #[must_use]
    pub fn player_step(
        &self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        from: WorldPos,
        direction: Direction,
    ) -> Option<WorldPos> {
        let source = self
            .terrain_gravity
            .dominant_source(world_pos_to_dvec3(from) + DVec3::splat(0.5))?;
        let up = Direction::radial_up(crate::terrain::floor(source.center), from);
        let above = |pos| up.surface_offset(pos, 0, 1, 0);
        let below = |pos| up.surface_offset(pos, 0, -1, 0);
        let clear = |pos: WorldPos| {
            world.get_chunk(pos.to_chunk_and_local().0).is_some()
                && !self.terrain.occupies(pos)
                && !is_solid_voxel(world, materials, pos)
        };
        let solid = |pos| is_solid_voxel(world, materials, pos);
        let water = |pos| {
            let (x, y, z) = up.offset();
            let axis = glam::IVec3::new(x, y, z).as_dvec3();
            let (base, offset) = normalise_pos(pos, (1.0 - axis) * 0.5);
            Immersion::sample(world, materials, base, offset, axis)
        };
        let liquid = |pos| Immersion::liquid_height(&world.get_voxel(pos), materials).is_some();
        // Even a thin top layer can be the surface of a deep column. Grid
        // positions cannot represent the submerged fraction of a metre.
        let supported = |pos| {
            solid(below(pos)) || (liquid(pos) && (liquid(below(pos)) || water(pos).swimming()))
        };
        let next = direction.surface_offset(from, 0, 1, 0);
        if !clear(from) || !clear(above(from)) {
            return None;
        }

        if direction == up || direction == up.opposite() {
            // A stroke may reach the top liquid cell, never a flight step in air.
            return (liquid(from) && liquid(next) && clear(next) && clear(above(next)))
                .then_some(next);
        }

        // Both a level stride and a descent must pass the head through the
        // neighbouring column before the feet can settle on its floor.
        if !clear(above(next)) {
            return None;
        }
        if solid(next) {
            // Lift before crossing. Check both sides of the lip so that a
            // ceiling over the swimmer blocks climbing even on an open bank.
            return (supported(from) && clear(above(above(from))) && clear(above(above(next))))
                .then_some(above(next));
        }
        if !clear(next) {
            return None;
        }
        if supported(next) {
            return Some(next);
        }
        let lower = below(next);
        (clear(lower) && supported(lower)).then_some(lower)
    }
}
