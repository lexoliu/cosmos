//! Pulling the player capsule over the lip of a bank.

use super::{
    AUTO_STEP_MAX_HEIGHT_M, CLIMB_SPEED_MPS, Immersion, PLAYER_CAPSULE_RADIUS_M, PLAYER_HEIGHT_M,
    SOLID_EPSILON, capsule_hit, intersects_solid_capsule, is_solid_voxel, normalise_pos,
    relative_position_m,
};
use cosmos_core::{coord::WorldPos, material::MaterialRegistry};
use cosmos_voxel::VoxelWorld;
use glam::{DVec3, Vec3};

/// Keep the original handhold as the feet clear the water. A new stroke
/// cannot start further up the same wall once buoyancy stops.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ShoreClimb(Option<Grip>);

#[derive(Debug, Clone, Copy, PartialEq)]
struct Grip {
    support: WorldPos,
    top: DVec3,
    inward: DVec3,
    needs_stroke: bool,
}

impl ShoreClimb {
    /// No handhold at spawn.
    #[must_use]
    pub const fn new() -> Self {
        Self(None)
    }

    /// A swimmer must stroke up to grip a bank. A wader can push off
    /// the bed with just forward input. Use the same (tangent, vertical)
    /// inputs as for swimming. A failed grip releases the player to
    /// buoyancy or gravity in the same substep.
    #[must_use]
    pub fn advance(
        &mut self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        feet: (WorldPos, Vec3),
        water: Immersion,
        (effort, vertical): (DVec3, f64),
        dt: f64,
    ) -> Option<(WorldPos, Vec3)> {
        let held = self.0.take();
        if effort == DVec3::ZERO || vertical < 0.0 || water.eye_underwater() {
            return None;
        }
        let step = effort.clamp_length_max(1.0) * (CLIMB_SPEED_MPS * dt);
        let (cell, offset) = feet;
        let up = water.up;
        let grip = if let Some(previous) = held {
            if (previous.needs_stroke && vertical <= 0.0)
                || !is_solid_voxel(world, materials, previous.support)
            {
                return None;
            }
            previous
        } else {
            if !water.swimming() {
                return None;
            }
            // Probe parallel to the free surface. On a slope the tangent
            // could hit the bed before the face we are reaching for.
            let top = face_axis(up);
            let reach = step.reject_from_normalized(top);
            let (v, o) = normalise_pos(cell, offset.as_dvec3() + reach);
            let (mut support, separation) = capsule_hit(world, materials, v, o, up)?;
            if vertical <= 0.0 {
                let (v, o) = normalise_pos(cell, offset.as_dvec3() - top * (2.0 * SOLID_EPSILON));
                let (_, floor) = capsule_hit(world, materials, v, o, up)?;
                if floor.normalize_or_zero().dot(up) < super::SUPPORT_COS {
                    return None;
                }
            }
            let side = -separation.reject_from_normalized(top);
            if side == DVec3::ZERO {
                return None;
            }
            let inward = face_axis(side);
            let wet = water.fraction * PLAYER_HEIGHT_M * up.dot(top);
            // Measure a single riser from the free surface, not from the
            // submerged soles. Require a reachable lip, even in deep water.
            loop {
                let centre = relative_position_m(cell, offset, support) - DVec3::splat(0.5);
                let edge = 0.5 - centre.dot(top);
                if edge > wet + AUTO_STEP_MAX_HEIGHT_M + SOLID_EPSILON
                    || (vertical <= 0.0 && edge > AUTO_STEP_MAX_HEIGHT_M)
                    || edge > super::PLAYER_EYE_HEIGHT_M * up.dot(top)
                {
                    return None;
                }
                let (above, _) = normalise_pos(support, DVec3::splat(0.5) + top);
                if !is_solid_voxel(world, materials, above) {
                    break;
                }
                support = above;
            }
            Grip {
                support,
                top,
                inward,
                needs_stroke: vertical > 0.0,
            }
        };
        let Grip {
            support,
            top,
            inward,
            ..
        } = grip;
        if step.dot(inward) <= 0.0 {
            return None;
        }

        // The lowest sphere of a tilted capsule rests one radius above the
        // supporting plane. Move it onto the face before releasing the grip.
        let sole = relative_position_m(cell, offset, support) + up * PLAYER_CAPSULE_RADIUS_M
            - DVec3::splat(0.5);
        let rise = (0.5 + PLAYER_CAPSULE_RADIUS_M + SOLID_EPSILON - sole.dot(top)).max(0.0);
        let across = (PLAYER_CAPSULE_RADIUS_M - 0.5 - sole.dot(inward)).max(0.0);
        let raised = top * rise;
        let landing = raised + inward * across;
        let pose = |delta| normalise_pos(cell, offset.as_dvec3() + delta);
        let blocked = |delta| {
            let (v, o) = pose(delta);
            intersects_solid_capsule(world, materials, v, o, up)
        };
        // Reject low ceilings over either side of the lip before committing
        // to a lift. Recheck the actual step as the terrain can change.
        if blocked(raised) || blocked(landing) || !blocked(landing - top * (2.0 * SOLID_EPSILON)) {
            return None;
        }
        let travel = step.length();
        let delta = if travel < rise {
            top * travel
        } else {
            raised + inward * (travel - rise).min(across)
        };
        if blocked(delta) {
            return None;
        }
        if travel < rise + across {
            self.0 = Some(grip);
        }
        Some(pose(delta))
    }
}

fn face_axis(vector: DVec3) -> DVec3 {
    let axis = vector.abs().max_position();
    DVec3::AXES[axis] * vector[axis].signum()
}
