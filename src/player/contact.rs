//! Capsule contact and support in the player's radial frame.

use cosmos_core::material::MaterialRegistry;
use cosmos_engine::player_sim::{
    body::{PLAYER_CAPSULE_RADIUS_M, solid_capsule_contact},
    normalise_pos,
};
use cosmos_voxel::VoxelWorld;
use glam::Vec3;

use super::PlayerBody;

pub(super) struct Terrain<'a> {
    pub world: &'a VoxelWorld,
    pub materials: &'a MaterialRegistry,
    pub gravity: &'a super::GravityContext,
}

// Resolve a metre to within 1/65536 m, well below the scale of a pixel.
const CONTACT_STEPS: usize = 16;
const CONTACT_MARGIN: f32 = 1.0 / 65536.0;
// A face normal along the dominant radial component has cos(theta) >= 1/sqrt(3).
const SUPPORT_COS: f32 = 0.577_350_26;
// A new chunk can arrive around the player. Search up to two chunk heights.
const EMERGENCE_RANGE: usize = 2 * cosmos_core::coord::CHUNK_SIZE;

impl PlayerBody {
    fn translated(&self, delta: Vec3) -> Self {
        let (voxel, offset) = normalise_pos(self.voxel, self.offset.as_dvec3() + delta.as_dvec3());
        Self {
            voxel,
            offset,
            ..*self
        }
    }

    pub(super) fn intersects(&self, terrain: &Terrain<'_>) -> bool {
        self.overlap(terrain).is_some()
    }

    fn overlap(&self, terrain: &Terrain<'_>) -> Option<Vec3> {
        solid_capsule_contact(
            terrain.world,
            terrain.materials,
            self.voxel,
            self.offset,
            // A pose clear with the previous orientation can put the head
            // inside a wall once up rotates. Validate the orientation the
            // next substep will actually start with, including during bisection.
            terrain
                .gravity
                .local_up(self.world_position_dvec3())
                .as_dvec3()
                .normalize(),
        )
        .map(glam::DVec3::as_vec3)
    }

    // Both endpoints are displacements from the same split-coordinate origin.
    // Keep the last *tested* free pose even when rounding lands on a voxel seam.
    fn contact(&self, terrain: &Terrain<'_>, clear: Vec3, blocked: Vec3) -> Vec3 {
        self.contact_plane(terrain, clear, blocked).0
    }

    fn contact_plane(
        &self,
        terrain: &Terrain<'_>,
        mut clear: Vec3,
        mut blocked: Vec3,
    ) -> (Vec3, Vec3) {
        for _ in 0..CONTACT_STEPS {
            let mid = (clear + blocked) * 0.5;
            if self.translated(mid).intersects(terrain) {
                blocked = mid;
            } else {
                clear = mid;
            }
        }
        let separation = self
            .translated(blocked)
            .overlap(terrain)
            .expect("blocked endpoint intersects the capsule");
        (clear, separation.normalize_or_zero())
    }

    /// Resolve actual overlap after an edit or a change of radial orientation.
    /// The search stride only brackets the contact, never sets the final height.
    pub(super) fn resolve_penetration(&mut self, terrain: &Terrain<'_>) {
        let Some(separation) = self.overlap(terrain) else {
            return;
        };
        let up = self.local_up;
        if let Some(normal) = separation.try_normalize() {
            // An edit just grazing the player can usually be undone locally.
            // Do not send them up an entire tree for one leaf at the shoulder.
            #[allow(clippy::cast_possible_truncation)]
            let shift = normal * (PLAYER_CAPSULE_RADIUS_M as f32 + CONTACT_MARGIN) - separation;
            if !self.translated(shift).intersects(terrain) {
                *self = self.translated(self.contact(terrain, shift, Vec3::ZERO));
                self.velocity -= normal * self.velocity.dot(normal).min(0.0);
                self.on_ground = normal.dot(up) >= SUPPORT_COS;
                return;
            }
        }
        let mut blocked = Vec3::ZERO;
        for _ in 0..EMERGENCE_RANGE {
            let clear = blocked + up;
            if !self.translated(clear).intersects(terrain) {
                let lift = self.contact(terrain, clear, blocked);
                *self = self.translated(lift);
                self.velocity -= up * self.velocity.dot(up).min(0.0);
                self.on_ground = true;
                return;
            }
            blocked = clear;
        }
        tracing::error!(?self.voxel, "no free capsule above embedded player");
    }

    /// Move to the first obstruction, returning whether the path was blocked.
    pub(super) fn translate(&mut self, terrain: &Terrain<'_>, delta: Vec3) -> bool {
        if delta == Vec3::ZERO {
            return false;
        }
        let end = self.translated(delta);
        if !end.intersects(terrain) {
            *self = end;
            return false;
        }
        *self = self.translated(self.contact(terrain, Vec3::ZERO, delta));
        true
    }

    /// Follow a supporting voxel face along the tangent. Even a perfectly flat
    /// voxel floor slopes relative to the radial frame away from the poles.
    fn follow_surface(&mut self, terrain: &Terrain<'_>, delta: Vec3) -> bool {
        let up = self.local_up;
        let end = self.translated(delta);
        let distance = delta.length();
        // The dominant voxel face has cos(theta) >= 1/sqrt(3). Its height
        // changes by at most sqrt(2) times the projected horizontal travel.
        let rise = std::f32::consts::SQRT_2.mul_add(distance, CONTACT_MARGIN);
        if !end.intersects(terrain) {
            *self = end;
            let drop = -up * rise;
            self.on_ground = self.translate(terrain, drop);
            if !self.on_ground {
                // Walking off a cliff leaves the body at its true altitude.
                *self = end;
            }
            self.step_lift = 0.0;
            return true;
        }
        let mut lift = up * rise;
        if end.translated(lift).intersects(terrain) {
            // A one-metre riser needs headroom over the whole motion. Do not
            // ratchet up a wall by starting a new step while already climbing.
            let remaining = 1.0 - self.step_lift;
            lift = up * remaining;
            if remaining <= 0.0
                || end.translated(lift).intersects(terrain)
                || self.translated(lift).intersects(terrain)
            {
                return false;
            }
        }
        let required = end.contact(terrain, lift, Vec3::ZERO);
        if required.length() > rise {
            // Raise the capsule over several substeps, with no extra forward
            // impulse. Releasing movement cancels the step and gravity resumes.
            let increment = up * rise;
            if self.translated(increment).intersects(terrain) {
                return false;
            }
            *self = self.translated(increment);
            self.step_lift += rise;
            self.on_ground = false;
        } else {
            *self = end.translated(required);
            self.step_lift = 0.0;
            self.on_ground = true;
        }
        true
    }

    pub(super) fn walk(&mut self, terrain: &Terrain<'_>, tangent: Vec3, radial: f32, right: Vec3) {
        if (self.on_ground || self.step_lift > 0.0)
            && radial <= 0.0
            && tangent != Vec3::ZERO
            && self.follow_surface(terrain, tangent)
        {
            self.velocity -= self.local_up * self.velocity.dot(self.local_up);
            return;
        }
        self.step_lift = 0.0;
        // Preserve the clear component of a diagonal motion along a wall.
        let across = right * tangent.dot(right);
        self.translate(terrain, across);
        self.translate(terrain, tangent - across);
        self.vertical_contact(terrain, radial);
    }

    pub(super) fn vertical_contact(&mut self, terrain: &Terrain<'_>, distance: f32) {
        let up = self.local_up;
        self.on_ground = false;
        let mut travel = up * distance;
        // At most two independent side planes can constrain radial motion
        // before the remaining degree of freedom hits a floor or ceiling.
        for _ in 0..3 {
            if travel == Vec3::ZERO {
                return;
            }
            let end = self.translated(travel);
            if !end.intersects(terrain) {
                *self = end;
                return;
            }
            let (clear, normal) = self.contact_plane(terrain, Vec3::ZERO, travel);
            *self = self.translated(clear);
            let vertical = normal.dot(up);
            if vertical.abs() >= SUPPORT_COS {
                self.on_ground = vertical > 0.0 && distance < 0.0;
                if self.on_ground {
                    self.flying = false;
                }
                self.velocity -= up * self.velocity.dot(up);
                return;
            }
            // Gravity and a voxel wall are rarely exactly parallel. A side
            // contact must not end a jump or count as a landing.
            let remaining = travel - clear;
            travel = remaining - normal * (remaining.dot(normal) - CONTACT_MARGIN);
        }
    }
}
