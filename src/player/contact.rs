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

    /// Project an attempted stride onto the nearest walkable support.
    /// A vertical face can block the probe before it reaches the floor.
    fn supported(self, terrain: &Terrain<'_>, probe: Vec3) -> Option<Self> {
        let inside = self.intersects(terrain);
        let other = if inside { probe } else { -probe };
        if self.translated(other).intersects(terrain) == inside {
            return None;
        }
        let (clear, blocked) = if inside {
            (other, Vec3::ZERO)
        } else {
            (Vec3::ZERO, other)
        };
        let (contact, normal) = self.contact_plane(terrain, clear, blocked);
        (normal.dot(self.local_up) >= SUPPORT_COS).then(|| Self {
            on_ground: true,
            step_lift: 0.0,
            ..self.translated(contact)
        })
    }

    /// Follow a supporting voxel face along the tangent. Even a perfectly flat
    /// voxel floor slopes relative to the radial frame away from the poles.
    fn follow_surface(&mut self, terrain: &Terrain<'_>, delta: Vec3, drive: Vec3) -> bool {
        let up = self.local_up;
        let end = self.translated(delta);
        let distance = delta.length();
        // The dominant voxel face has cos(theta) >= 1/sqrt(3). Its height
        // changes by at most sqrt(2) times the projected horizontal travel.
        let rise = std::f32::consts::SQRT_2.mul_add(distance, CONTACT_MARGIN);
        if self.step_lift == 0.0
            && let Some(grounded) = end.supported(terrain, up * rise)
        {
            *self = grounded;
            return true;
        }
        if drive.dot(delta) <= 0.0 {
            return false;
        }
        // Climb parallel to the voxel face. A radial lift would shove
        // the shoulder into an uphill riser, or pull the feet off it.
        let axis = up.abs().max_position();
        let top = Vec3::AXES[axis] * up[axis].signum();
        let forward = delta.reject_from_normalized(top).normalize();
        let across = self.translated(forward * distance);
        // Verify clearance on both sides for the rest of a one-metre
        // step. Never start another lift without first finding support.
        let remaining = 1.0 - self.step_lift + CONTACT_MARGIN;
        let lift = top * remaining;
        if remaining <= 0.0
            || self.translated(lift).intersects(terrain)
            || across.translated(lift).intersects(terrain)
        {
            return false;
        }
        if !across.intersects(terrain) {
            let Some(grounded) = across.supported(terrain, top * rise) else {
                return false;
            };
            *self = grounded;
            return true;
        }

        // Spend this stride on clearing the lip first, then moving
        // across it. The probe distance is not a climbing speed.
        let required = across.contact(terrain, lift, Vec3::ZERO).length();
        let height = required.min(distance);
        let next = self.translated(top * height + forward * (distance - height));
        if next.intersects(terrain) {
            return false;
        }
        *self = next;
        self.step_lift += height;
        self.on_ground = false;
        true
    }

    pub(super) fn walk(
        &mut self,
        terrain: &Terrain<'_>,
        tangent: Vec3,
        radial: f32,
        right: Vec3,
        drive: Vec3,
    ) {
        if (self.on_ground || self.step_lift > 0.0)
            && radial <= 0.0
            && tangent != Vec3::ZERO
            && self.follow_surface(terrain, tangent, drive)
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
            // Establish the clearance before the next sweep. If the floor
            // and wall meet at the current pose, a margin applied only at
            // the endpoint vanishes as the sweep bisects towards the floor.
            self.translate(terrain, normal * CONTACT_MARGIN);
            travel = remaining - normal * remaining.dot(normal).min(0.0);
        }
    }
}
