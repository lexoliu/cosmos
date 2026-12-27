//! Burrowing in the radial frame. The terrain remains intact during an ambush.

use cosmos_render::{ParticleEmitterRequest, ParticleEmitterType};

use super::{BodyPart, DVec3, Posture, Quat, Vec3};
use std::f32::consts::{FRAC_PI_2, TAU};

pub(super) const RINGS: u8 = 5;
/// Centre spacing of the overlapping chitin plates, in model voxels.
pub(super) const SPACING: f32 = 5.65;
/// The sensory plate is the widest one. The body tapers towards the tail.
pub(super) const HEAD_RADIUS: f32 = 6.18;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Burrow {
    front: f32,
    rear: f32,
    emerging: bool,
    cover: Option<[f32; 3]>,
}

impl Burrow {
    pub const fn new(cover: Option<[f32; 3]>) -> Self {
        let depth = if cover.is_some() { 1.0 } else { 0.0 };
        Self {
            front: depth,
            rear: depth,
            emerging: false,
            cover,
        }
    }

    pub fn concealed(self) -> bool {
        self.rear >= 1.0 && self.front >= 1.0
    }

    // One percent of a plate diameter is below one sixth of a model voxel.
    fn settled(self, target: Self) -> bool {
        (self.rear - target.rear)
            .abs()
            .max((self.front - target.front).abs())
            < 0.01
    }

    /// The front follows the new depth and the rear follows the front.
    /// Solving both together keeps a reversal continuous at any frame rate.
    pub fn advance(&mut self, cover: Option<[f32; 3]>, strides: f32) -> Option<[f32; 3]> {
        if strides <= 0.0 {
            return None;
        }
        // Reverse the head underground. A disturbed animal partway through
        // a dive instead backs out along the same curve without flipping.
        if self.concealed() && cover.is_none() {
            self.emerging = true;
        }
        let displaced = self.cover.xor(cover);
        self.cover = cover;
        let end = Self::new(cover);
        if self.settled(end) {
            return displaced;
        }
        // Seven time constants leave less than one percent of the two-pole
        // depth response after the animal has travelled its own length.
        let elapsed = 7.0 * strides;
        let decay = (-elapsed).exp();
        let delta = self.front - end.front;
        self.front = delta.mul_add(decay, end.front);
        self.rear = delta
            .mul_add(elapsed, self.rear - end.rear)
            .mul_add(decay, end.rear);
        if self.settled(end) {
            *self = end;
        }
        displaced
    }
}

pub(super) fn ring(part: &BodyPart, p: &Posture) -> (Quat, Vec3) {
    // Two thirds of a lateral wave span the five plates.
    let t = part.phase_offset;
    let phase = t * (2.0 * TAU / 3.0);
    let angle = TAU.mul_add(p.phase, -phase);
    let flex = 0.1 * (p.breath - phase).sin();
    let bend = angle.sin() * p.motion;
    let sway = flex.mul_add(0.2, 0.27 * angle.cos() * p.motion);
    // Bend into the entrance instead of translating a horizontal tube
    // through the side of a dune. Integrate the tangent from the centre
    // to each plate using its midpoint angle. Adjacent centres stay one
    // plate spacing apart throughout the quarter turn.
    let b = p.burrow;
    let depth = f32::midpoint(b.front, b.rear);
    let turn = if b.emerging { -FRAC_PI_2 } else { FRAC_PI_2 };
    let pitch = turn * (b.rear - b.front).mul_add(t, b.front);
    let (sin, cos) = (0.5 * turn.mul_add(depth, pitch)).sin_cos();
    let span = f32::from(RINGS - 1) * SPACING;
    let arm = (0.5 - t) * span;
    // Pitch before translating. At full depth both end caps clear the
    // surface by at least one voxel, regardless of which end leads.
    let descent = (0.5f32.mul_add(span, 2.0f32.mul_add(HEAD_RADIUS, 1.0))) * depth.powi(2);
    (
        Quat::from_rotation_y(sway) * Quat::from_rotation_x(pitch),
        Vec3::new(
            bend.mul_add(1.6, flex),
            (-arm).mul_add(sin, -descent),
            arm * (cos - 1.0),
        ),
    )
}

pub(super) fn eject_sand(
    at: DVec3,
    up: Vec3,
    color: [f32; 3],
    seed: u32,
) -> ParticleEmitterRequest {
    // A small fan of grains. Launch from above the contact so no grain
    // starts occluded in the undisturbed surface.
    let mut grains = ParticleEmitterRequest::preset(
        ParticleEmitterType::MiningDebris,
        (at + up.as_dvec3() * 0.18).as_vec3().to_array(),
        24,
        seed,
    );
    grains.origin_spread_m = 0.14;
    grains.velocity_m_s = (up * 1.8).to_array();
    grains.velocity_jitter_m_s = 1.4;
    grains.size_m = 0.025;
    grains.color = [color[0], color[1], color[2], 1.0];
    grains.bounce_restitution = 0.15;
    grains
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn burial_reverses_without_a_cut_or_duplicate_sand_bursts() {
        let sand = [0.6, 0.4, 0.2];
        let dive = |hz: u16| {
            let mut b = Burrow::default();
            let mut emissions = Vec::new();
            for _ in 0..hz / 5 {
                emissions.extend(b.advance(Some(sand), 1.0 / f32::from(hz)));
            }
            assert_eq!(emissions, [sand]);
            assert!(b.front > b.rear && b.rear > 0.0 && !b.concealed());
            b
        };
        let mut b = dive(60);
        for other in [dive(30), dive(120)] {
            assert!((b.front - other.front).abs() < 1e-5);
            assert!((b.rear - other.rear).abs() < 1e-5);
        }
        let before = b;
        assert!(b.advance(None, 0.0).is_none());
        assert_eq!(b, before);
        assert_eq!(b.advance(None, 1.0 / 60.0), Some(sand));
        assert!(b.front < before.front && b.front > 0.0);
        assert!(b.advance(None, 1.0).is_none());
        assert_eq!(b, Burrow::default());
        assert_eq!(b.advance(Some(sand), 1.0), Some(sand));
        assert!(b.concealed());
        assert!(b.advance(Some(sand), 1.0).is_none());
        assert_eq!(b.advance(None, 0.1), Some(sand));
        assert!(b.front < b.rear && !b.concealed());
    }

    #[test]
    fn sand_comes_from_the_local_surface_and_inherits_its_colour() {
        let up = Vec3::new(0.6, 0.0, -0.8);
        let sand = [0.52, 0.37, 0.19];
        let burst = eject_sand(DVec3::ZERO, up, sand, 28);
        assert!(Vec3::from_array(burst.origin_m).dot(up) > burst.origin_spread_m);
        let velocity = Vec3::from_array(burst.velocity_m_s);
        assert!(velocity.dot(up) > 0.0 && velocity.cross(up).length() < 1.0e-5);
        assert_eq!(burst.color[..3], sand);
        assert!((burst.gravity_scale - 1.0).abs() < f32::EPSILON);
    }
}
