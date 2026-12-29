//! Sagittal limb poses in the animal's support frame. The knee and the foot
//! share a single solve even though the two bones are traced independently.

use super::{DynamicBodyTransform, Posture, Quat, S64, Vec3, joint_transform};
use std::f32::consts::PI;

#[derive(Debug)]
pub(super) struct Leg {
    pub upper: S64,
    pub lower: S64,
    pub hip: Vec3,
    pub knee: Vec3,
    pub paw: Vec3,
    pub right: bool,
    pub rear: bool,
    // Lowest occupied edge of each longitudinal slice of the lower limb.
    pub sole: Vec<(f32, f32)>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Gait {
    trot: f32,
    run: f32,
}

impl Gait {
    pub fn at_speed(speed_m_s: f32, gravity_m_s2: f32, hip_height_m: f32) -> Self {
        // Dynamic similarity (Alexander & Jayes, 1983). Blend over the
        // walk/trot and trot/gallop bands around Froude numbers 0.5 and 2.5.
        let froude = speed_m_s.powi(2) / (gravity_m_s2 * hip_height_m);
        let blend = |start: f32, end: f32| {
            let t = ((froude - start) / (end - start)).clamp(0.0, 1.0);
            t * t * 2.0f32.mul_add(-t, 3.0)
        };
        Self {
            trot: blend(0.3, 0.7),
            run: blend(1.8, 3.2),
        }
    }

    pub fn weight_transfer(self, phase: f32) -> f32 {
        // Two compressions per stride. During a bound the support from
        // successively landing feet is centred just before a quarter cycle.
        let shift = 0.04 * self.run;
        let amplitude = 0.24f32.mul_add(self.run, 0.08f32.mul_add(self.trot, 0.19));
        amplitude * (4.0 * PI * (phase + shift)).cos()
    }

    fn stance(self, rear: bool, right: bool) -> (f32, f32) {
        // Touchdown times in strides. Four even lateral-sequence contacts at
        // a walk, then simultaneous diagonal contacts. At a bound the two
        // hind feet land in succession, followed by the forefeet.
        let mut time = if right { 0.5 } else { 0.0 };
        if !rear {
            time = 0.25f32.mul_add(1.0 + self.trot, time);
        }
        let running = if rear {
            if right { 0.12 } else { 0.0 }
        } else if right {
            0.59
        } else {
            0.47
        };
        // Each paw bears weight for about 5/8 of a walking stride, half a
        // trot and a third of a running stride. The remainder is recovery.
        let duty = 0.17f32.mul_add(-self.run, 0.125f32.mul_add(-self.trot, 0.625));
        ((running - time).mul_add(self.run, time), duty)
    }
}

impl Leg {
    fn sweep(&self, p: &Posture) -> (f32, f32) {
        let (contact, duty) = p.gait.stance(self.rear, self.right);
        let phase = (1.0 + p.phase - contact).fract();
        // Subtract the forward travel of the body while in contact. The
        // cubic recovery starts and ends with that same velocity, so
        // touchdown and liftoff are continuous even at the stride seam.
        let t = ((phase - duty) / (1.0 - duty)).max(0.0);
        let recovery = t * t * 2.0f32.mul_add(-t, 3.0);
        let reach = (0.5f32.mul_add(duty, -phase) + recovery) * p.stride * p.motion;
        let lift = (PI * t).sin().powi(2) * p.motion;
        (reach, lift)
    }

    pub fn pose(&self, root: DynamicBodyTransform, p: &Posture) -> [DynamicBodyTransform; 2] {
        let (reach, swing) = self.sweep(p);
        // During a leap the hind limbs fold under the pelvis and the
        // forefeet stay extended to take the first contact.
        let lift = p.tuck.mul_add(if self.rear { 1.0 } else { 0.35 }, swing);
        // Diagonal pairs alternate. The pad extends on the backward power
        // stroke and folds against the chest on the forward recovery.
        let (reach, lift) = if p.paddling > 0.0 {
            let side = if self.right == self.rear { 1.0 } else { -1.0 };
            let (push, extend) = (std::f32::consts::TAU * p.phase).sin_cos();
            // Sweep a third of the limb length either side of vertical.
            let stroke = side * extend * self.hip.y / 3.0;
            let recovery = 0.5 * f32::mul_add(side, -push, 1.0);
            (
                (stroke - reach).mul_add(p.paddling, reach),
                (recovery - lift).mul_add(p.paddling, lift),
            )
        } else {
            (reach, lift)
        };
        // Stifles fold forward, elbows backward. Aim the articulated
        // hip-to-pad vector at the requested longitudinal paw position.
        let fold = if self.rear { 0.84 } else { -0.72 } * lift;
        let lever = self.knee - self.hip + Quat::from_rotation_x(fold) * (self.paw - self.knee);
        let goal = self.paw.z - self.hip.z + reach;
        let angle = lever.z.atan2(-lever.y) - (goal / lever.length()).asin();
        let upper = Quat::from_rotation_x(angle);
        let knee = self.hip + upper * (self.knee - self.hip);
        let lower = Quat::from_rotation_x(angle + fold);
        // Contact follows the actual voxel pad, including the edge that
        // comes down first when the heel rolls onto the toes.
        let normal = lower.conjugate() * Vec3::Y;
        let floor = self
            .sole
            .iter()
            .map(|&(z, y)| {
                let edge = if normal.z < 0.0 { z + 1.0 } else { z };
                normal.z.mul_add(
                    edge - self.knee.z,
                    normal.y.mul_add(y - self.knee.y, knee.y),
                )
            })
            .fold(f32::INFINITY, f32::min);
        let clearance = self.hip.y * 0.12f32.mul_add(p.gait.run, 0.17) * lift;
        // In deep water attach each limb to the rolling body instead of
        // planting a paw on an imaginary horizontal plane.
        let support = clearance - floor;
        let raise = Vec3::Y * (p.heave().y.max(-floor) - support).mul_add(p.paddling, support);
        [
            joint_transform(root, self.hip, upper, raise),
            joint_transform(root, self.knee, lower, knee - self.knee + raise),
        ]
    }
}
