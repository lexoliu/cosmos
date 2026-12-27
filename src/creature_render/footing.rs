//! Contact and ballistic motion between successive voxel poses.

use super::{DVec3, Quat, SpeciesVoxelModel, Vec3, VisualCreatureState};

/// The simulation provides a cell, while the feet touch its inward face.
/// The body follows radial gravity even when the two normals differ.
#[derive(Clone, Copy, Debug)]
pub(super) struct Goal {
    pub position: DVec3,
    pub normal: DVec3,
    pub rotation: Quat,
}

pub(super) struct Frame<S> {
    pub dt: f32,
    pub gravity_m_s2: f32,
    pub solid: S,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Flight {
    velocity_m_s: f64,
    pub tuck: f32,
    // Critically damped displacement and velocity of the shoulders in metres.
    pub compression_m: f32,
    spring_m_s: f32,
}

impl Flight {
    fn settle(&mut self, impact: f32, gravity: f32, hip_m: f32, dt: f32) {
        // Absorb a landing in a quarter of the pendulum time of a leg.
        let frequency = 4.0 * (gravity / hip_m).sqrt();
        // At peak compression the body sinks by at most 1/6 of hip height.
        let limit = frequency * hip_m * std::f32::consts::E / 6.0;
        let v = (self.spring_m_s + impact).min(limit);
        let slope = frequency.mul_add(self.compression_m, v);
        let decay = (-frequency * dt).exp();
        self.compression_m = slope.mul_add(dt, self.compression_m) * decay;
        self.spring_m_s = (-frequency * slope).mul_add(dt, v) * decay;
        let target = f32::from(self.velocity_m_s != 0.0);
        self.tuck = (self.tuck - target).mul_add(decay, target);
    }
}

impl VisualCreatureState {
    /// Integrate the two poles of the horizontal response together. At 17/s
    /// the mean lag is 2/17 s, independent of presentation rate.
    fn follow(&mut self, target: DVec3, dt: f64) -> DVec3 {
        let elapsed = dt * 17.0;
        let decay = (-elapsed).exp();
        let lag = self.lead_m - target;
        self.lead_m = target + lag * decay;
        (target - self.pos_m) * (1.0 - decay) + lag * (elapsed * decay)
    }

    /// Fraction of the frame spent on the last patch of solid ground.
    /// A render frame can straddle the rim, especially at low refresh rates.
    fn departure(start: DVec3, delta: DVec3) -> f64 {
        let cell = start.floor();
        let mut fraction = 1.0_f64;
        for axis in 0..3 {
            if delta[axis] != 0.0 {
                let edge = cell[axis] + f64::from(delta[axis] > 0.0);
                fraction = fraction.min((edge - start[axis]) / delta[axis]);
            }
        }
        fraction
    }

    /// Find the highest exposed step between the departing feet and their
    /// destination. A second downhill snapshot can arrive while still aloft.
    fn support(
        &self,
        model: &SpeciesVoxelModel,
        goal: Goal,
        lateral: DVec3,
        solid: &impl Fn([i64; 3]) -> bool,
    ) -> (f64, f64) {
        let n = goal.normal;
        let height = self.pos_m.dot(n);
        let floor = goal.position.dot(n);
        let scale = model.voxel_scale * self.variation.size_scale;
        let mut departure = 0.0_f64;
        #[expect(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "nonnegative layer count within the eight-metre teleport threshold"
        )]
        let layers = (height - floor).max(0.0) as u8;
        for layer in (1..=layers).rev() {
            let level = floor + f64::from(layer);
            let centre = self.pos_m + n * (level - height - 0.5);
            let pads = model.legs.iter().map(|leg| {
                // Use the weight-bearing part of each pad within the actor's
                // cell. A trailing toe hanging over the rim cannot suspend it.
                let arm = ((leg.paw - model.centre) * scale).clamp_length_max(0.5 - scale);
                centre + (self.rotation * arm).as_dvec3().reject_from_normalized(n)
            });
            let supported = |p: DVec3| solid(p.floor().as_i64vec3().to_array());
            for p in std::iter::once(centre).chain(pads) {
                if supported(p + lateral) {
                    return (level, departure);
                }
                if self.flight.velocity_m_s == 0.0 && layer == layers && supported(p) {
                    departure = departure.max(Self::departure(p, lateral));
                }
            }
        }
        (floor, departure)
    }

    pub(super) fn travel(
        &mut self,
        model: &SpeciesVoxelModel,
        goal: Goal,
        frame: &Frame<impl Fn([i64; 3]) -> bool>,
    ) -> DVec3 {
        let dt = f64::from(frame.dt);
        let Some(leg) = model.legs.first() else {
            return self.follow(goal.position, dt);
        };
        let normal = goal.normal;
        let up = (goal.rotation * Vec3::Y).as_dvec3();
        let g = f64::from(frame.gravity_m_s2) * up.dot(normal);
        let height = self.pos_m.dot(normal);
        let rise = goal.position.dot(normal) - height;
        let hip_m = leg.hip.y * model.voxel_scale * self.variation.size_scale;
        let mut speed = self.flight.velocity_m_s;
        let horizontal_dt = if rise > 0.0 {
            // Launch once. A higher step during takeoff requires more energy,
            // but receiving the same pose again must never add an impulse.
            if speed <= 0.0 || speed * speed < 2.0 * g * rise {
                let clearance = f64::from(hip_m) * 0.25;
                speed = (2.0 * g * (rise + clearance)).sqrt();
            }
            // The approaching paws cannot pass the riser until they clear
            // the lip. Hold both response poles to avoid a catch-up snap.
            let clear = 2.0 * rise / (speed + speed.mul_add(speed, -2.0 * g * rise).sqrt());
            (dt - clear).max(0.0)
        } else {
            dt
        };
        let lateral = self
            .follow(goal.position, horizontal_dt)
            .reject_from_normalized(normal);
        let (floor, departure) = self.support(model, goal, lateral, &frame.solid);
        let dt = dt * (1.0 - departure);
        let dh = (-0.5 * g).mul_add(dt, speed) * dt;
        let mut impact = 0.0;
        let vertical = if speed <= 0.0 && height + dh <= floor {
            self.flight.velocity_m_s = 0.0;
            if speed < 0.0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "hip displacement uses f32 metres"
                )]
                {
                    impact = speed.mul_add(speed, 2.0 * g * (height - floor)).sqrt() as f32;
                }
            }
            floor - height
        } else {
            self.flight.velocity_m_s = (-g).mul_add(dt, speed);
            dh
        };
        self.flight
            .settle(impact, frame.gravity_m_s2, hip_m, frame.dt);
        // Extend the limbs before impact. A time-only blend would leave
        // the feet tucked above their contact plane for several frames.
        if self.flight.velocity_m_s <= 0.0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "limb clearance uses f32 metres"
            )]
            let clearance = (height + vertical - floor).max(0.0) as f32;
            self.flight.tuck = self.flight.tuck.min(clearance / (0.3 * hip_m));
        }
        lateral + normal * vertical
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::creature_render::{CreatureDynamicRenderer, surface_rotation};
    use crate::ingame::CreatureRenderSnapshot;
    use cosmos_core::coord::WorldPos;
    use cosmos_core::direction::Direction;

    fn start(facing: Direction) -> CreatureRenderSnapshot {
        CreatureRenderSnapshot {
            id: 4,
            position: WorldPos { x: 0, y: 0, z: 0 },
            species_name: "boar".into(),
            facing,
            needs: cosmos_engine::fauna::CreatureNeeds::default(),
            cover_albedo: None,
        }
    }

    fn unit(dir: Direction) -> DVec3 {
        let (x, y, z) = dir.offset();
        glam::IVec3::new(x, y, z).as_dvec3()
    }

    #[test]
    fn hind_paws_leave_the_lip_before_free_fall_in_all_gravity_frames() {
        let mut renderer = CreatureDynamicRenderer::new();
        let model = renderer.model_for_species("boar");
        for up in Direction::all() {
            let facing = up.surface_direction(Direction::PosZ);
            let snap = start(facing);
            let normal = unit(up);
            let front = unit(facing);
            let rotation = surface_rotation(normal.as_vec3(), front.as_vec3());
            let pos = (DVec3::ONE - normal.abs()) * 0.5 + normal;
            let goal = Goal {
                position: pos + front - normal,
                rotation,
                normal,
            };
            let run = |hz: u16| {
                let frame = Frame {
                    dt: 1.0 / f32::from(hz),
                    gravity_m_s2: 9.806_65,
                    solid: |p: [i64; 3]| {
                        (glam::I64Vec3::from_array(p).as_dvec3() + 0.5).dot(front) < 1.0
                    },
                };
                let mut state = VisualCreatureState::new(&snap, pos, rotation, model);
                let mut peak = 0.0_f32;
                let mut air = 0.0_f32;
                let mut mid = 0.0;
                for i in 1..=hz * 2 {
                    let old = state.pos_m;
                    let (_, posture) = state.advance(&snap, goal, model, &frame);
                    let h = state.pos_m.dot(normal);
                    let z = (state.pos_m - pos).dot(front);
                    assert!(h >= 0.0 && h <= old.dot(normal));
                    if z < 0.78 {
                        assert!((h - 1.0).abs() < 1e-6, "lost rear support at {z}");
                    }
                    if i == hz / 2 {
                        mid = h;
                    }
                    if state.flight.velocity_m_s < 0.0 {
                        let speed = state.flight.velocity_m_s;
                        let g = f64::from(frame.gravity_m_s2);
                        assert!(f64::mul_add(2.0 * g, -(1.0 - h), speed * speed).abs() < 1e-5);
                    }
                    if h.abs() < f64::EPSILON {
                        assert!(posture.tuck.abs() < f32::EPSILON);
                    }
                    peak = peak.max(posture.compression);
                    air = air.max(posture.tuck);
                }
                assert!(peak > 0.2 && peak < model.legs[0].hip.y * 0.17);
                assert!(air > 0.9);
                assert!(state.pos_m.distance(goal.position) < 1e-5);
                assert!(state.flight.compression_m.abs() < 1e-5);
                mid
            };
            // Allow a centimetre for interpolation of the crossing time
            // between consecutive samples of the horizontal damper.
            let slow = run(30);
            let fast = run(120);
            assert!((run(60) - fast).abs() < 0.01);
            assert!((slow - fast).abs() < 0.01, "{up:?} {slow} {fast}");
        }
    }

    #[test]
    fn leap_clears_the_riser_and_keeps_its_momentum_across_updates() {
        let mut renderer = CreatureDynamicRenderer::new();
        let model = renderer.model_for_species("boar");
        let snap = start(Direction::PosZ);
        let goal = Goal {
            position: DVec3::Y + DVec3::Z,
            rotation: Quat::IDENTITY,
            normal: DVec3::Y,
        };
        let frame = |dt| Frame {
            dt,
            gravity_m_s2: 9.806_65,
            solid: |_: [i64; 3]| false,
        };
        let jump = |hz: u16| {
            let mut state = VisualCreatureState::new(&snap, DVec3::ZERO, goal.rotation, model);
            let mut peak = 0.0_f64;
            let mut mid = DVec3::ZERO;
            for i in 1..=hz {
                let _ = state.advance(&snap, goal, model, &frame(1.0 / f32::from(hz)));
                if state.pos_m.y < 1.0 {
                    assert!(state.pos_m.z.abs() < 1e-6);
                }
                if i == hz / 2 {
                    mid = state.pos_m;
                    let mut copy = state.clone();
                    let _ = copy.advance(&snap, goal, model, &frame(0.0));
                    assert_eq!(copy.pos_m, state.pos_m);
                    assert_eq!(
                        copy.flight.velocity_m_s.to_bits(),
                        state.flight.velocity_m_s.to_bits()
                    );
                    let far = Goal {
                        position: DVec3::X * 20.0,
                        ..goal
                    };
                    let (_, posture) = copy.advance(&snap, far, model, &frame(0.01));
                    assert_eq!(copy.pos_m, far.position);
                    assert!(posture.tuck.abs() < f32::EPSILON);
                }
                peak = peak.max(state.pos_m.y);
            }
            assert!(peak > 1.05 && peak < 1.2);
            assert!(state.pos_m.distance(goal.position) < 1e-3);
            mid
        };
        assert!(jump(30).distance(jump(120)) < 1e-5);
    }
}
