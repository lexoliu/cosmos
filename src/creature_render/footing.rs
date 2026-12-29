//! Contact and ballistic motion between successive voxel poses.

use super::{DVec3, Quat, SpeciesVoxelModel, Vec3, VisualCreatureState};

/// The support face and the radial vertical coincide only at the poles
/// of the voxel grid. Keep gravity independent of the stance.
#[derive(Clone, Copy, Debug)]
pub(super) struct Goal {
    pub position: DVec3,
    pub normal: DVec3,
    pub up: Vec3,
    pub rotation: Quat,
}

/// The waterline comes from the same S64 cell and optical layer as the GPU.
#[derive(Clone, Copy, Debug)]
pub struct Terrain<'a> {
    pub scene: cosmos_render::SceneView<'a>,
    pub palette: &'a [cosmos_render::MaterialGpu],
    pub water: cosmos_core::voxel::MaterialId,
}

impl Terrain<'_> {
    pub fn water_level_m(&self, pos: cosmos_core::coord::WorldPos) -> f64 {
        f64::from(
            self.scene
                .sample([pos.x, pos.y, pos.z])
                .liquid_height_m(self.palette, self.water),
        )
    }
}

pub(super) struct Frame<S> {
    pub dt: f32,
    pub gravity_m_s2: f32,
    pub water_m: f64,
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
    // Linearized buoyancy: the change in displaced volume is proportional
    // to immersion. Integrate critical damping analytically, retaining the
    // velocity at entry and the vertical velocity of a departing swimmer.
    fn float(&mut self, rise: f64, gravity: f64, draft: f64, dt: f64) -> f64 {
        let frequency = (gravity / draft).sqrt();
        let slope = frequency.mul_add(-rise, self.velocity_m_s);
        let decay = (-frequency * dt).exp();
        self.velocity_m_s = (-frequency * slope).mul_add(dt, self.velocity_m_s) * decay;
        slope.mul_add(dt, -rise).mul_add(decay, rise)
    }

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
        let g = f64::from(frame.gravity_m_s2) * goal.up.as_dvec3().dot(normal);
        let height = self.pos_m.dot(normal);
        let rise = goal.position.dot(normal) - height;
        let hip_m = leg.hip.y * model.voxel_scale * self.variation.size_scale;
        // At rest the swimmer displaces water to the hip line. A shallow
        // layer over a solid bed leaves the legs bearing the animal's weight.
        let draft = f64::from(hip_m);
        let bed = (goal.position - normal * 0.5)
            .floor()
            .as_i64vec3()
            .to_array();
        let afloat = frame.water_m > 0.0 && (frame.water_m > draft || !(frame.solid)(bed));
        let blend = 1.0 - (-frame.dt * (frame.gravity_m_s2 / hip_m).sqrt()).exp();
        self.paddling = (f32::from(afloat) - self.paddling).mul_add(blend, self.paddling);
        if afloat {
            let lateral = self
                .follow(goal.position, dt)
                .reject_from_normalized(normal);
            let vertical = self
                .flight
                .float(rise + frame.water_m - draft, g, draft, dt);
            self.flight.tuck = 0.0;
            self.flight.compression_m = 0.0;
            self.flight.spring_m_s = 0.0;
            return lateral + normal * vertical;
        }
        let mut speed = self.flight.velocity_m_s;
        let horizontal_dt = if rise > 0.0 {
            // Launch once. A higher step during takeoff requires more energy,
            // but receiving the same pose again must never add an impulse.
            if speed <= 0.0 || speed * speed < 2.0 * g * rise {
                let clearance = model.leap_clearance_m;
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
    use crate::creature_render::{CreatureDynamicRenderer, surface_frame, surface_rotation};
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
    fn pads_meet_the_block_face_off_axis_and_swimmers_follow_gravity() {
        let mut renderer = CreatureDynamicRenderer::new();
        for species in ["wolf", "boar", "ice_bear"] {
            let model = renderer.model_for_species(species);
            for face in Direction::all() {
                let facing = face.surface_direction(Direction::PosZ);
                let n = unit(face);
                let forward = unit(facing);
                // Rotate the starter glacier's bear site onto each face.
                let [x, y, z] = (n * 4505.0 - forward * 2131.0 + n.cross(forward) * 442.0)
                    .as_i64vec3()
                    .to_array();
                let snap = CreatureRenderSnapshot {
                    position: WorldPos { x, y, z },
                    species_name: species.into(),
                    ..start(facing)
                };
                let goal = surface_frame(&snap, [0; 3], model);
                assert_eq!(goal.normal, n);
                let mut state =
                    VisualCreatureState::new(&snap, goal.position, goal.rotation, model);
                let mut frame = Frame {
                    dt: 1.0 / 60.0,
                    gravity_m_s2: 9.806_65,
                    water_m: 0.0,
                    solid: |_| true,
                };
                let (root, pose) = state.advance(&snap, goal, model, &frame);
                let mut centre = DVec3::ZERO;
                for leg in &model.legs {
                    let [_, lower] = leg.pose(root, &pose);
                    let relative = |p: Vec3| {
                        DVec3::from_array(lower.position_m) - goal.position
                            + (Quat::from_array(lower.rotation) * (p * lower.voxel_scale))
                                .as_dvec3()
                    };
                    centre += relative(leg.paw);
                    let floor = leg
                        .sole
                        .iter()
                        .flat_map(|&(z, y)| {
                            [z, z + 1.0].map(|edge| relative(Vec3::new(leg.paw.x, y, edge)).dot(n))
                        })
                        .fold(f64::INFINITY, f64::min);
                    assert!(floor.abs() < 1e-5, "{species} {face:?}: pad at {floor} m");
                }
                assert!(centre.length() < 1e-5);
                if model.can_swim {
                    frame.water_m = 1.0;
                    // Let the shoulders settle at the waterline for three seconds.
                    for _ in 0..180 {
                        state.advance(&snap, goal, model, &frame);
                    }
                    let (root, _) = state.advance(&snap, goal, model, &frame);
                    let floating = Quat::from_array(root.rotation) * Vec3::Y;
                    assert!(floating.distance(goal.up) < 1e-4, "{species} {face:?}");
                }
            }
        }
    }

    #[test]
    fn gait_turns_continuously_across_a_change_of_support_face() {
        let mut renderer = CreatureDynamicRenderer::new();
        let model = renderer.model_for_species("boar");
        // Two neighbouring cells on the starter planet's X/Y diagonal.
        // Only the supporting axis changes abruptly at the tie.
        let mut snap = start(Direction::PosZ);
        snap.position = WorldPos {
            x: 3536,
            y: 3536,
            z: 0,
        };
        let from = surface_frame(&snap, [0; 3], model);
        snap.position.x -= 1;
        let to = surface_frame(&snap, [0; 3], model);
        assert_eq!(from.normal, DVec3::X);
        assert_eq!(to.normal, DVec3::Y);

        for hz in [30_u16, 120] {
            let frame = Frame {
                dt: 1.0 / f32::from(hz),
                gravity_m_s2: 9.806_65,
                water_m: 0.0,
                solid: |_| false,
            };
            let mut state = VisualCreatureState::new(&snap, from.position, from.rotation, model);
            let mut last = from.normal.as_vec3();
            for _ in 0..hz {
                let (root, _) = state.advance(&snap, to, model, &frame);
                let up = Quat::from_array(root.rotation) * Vec3::Y;
                // A snap through 90 degrees would skip the entire slope.
                assert!(up.dot(last) > std::f32::consts::FRAC_1_SQRT_2);
                last = up;
            }
            assert!(last.distance(to.normal.as_vec3()) < 1e-3);
            assert!(state.pos_m.distance(to.position) < 1e-3);
        }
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
                up: normal.as_vec3(),
                normal,
            };
            let run = |hz: u16| {
                let frame = Frame {
                    dt: 1.0 / f32::from(hz),
                    gravity_m_s2: 9.806_65,
                    water_m: 0.0,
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
    fn swimmers_tread_below_the_waterline_and_wade_over_shallow_beds() {
        let mut renderer = CreatureDynamicRenderer::new();
        for name in ["wolf", "ice_bear"] {
            let model = renderer.model_for_species(name);
            assert!(model.can_swim);
            for up in Direction::all() {
                let facing = up.surface_direction(Direction::PosZ);
                let snap = CreatureRenderSnapshot {
                    species_name: name.into(),
                    ..start(facing)
                };
                let normal = unit(up);
                let rotation = surface_rotation(normal.as_vec3(), unit(facing).as_vec3());
                let goal = Goal {
                    position: DVec3::ZERO,
                    rotation,
                    up: normal.as_vec3(),
                    normal,
                };
                let run = |hz: u16, water_m: f64, shallow: bool| {
                    let mut state = VisualCreatureState::new(&snap, DVec3::ZERO, rotation, model);
                    let hip = f64::from(
                        model.legs[0].hip.y * model.voxel_scale * state.variation.size_scale,
                    );
                    let mut frame = Frame {
                        dt: 1.0 / f32::from(hz),
                        gravity_m_s2: 9.806_65,
                        water_m,
                        solid: |_| shallow,
                    };
                    let mut crossing = 0.0;
                    for i in 0..4 * hz {
                        let _ = state.advance(&snap, goal, model, &frame);
                        if i + 1 == hz / 2 {
                            crossing = state.pos_m.dot(normal);
                        }
                    }
                    let phase = state.walk_phase;
                    let (body, pose) = state.advance(&snap, goal, model, &frame);
                    if shallow {
                        assert!(pose.paddling.abs() < f32::EPSILON);
                        assert_eq!(state.pos_m, goal.position);
                    } else {
                        assert!(pose.paddling > 0.99);
                        assert!((state.pos_m.dot(normal) + hip - water_m).abs() < 1e-3);
                        assert!((phase - state.walk_phase).abs() > 1e-4);
                        for (_, part) in model.posed(body, &pose) {
                            assert!(part.position_m.into_iter().all(f64::is_finite));
                            assert!(part.rotation.into_iter().all(f32::is_finite));
                        }
                    }
                    frame.dt = 0.0;
                    let (paused, _) = state.advance(&snap, goal, model, &frame);
                    assert_eq!(body, paused);
                    crossing
                };
                for level in [0.5, 1.0] {
                    assert!((run(30, level, false) - run(120, level, false)).abs() < 1e-5);
                }
                run(60, 0.2, true);
            }
        }
        assert!(!renderer.model_for_species("boar").can_swim);
    }

    #[test]
    fn leap_clears_the_riser_and_keeps_its_momentum_across_updates() {
        let mut renderer = CreatureDynamicRenderer::new();
        let model = renderer.model_for_species("boar");
        let snap = start(Direction::PosZ);
        let goal = Goal {
            position: DVec3::Y + DVec3::Z,
            rotation: Quat::IDENTITY,
            up: Vec3::Y,
            normal: DVec3::Y,
        };
        let frame = |dt| Frame {
            dt,
            gravity_m_s2: 9.806_65,
            water_m: 0.0,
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
