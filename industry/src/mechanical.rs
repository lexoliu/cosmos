use std::f32::consts::TAU;
use std::fmt::{Display, Formatter};

use glam::{DQuat, DVec3};
use rustc_hash::FxHashMap;

use cosmos_core::coord::WorldPos;
use cosmos_core::signal::SignalStrength;
use cosmos_physics::{BodyRegistry, VoxelBody};

use crate::signal_network::{MAX_SIGNAL_STRENGTH, SignalActuatorEvent};

#[derive(Debug, Clone, PartialEq)]
pub struct MechanicalState {
    pub kind: MechanicalKind,
    pub signal_input: SignalStrength,
    pub current_value: f32,
    pub target_value: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MechanicalKind {
    Piston { max_extension: u8 },
    Motor { max_rpm: f32 },
    Hinge { max_angle: f32 },
    Rotator,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MechanicalActionError {
    MissingMechanical,
    WrongKind {
        expected: &'static str,
        actual: &'static str,
    },
    ValueOutOfRange {
        api: &'static str,
        value: f32,
        min: f32,
        max: f32,
    },
}

impl Display for MechanicalActionError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingMechanical => f.write_str("target is missing mechanical state"),
            Self::WrongKind { expected, actual } => {
                write!(f, "target is {actual}, expected {expected}")
            }
            Self::ValueOutOfRange {
                api,
                value,
                min,
                max,
            } => write!(
                f,
                "{api} value {value} is outside supported range [{min}, {max}]"
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MechanicalStepConfig {
    pub piston_speed_m_per_s: f32,
    pub motor_accel_rpm_per_s: f32,
    pub hinge_speed_rad_per_s: f32,
}

impl Default for MechanicalStepConfig {
    fn default() -> Self {
        Self {
            piston_speed_m_per_s: 2.0,
            motor_accel_rpm_per_s: 120.0,
            hinge_speed_rad_per_s: 2.5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JointCouplingMode {
    Kinematic,
    Dynamic { stiffness: f64, damping: f64 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct MechanicalJoint {
    pub block_pos: WorldPos,
    pub parent_body_id: Option<u64>,
    pub child_body_id: u64,
    pub anchor_offset: DVec3,
    pub child_local_offset: DVec3,
    pub axis: DVec3,
    pub mode: JointCouplingMode,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MechanicalCouplingStats {
    pub articulated_joints: usize,
    pub missing_states: usize,
    pub missing_bodies: usize,
}

pub trait MechanicalBodyStore {
    fn body(&self, id: u64) -> Option<&VoxelBody>;
    fn body_mut(&mut self, id: u64) -> Option<&mut VoxelBody>;
}

impl MechanicalBodyStore for BodyRegistry {
    fn body(&self, id: u64) -> Option<&VoxelBody> {
        self.get(id)
    }

    fn body_mut(&mut self, id: u64) -> Option<&mut VoxelBody> {
        self.get_mut(id)
    }
}

impl MechanicalBodyStore for FxHashMap<u64, VoxelBody> {
    fn body(&self, id: u64) -> Option<&VoxelBody> {
        self.get(&id)
    }

    fn body_mut(&mut self, id: u64) -> Option<&mut VoxelBody> {
        self.get_mut(&id)
    }
}

#[must_use]
pub const fn kind_name(kind: &MechanicalKind) -> &'static str {
    match kind {
        MechanicalKind::Piston { .. } => "piston",
        MechanicalKind::Motor { .. } => "motor",
        MechanicalKind::Hinge { .. } => "hinge",
        MechanicalKind::Rotator => "rotator",
    }
}

pub fn set_motor_speed(
    mechanical: &mut FxHashMap<WorldPos, MechanicalState>,
    pos: WorldPos,
    rpm: f32,
) -> Result<(), MechanicalActionError> {
    let state = mechanical
        .get_mut(&pos)
        .ok_or(MechanicalActionError::MissingMechanical)?;
    let max_rpm = match &state.kind {
        MechanicalKind::Motor { max_rpm } => *max_rpm,
        other => {
            return Err(MechanicalActionError::WrongKind {
                expected: "motor",
                actual: kind_name(other),
            });
        }
    };
    if !rpm.is_finite() || rpm.abs() > max_rpm {
        return Err(MechanicalActionError::ValueOutOfRange {
            api: "motor.set_speed",
            value: rpm,
            min: -max_rpm,
            max: max_rpm,
        });
    }
    state.target_value = rpm;
    Ok(())
}

/// Sets a motor's target angular velocity in SI units (`rad/s`).
pub fn set_motor_angular_velocity(
    mechanical: &mut FxHashMap<WorldPos, MechanicalState>,
    pos: WorldPos,
    rad_per_s: f32,
) -> Result<(), MechanicalActionError> {
    let state = mechanical
        .get_mut(&pos)
        .ok_or(MechanicalActionError::MissingMechanical)?;
    let max_rpm = match &state.kind {
        MechanicalKind::Motor { max_rpm } => *max_rpm,
        other => {
            return Err(MechanicalActionError::WrongKind {
                expected: "motor",
                actual: kind_name(other),
            });
        }
    };
    let max_rad_per_s = max_rpm * (TAU / 60.0);
    if !rad_per_s.is_finite() || rad_per_s.abs() > max_rad_per_s {
        return Err(MechanicalActionError::ValueOutOfRange {
            api: "actuator.motor_set_angular_velocity",
            value: rad_per_s,
            min: -max_rad_per_s,
            max: max_rad_per_s,
        });
    }
    state.target_value = rad_per_s * (60.0 / TAU);
    Ok(())
}

#[must_use]
pub fn motor_angular_velocity_rad_per_s(state: &MechanicalState) -> Option<f32> {
    matches!(state.kind, MechanicalKind::Motor { .. }).then_some(state.current_value * (TAU / 60.0))
}

pub fn set_piston_target(
    mechanical: &mut FxHashMap<WorldPos, MechanicalState>,
    pos: WorldPos,
    position: f32,
) -> Result<(), MechanicalActionError> {
    let state = mechanical
        .get_mut(&pos)
        .ok_or(MechanicalActionError::MissingMechanical)?;
    let max_extension = match &state.kind {
        MechanicalKind::Piston { max_extension } => f32::from(*max_extension),
        other => {
            return Err(MechanicalActionError::WrongKind {
                expected: "piston",
                actual: kind_name(other),
            });
        }
    };
    if !position.is_finite() || !(0.0..=max_extension).contains(&position) {
        return Err(MechanicalActionError::ValueOutOfRange {
            api: "piston.set_target",
            value: position,
            min: 0.0,
            max: max_extension,
        });
    }
    state.target_value = position;
    Ok(())
}

pub fn set_hinge_angle(
    mechanical: &mut FxHashMap<WorldPos, MechanicalState>,
    pos: WorldPos,
    angle_rad: f32,
) -> Result<(), MechanicalActionError> {
    let state = mechanical
        .get_mut(&pos)
        .ok_or(MechanicalActionError::MissingMechanical)?;
    let max_angle = match &state.kind {
        MechanicalKind::Hinge { max_angle } => *max_angle,
        other => {
            return Err(MechanicalActionError::WrongKind {
                expected: "hinge",
                actual: kind_name(other),
            });
        }
    };
    if !angle_rad.is_finite() || angle_rad.abs() > max_angle {
        return Err(MechanicalActionError::ValueOutOfRange {
            api: "hinge.set_angle",
            value: angle_rad,
            min: -max_angle,
            max: max_angle,
        });
    }
    state.target_value = angle_rad;
    Ok(())
}

pub fn set_rotator_rate(
    mechanical: &mut FxHashMap<WorldPos, MechanicalState>,
    pos: WorldPos,
    rad_per_s: f32,
) -> Result<(), MechanicalActionError> {
    let state = mechanical
        .get_mut(&pos)
        .ok_or(MechanicalActionError::MissingMechanical)?;
    if !matches!(state.kind, MechanicalKind::Rotator) {
        return Err(MechanicalActionError::WrongKind {
            expected: "rotator",
            actual: kind_name(&state.kind),
        });
    }
    if !rad_per_s.is_finite() {
        return Err(MechanicalActionError::ValueOutOfRange {
            api: "rotator.set_rate",
            value: rad_per_s,
            min: f32::NEG_INFINITY,
            max: f32::INFINITY,
        });
    }
    state.target_value = rad_per_s;
    Ok(())
}

pub fn apply_signal_input(state: &mut MechanicalState, strength: SignalStrength) {
    let clamped = strength.min(MAX_SIGNAL_STRENGTH);
    state.signal_input = clamped;
    let frac = f32::from(clamped) / f32::from(MAX_SIGNAL_STRENGTH);
    state.target_value = match state.kind {
        MechanicalKind::Piston { max_extension } => f32::from(max_extension) * frac,
        MechanicalKind::Motor { max_rpm } => max_rpm * frac,
        MechanicalKind::Hinge { max_angle } => max_angle * frac,
        MechanicalKind::Rotator => TAU * frac,
    };
}

pub fn apply_signal_events_to_mechanical(
    events: &[SignalActuatorEvent],
    states: &mut FxHashMap<WorldPos, MechanicalState>,
) {
    for event in events {
        match *event {
            SignalActuatorEvent::Piston { pos, strength }
            | SignalActuatorEvent::Motor { pos, strength } => {
                if let Some(state) = states.get_mut(&pos) {
                    apply_signal_input(state, strength);
                }
            }
            _ => {}
        }
    }
}

pub fn step_mechanical(
    states: &mut FxHashMap<WorldPos, MechanicalState>,
    dt_seconds: f32,
    config: MechanicalStepConfig,
) {
    if dt_seconds <= 0.0 {
        return;
    }
    let mut positions = states.keys().copied().collect::<Vec<_>>();
    positions.sort_by_key(|p| (p.x, p.y, p.z));

    for pos in positions {
        let state = states.get_mut(&pos).expect("mechanical state exists");
        match state.kind {
            MechanicalKind::Piston { max_extension } => {
                let target = state.target_value.clamp(0.0, f32::from(max_extension));
                state.target_value = target;
                let max_step = config.piston_speed_m_per_s.max(0.0) * dt_seconds;
                state.current_value = slew_toward(state.current_value, target, max_step);
            }
            MechanicalKind::Motor { max_rpm } => {
                let target = state.target_value.clamp(-max_rpm.abs(), max_rpm.abs());
                state.target_value = target;
                let max_step = config.motor_accel_rpm_per_s.max(0.0) * dt_seconds;
                state.current_value = slew_toward(state.current_value, target, max_step);
            }
            MechanicalKind::Hinge { max_angle } => {
                let target = state.target_value.clamp(-max_angle.abs(), max_angle.abs());
                state.target_value = target;
                let max_step = config.hinge_speed_rad_per_s.max(0.0) * dt_seconds;
                state.current_value = slew_toward(state.current_value, target, max_step);
            }
            MechanicalKind::Rotator => {
                state.current_value =
                    (state.current_value + state.target_value * dt_seconds).rem_euclid(TAU);
            }
        }
    }
}

pub fn apply_joint_constraints<S: MechanicalBodyStore>(
    states: &FxHashMap<WorldPos, MechanicalState>,
    joints: &[MechanicalJoint],
    bodies: &mut S,
    dt_seconds: f32,
) -> MechanicalCouplingStats {
    let mut stats = MechanicalCouplingStats::default();
    let dt = f64::from(dt_seconds.max(1e-4));

    for joint in joints {
        let Some(state) = states.get(&joint.block_pos) else {
            stats.missing_states += 1;
            continue;
        };
        let (parent_pos, parent_rot, parent_vel, parent_ang_vel) =
            if let Some(parent_id) = joint.parent_body_id {
                let Some(parent) = bodies.body(parent_id) else {
                    stats.missing_bodies += 1;
                    continue;
                };
                (
                    parent.position,
                    parent.rotation,
                    parent.velocity,
                    parent.angular_velocity,
                )
            } else {
                (DVec3::ZERO, DQuat::IDENTITY, DVec3::ZERO, DVec3::ZERO)
            };

        let Some(child) = bodies.body_mut(joint.child_body_id) else {
            stats.missing_bodies += 1;
            continue;
        };

        let local_axis = joint.axis.normalize_or_zero();
        let world_anchor = parent_pos + parent_rot * joint.anchor_offset;
        let world_axis = (parent_rot * local_axis).normalize_or_zero();

        match state.kind {
            MechanicalKind::Piston { .. } => {
                let target_pos = world_anchor + world_axis * f64::from(state.current_value)
                    - parent_rot * joint.child_local_offset;
                let target_rot = parent_rot;
                match joint.mode {
                    JointCouplingMode::Kinematic => {
                        child.velocity = (target_pos - child.position) / dt;
                        child.position = target_pos;
                        child.rotation = target_rot;
                        child.angular_velocity = parent_ang_vel;
                    }
                    JointCouplingMode::Dynamic { stiffness, damping } => {
                        let pos_err = target_pos - child.position;
                        let rel_vel = child.velocity - parent_vel;
                        child.velocity += (pos_err * stiffness - rel_vel * damping) * dt;
                        child.position += child.velocity * dt;
                        child.rotation = target_rot;
                    }
                }
            }
            MechanicalKind::Motor { .. } => {
                let omega_rad_s = f64::from(state.current_value) * (std::f64::consts::TAU / 60.0);
                let target_ang_vel = parent_ang_vel + world_axis * omega_rad_s;
                match joint.mode {
                    JointCouplingMode::Kinematic => {
                        let delta = DQuat::from_axis_angle(world_axis, omega_rad_s * dt);
                        child.rotation = (delta * child.rotation).normalize();
                        child.angular_velocity = target_ang_vel;
                        let target_pos = world_anchor - child.rotation * joint.child_local_offset;
                        child.velocity = (target_pos - child.position) / dt;
                        child.position = target_pos;
                    }
                    JointCouplingMode::Dynamic { stiffness, damping } => {
                        let vel_err = target_ang_vel - child.angular_velocity;
                        child.angular_velocity += vel_err * (damping.min(1.0 / dt)) * dt;
                        let speed = child.angular_velocity.length();
                        if speed > 0.0 {
                            let axis = child.angular_velocity / speed;
                            let delta = DQuat::from_axis_angle(axis, speed * dt);
                            child.rotation = (delta * child.rotation).normalize();
                        }
                        let target_pos = world_anchor - child.rotation * joint.child_local_offset;
                        let pos_err = target_pos - child.position;
                        child.velocity +=
                            (pos_err * stiffness - (child.velocity - parent_vel) * damping) * dt;
                        child.position += child.velocity * dt;
                    }
                }
            }
            MechanicalKind::Hinge { .. } | MechanicalKind::Rotator => {
                let angle_rad = f64::from(state.current_value);
                let target_rot =
                    (parent_rot * DQuat::from_axis_angle(local_axis, angle_rad)).normalize();
                let target_pos = world_anchor - target_rot * joint.child_local_offset;
                let spin_rate = if matches!(state.kind, MechanicalKind::Rotator) {
                    f64::from(state.target_value)
                } else {
                    0.0
                };
                match joint.mode {
                    JointCouplingMode::Kinematic => {
                        child.velocity = (target_pos - child.position) / dt;
                        child.position = target_pos;
                        child.rotation = target_rot;
                        child.angular_velocity = parent_ang_vel + world_axis * spin_rate;
                    }
                    JointCouplingMode::Dynamic { stiffness, damping } => {
                        let pos_err = target_pos - child.position;
                        child.velocity +=
                            (pos_err * stiffness - (child.velocity - parent_vel) * damping) * dt;
                        child.position += child.velocity * dt;
                        let rot_err = (target_rot * child.rotation.conjugate()).normalize();
                        let (err_axis, err_angle) = rot_err.to_axis_angle();
                        child.angular_velocity += (err_axis * err_angle * stiffness
                            - (child.angular_velocity - parent_ang_vel) * damping)
                            * dt;
                        let speed = child.angular_velocity.length();
                        if speed > 0.0 {
                            let axis = child.angular_velocity / speed;
                            child.rotation = (DQuat::from_axis_angle(axis, speed * dt)
                                * child.rotation)
                                .normalize();
                        }
                    }
                }
            }
        }

        stats.articulated_joints += 1;
    }

    stats
}

#[inline]
fn slew_toward(current: f32, target: f32, max_delta: f32) -> f32 {
    let diff = target - current;
    if diff.abs() <= max_delta {
        target
    } else {
        current + diff.signum() * max_delta
    }
}

#[cfg(test)]
mod tests {
    use glam::{DQuat, DVec3};
    use rustc_hash::FxHashMap;

    use cosmos_core::coord::WorldPos;
    use cosmos_physics::{BodyRegistry, VoxelBody};

    use super::{
        JointCouplingMode, MechanicalJoint, MechanicalKind, MechanicalState, MechanicalStepConfig,
        apply_joint_constraints, apply_signal_input, set_hinge_angle, set_motor_speed,
        set_piston_target, set_rotator_rate, step_mechanical,
    };

    #[test]
    fn motor_speed_updates_target_value() {
        let pos = WorldPos { x: 1, y: 2, z: 3 };
        let mut mechanical = FxHashMap::from_iter([(
            pos,
            MechanicalState {
                kind: MechanicalKind::Motor { max_rpm: 60.0 },
                signal_input: 0,
                current_value: 0.0,
                target_value: 0.0,
            },
        )]);

        set_motor_speed(&mut mechanical, pos, 42.5).expect("set motor speed");

        assert_eq!(
            mechanical
                .get(&pos)
                .expect("motor state should remain present")
                .target_value,
            42.5
        );
    }

    #[test]
    fn piston_target_updates_target_value() {
        let pos = WorldPos { x: 4, y: 5, z: 6 };
        let mut mechanical = FxHashMap::from_iter([(
            pos,
            MechanicalState {
                kind: MechanicalKind::Piston { max_extension: 4 },
                signal_input: 0,
                current_value: 0.0,
                target_value: 0.0,
            },
        )]);

        set_piston_target(&mut mechanical, pos, 3.0).expect("set piston target");

        assert_eq!(
            mechanical
                .get(&pos)
                .expect("piston state should remain present")
                .target_value,
            3.0
        );
    }

    #[test]
    fn piston_motor_hinge_and_rotator_articulate_voxel_bodies() {
        let piston_pos = WorldPos { x: 0, y: 0, z: 0 };
        let motor_pos = WorldPos { x: 1, y: 0, z: 0 };
        let hinge_pos = WorldPos { x: 2, y: 0, z: 0 };
        let rotator_pos = WorldPos { x: 3, y: 0, z: 0 };

        let mut mechanical = FxHashMap::from_iter([
            (
                piston_pos,
                MechanicalState {
                    kind: MechanicalKind::Piston { max_extension: 4 },
                    signal_input: 0,
                    current_value: 0.0,
                    target_value: 0.0,
                },
            ),
            (
                motor_pos,
                MechanicalState {
                    kind: MechanicalKind::Motor { max_rpm: 120.0 },
                    signal_input: 0,
                    current_value: 0.0,
                    target_value: 0.0,
                },
            ),
            (
                hinge_pos,
                MechanicalState {
                    kind: MechanicalKind::Hinge { max_angle: 1.5 },
                    signal_input: 0,
                    current_value: 0.0,
                    target_value: 0.0,
                },
            ),
            (
                rotator_pos,
                MechanicalState {
                    kind: MechanicalKind::Rotator,
                    signal_input: 0,
                    current_value: 0.0,
                    target_value: 0.0,
                },
            ),
        ]);

        apply_signal_input(mechanical.get_mut(&piston_pos).expect("piston"), 15);
        set_motor_speed(&mut mechanical, motor_pos, 60.0).expect("motor speed");
        set_hinge_angle(&mut mechanical, hinge_pos, 1.0).expect("hinge angle");
        set_rotator_rate(&mut mechanical, rotator_pos, std::f32::consts::PI).expect("rotator rate");

        let mut bodies = BodyRegistry::new();
        for id in 1..=4 {
            let mut b = VoxelBody::new(id);
            b.mass = 10.0;
            bodies.insert(b);
        }

        let joints = vec![
            MechanicalJoint {
                block_pos: piston_pos,
                parent_body_id: None,
                child_body_id: 1,
                anchor_offset: DVec3::new(0.0, 2.0, 0.0),
                child_local_offset: DVec3::ZERO,
                axis: DVec3::Y,
                mode: JointCouplingMode::Kinematic,
            },
            MechanicalJoint {
                block_pos: motor_pos,
                parent_body_id: None,
                child_body_id: 2,
                anchor_offset: DVec3::new(5.0, 0.0, 0.0),
                child_local_offset: DVec3::ZERO,
                axis: DVec3::Y,
                mode: JointCouplingMode::Kinematic,
            },
            MechanicalJoint {
                block_pos: hinge_pos,
                parent_body_id: None,
                child_body_id: 3,
                anchor_offset: DVec3::new(10.0, 0.0, 0.0),
                child_local_offset: DVec3::new(1.0, 0.0, 0.0),
                axis: DVec3::Z,
                mode: JointCouplingMode::Kinematic,
            },
            MechanicalJoint {
                block_pos: rotator_pos,
                parent_body_id: None,
                child_body_id: 4,
                anchor_offset: DVec3::new(15.0, 0.0, 0.0),
                child_local_offset: DVec3::ZERO,
                axis: DVec3::Y,
                mode: JointCouplingMode::Kinematic,
            },
        ];

        for _ in 0..40 {
            step_mechanical(&mut mechanical, 0.05, MechanicalStepConfig::default());
            let stats = apply_joint_constraints(&mechanical, &joints, &mut bodies, 0.05);
            assert_eq!(stats.articulated_joints, 4);
        }

        // Piston fully extended to 4.0m along +Y from anchor (0, 2, 0) -> y = 6.0
        assert!((mechanical[&piston_pos].current_value - 4.0).abs() < 1e-4);
        assert!((bodies.get(1).expect("piston body").position.y - 6.0).abs() < 1e-4);

        // Motor running at 60 RPM -> 2*pi rad/s around +Y
        assert!((mechanical[&motor_pos].current_value - 60.0).abs() < 1e-4);
        assert!(
            (bodies.get(2).expect("motor body").angular_velocity.y - std::f64::consts::TAU).abs()
                < 1e-3
        );

        // Hinge reached 1.0 rad around Z -> child_local_offset (1, 0, 0) rotated by 1 rad
        assert!((mechanical[&hinge_pos].current_value - 1.0).abs() < 1e-4);
        let expected_rot = DQuat::from_axis_angle(DVec3::Z, 1.0);
        let expected_pos = DVec3::new(10.0, 0.0, 0.0) - expected_rot * DVec3::new(1.0, 0.0, 0.0);
        assert!((bodies.get(3).expect("hinge body").position - expected_pos).length() < 1e-4);

        // Rotator continuous 2.0 seconds * pi rad/s = 2*pi -> wrapped to ~0 mod 2*pi, rotated cleanly
        assert!(mechanical[&rotator_pos].current_value >= 0.0);
        assert!(mechanical[&rotator_pos].current_value < std::f32::consts::TAU);
    }
}
