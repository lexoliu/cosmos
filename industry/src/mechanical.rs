//! Mechanical actuators (`Piston`, `Motor`, `Hinge`, `Rotator`) and constrained
//! `VoxelBody` sub-assembly articulation.

use std::collections::HashMap;
use std::f32::consts::TAU;
use std::fmt::{Display, Formatter};
use std::hash::BuildHasher;

use glam::{DQuat, DVec3};

use cosmos_core::coord::WorldPos;
use cosmos_core::signal::SignalStrength;
use cosmos_physics::{BodyRegistry, VoxelBody};

use crate::signal_network::{MAX_SIGNAL_STRENGTH, SignalActuatorEvent};

/// Runtime state for a mechanical actuator block.
#[derive(Debug, Clone, PartialEq)]
pub struct MechanicalState {
    /// Actuator archetype and physical limits.
    pub kind: MechanicalKind,
    /// Last received 4-bit signal strength (`0..=15`).
    pub signal_input: SignalStrength,
    /// Current articulated value (`m` extension, `rad/s` angular velocity, or `rad` angle).
    pub current_value: f32,
    /// Target articulated value (`m`, `rad/s`, or `rad`).
    pub target_value: f32,
}

/// Mechanical actuator kind and SI operating limits.
#[derive(Debug, Clone, PartialEq)]
pub enum MechanicalKind {
    /// Linear actuator extending up to `max_extension` metres.
    Piston {
        /// Maximum extension in metres (`m`).
        max_extension: u8,
    },
    /// Rotary drive spinning up to `max_angular_velocity_rad_per_s` (`rad/s`).
    Motor {
        /// Maximum angular velocity in radians per second (`rad/s`).
        max_angular_velocity_rad_per_s: f32,
    },
    /// Angular servo rotating up to `±max_angle` radians.
    Hinge {
        /// Maximum hinge angle magnitude in radians (`rad`).
        max_angle: f32,
    },
    /// Continuous 360-degree rotator driven at `target_value` (`rad/s`).
    Rotator,
}

/// Typed validation error returned when updating a mechanical block's target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MechanicalActionError {
    /// No mechanical block exists at the queried position.
    MissingMechanical,
    /// Target block has a different [`MechanicalKind`] than the command requires.
    WrongKind {
        /// Expected kind name.
        expected: &'static str,
        /// Actual kind name.
        actual: &'static str,
    },
    /// Requested setpoint exceeds physical limits or is non-finite.
    ValueOutOfRange {
        /// API identifier that rejected the value.
        api: &'static str,
        /// Rejected setpoint.
        value: f32,
        /// Minimum allowed setpoint.
        min: f32,
        /// Maximum allowed setpoint.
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

/// Kinematic slew rates applied per tick when advancing `MechanicalState::current_value`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MechanicalStepConfig {
    /// Piston linear travel speed in `m/s`.
    pub piston_speed_m_per_s: f32,
    /// Motor angular acceleration in `rad/s²`.
    pub motor_accel_rad_per_s2: f32,
    /// Hinge angular slew speed in `rad/s`.
    pub hinge_speed_rad_per_s: f32,
}

impl Default for MechanicalStepConfig {
    fn default() -> Self {
        Self {
            piston_speed_m_per_s: 2.0,
            motor_accel_rad_per_s2: 12.0,
            hinge_speed_rad_per_s: 2.5,
        }
    }
}

/// Coupling strategy linking a mechanical block to a `VoxelBody` sub-assembly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JointCouplingMode {
    /// Directly constrains child `VoxelBody` pose and velocity to the joint frame.
    Kinematic,
    /// Drives child `VoxelBody` velocity/angular velocity via spring-damper forces.
    Dynamic {
        /// Positional/angular spring stiffness.
        stiffness: f64,
        /// Relative velocity damping coefficient.
        damping: f64,
    },
}

/// Constraint connecting a mechanical block to a child `VoxelBody` (optionally parented to another `VoxelBody`).
#[derive(Debug, Clone, PartialEq)]
pub struct MechanicalJoint {
    /// World position of the driving mechanical block.
    pub block_pos: WorldPos,
    /// Optional parent `VoxelBody` ID (`None` anchors to static world coordinates).
    pub parent_body_id: Option<u64>,
    /// Articulated child `VoxelBody` ID.
    pub child_body_id: u64,
    /// Anchor offset in parent-local (or world, when unparented) coordinates (`m`).
    pub anchor_offset: DVec3,
    /// Offset from child body origin to the joint pivot (`m`).
    pub child_local_offset: DVec3,
    /// Unit joint axis in parent-local (or world) coordinates.
    pub axis: DVec3,
    /// Kinematic vs spring-damper dynamic coupling mode.
    pub mode: JointCouplingMode,
}

/// Summary statistics from applying mechanical joint constraints to `VoxelBody` instances.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MechanicalCouplingStats {
    /// Number of joints successfully articulated this step.
    pub articulated_joints: usize,
    /// Number of joints whose `block_pos` lacked a `MechanicalState`.
    pub missing_states: usize,
    /// Number of joints whose parent or child `VoxelBody` was not found.
    pub missing_bodies: usize,
}

/// Trait abstracting lookup of mutable `VoxelBody` instances for joint articulation.
pub trait MechanicalBodyStore {
    /// Returns an immutable reference to body `id`.
    fn body(&self, id: u64) -> Option<&VoxelBody>;
    /// Returns a mutable reference to body `id`.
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

impl<S: BuildHasher> MechanicalBodyStore for HashMap<u64, VoxelBody, S> {
    fn body(&self, id: u64) -> Option<&VoxelBody> {
        self.get(&id)
    }

    fn body_mut(&mut self, id: u64) -> Option<&mut VoxelBody> {
        self.get_mut(&id)
    }
}

/// Returns the canonical lowercase identifier for `kind`.
#[must_use]
pub const fn kind_name(kind: &MechanicalKind) -> &'static str {
    match kind {
        MechanicalKind::Piston { .. } => "piston",
        MechanicalKind::Motor { .. } => "motor",
        MechanicalKind::Hinge { .. } => "hinge",
        MechanicalKind::Rotator => "rotator",
    }
}

/// Sets a motor's target angular velocity in SI units (`rad/s`).
///
/// # Errors
///
/// Returns [`MechanicalActionError`] if `pos` is missing, not a motor, or outside
/// `±max_angular_velocity_rad_per_s`.
pub fn set_motor_angular_velocity<S: BuildHasher>(
    mechanical: &mut HashMap<WorldPos, MechanicalState, S>,
    pos: WorldPos,
    rad_per_s: f32,
) -> Result<(), MechanicalActionError> {
    let state = mechanical
        .get_mut(&pos)
        .ok_or(MechanicalActionError::MissingMechanical)?;
    let max_rad_per_s = match &state.kind {
        MechanicalKind::Motor {
            max_angular_velocity_rad_per_s,
        } => *max_angular_velocity_rad_per_s,
        other => {
            return Err(MechanicalActionError::WrongKind {
                expected: "motor",
                actual: kind_name(other),
            });
        }
    };
    if !rad_per_s.is_finite() || rad_per_s.abs() > max_rad_per_s {
        return Err(MechanicalActionError::ValueOutOfRange {
            api: "actuator.motor_set_angular_velocity",
            value: rad_per_s,
            min: -max_rad_per_s,
            max: max_rad_per_s,
        });
    }
    state.target_value = rad_per_s;
    Ok(())
}

/// Returns the motor's current angular velocity in SI units (`rad/s`), or `None` if not a motor.
#[must_use]
pub const fn motor_angular_velocity_rad_per_s(state: &MechanicalState) -> Option<f32> {
    if matches!(state.kind, MechanicalKind::Motor { .. }) {
        Some(state.current_value)
    } else {
        None
    }
}

/// Sets a piston's target extension in metres (`0.0..=max_extension`).
///
/// # Errors
///
/// Returns [`MechanicalActionError`] if `pos` is missing, not a piston, or out of range.
pub fn set_piston_target<S: BuildHasher>(
    mechanical: &mut HashMap<WorldPos, MechanicalState, S>,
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

/// Sets a hinge's target angle in radians (`±max_angle`).
///
/// # Errors
///
/// Returns [`MechanicalActionError`] if `pos` is missing, not a hinge, or out of range.
pub fn set_hinge_angle<S: BuildHasher>(
    mechanical: &mut HashMap<WorldPos, MechanicalState, S>,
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

/// Sets a continuous rotator's angular rate in radians per second (`rad/s`).
///
/// # Errors
///
/// Returns [`MechanicalActionError`] if `pos` is missing, not a rotator, or non-finite.
pub fn set_rotator_rate<S: BuildHasher>(
    mechanical: &mut HashMap<WorldPos, MechanicalState, S>,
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

/// Maps a 4-bit signal strength (`0..=15`) linearly onto `state.target_value`.
pub fn apply_signal_input(state: &mut MechanicalState, strength: SignalStrength) {
    let clamped = strength.min(MAX_SIGNAL_STRENGTH);
    state.signal_input = clamped;
    let frac = f32::from(clamped) / f32::from(MAX_SIGNAL_STRENGTH);
    state.target_value = match state.kind {
        MechanicalKind::Piston { max_extension } => f32::from(max_extension) * frac,
        MechanicalKind::Motor {
            max_angular_velocity_rad_per_s,
        } => max_angular_velocity_rad_per_s * frac,
        MechanicalKind::Hinge { max_angle } => max_angle * frac,
        MechanicalKind::Rotator => TAU * frac,
    };
}

/// Applies signal actuator events (`Piston`, `Motor`) to matching mechanical block states.
pub fn apply_signal_events_to_mechanical<S: BuildHasher>(
    events: &[SignalActuatorEvent],
    states: &mut HashMap<WorldPos, MechanicalState, S>,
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

/// Advances `current_value` toward `target_value` across all mechanical blocks in deterministic order.
///
/// # Panics
///
/// Panics if a collected key is concurrently removed (unreachable under exclusive `&mut` access).
pub fn step_mechanical<S: BuildHasher>(
    states: &mut HashMap<WorldPos, MechanicalState, S>,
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
            MechanicalKind::Motor {
                max_angular_velocity_rad_per_s,
            } => {
                let limit = max_angular_velocity_rad_per_s.abs();
                let target = state.target_value.clamp(-limit, limit);
                state.target_value = target;
                let max_step = config.motor_accel_rad_per_s2.max(0.0) * dt_seconds;
                state.current_value = slew_toward(state.current_value, target, max_step);
            }
            MechanicalKind::Hinge { max_angle } => {
                let target = state.target_value.clamp(-max_angle.abs(), max_angle.abs());
                state.target_value = target;
                let max_step = config.hinge_speed_rad_per_s.max(0.0) * dt_seconds;
                state.current_value = slew_toward(state.current_value, target, max_step);
            }
            MechanicalKind::Rotator => {
                state.current_value = state
                    .target_value
                    .mul_add(dt_seconds, state.current_value)
                    .rem_euclid(TAU);
            }
        }
    }
}

/// Applies mechanical joint constraints to `VoxelBody` sub-assemblies in `bodies`.
pub fn apply_joint_constraints<S: MechanicalBodyStore, H: BuildHasher>(
    states: &HashMap<WorldPos, MechanicalState, H>,
    joints: &[MechanicalJoint],
    bodies: &mut S,
    dt_seconds: f32,
) -> MechanicalCouplingStats {
    let mut coupling_stats = MechanicalCouplingStats::default();
    let dt = f64::from(dt_seconds.max(1e-4));

    for joint in joints {
        let Some(state) = states.get(&joint.block_pos) else {
            coupling_stats.missing_states += 1;
            continue;
        };
        let Some(parent_frame) = read_parent_frame(joint.parent_body_id, bodies) else {
            coupling_stats.missing_bodies += 1;
            continue;
        };
        let Some(child) = bodies.body_mut(joint.child_body_id) else {
            coupling_stats.missing_bodies += 1;
            continue;
        };

        articulate_single_joint(state, joint, parent_frame, child, dt);
        coupling_stats.articulated_joints += 1;
    }

    coupling_stats
}

#[derive(Clone, Copy)]
struct ParentFrame {
    position: DVec3,
    rotation: DQuat,
    velocity: DVec3,
    angular_velocity: DVec3,
}

fn read_parent_frame<S: MechanicalBodyStore>(
    parent_body_id: Option<u64>,
    bodies: &S,
) -> Option<ParentFrame> {
    if let Some(parent_id) = parent_body_id {
        let parent = bodies.body(parent_id)?;
        Some(ParentFrame {
            position: parent.position,
            rotation: parent.rotation,
            velocity: parent.velocity,
            angular_velocity: parent.angular_velocity,
        })
    } else {
        Some(ParentFrame {
            position: DVec3::ZERO,
            rotation: DQuat::IDENTITY,
            velocity: DVec3::ZERO,
            angular_velocity: DVec3::ZERO,
        })
    }
}

fn articulate_single_joint(
    state: &MechanicalState,
    joint: &MechanicalJoint,
    parent: ParentFrame,
    child: &mut VoxelBody,
    dt: f64,
) {
    let local_axis = joint.axis.normalize_or_zero();
    let world_anchor = parent.position + parent.rotation * joint.anchor_offset;
    let world_axis = (parent.rotation * local_axis).normalize_or_zero();

    match state.kind {
        MechanicalKind::Piston { .. } => {
            let target_pos = world_anchor + world_axis * f64::from(state.current_value)
                - parent.rotation * joint.child_local_offset;
            match joint.mode {
                JointCouplingMode::Kinematic => {
                    child.velocity = (target_pos - child.position) / dt;
                    child.position = target_pos;
                    child.rotation = parent.rotation;
                    child.angular_velocity = parent.angular_velocity;
                }
                JointCouplingMode::Dynamic { stiffness, damping } => {
                    let pos_err = target_pos - child.position;
                    let rel_vel = child.velocity - parent.velocity;
                    child.velocity += (pos_err * stiffness - rel_vel * damping) * dt;
                    child.position += child.velocity * dt;
                    child.rotation = parent.rotation;
                }
            }
        }
        MechanicalKind::Motor { .. } => {
            let omega_rad_s = f64::from(state.current_value);
            let target_ang_vel = parent.angular_velocity + world_axis * omega_rad_s;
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
                    child.angular_velocity += vel_err * damping.min(1.0 / dt) * dt;
                    integrate_child_rotation(child, dt);
                    let target_pos = world_anchor - child.rotation * joint.child_local_offset;
                    let pos_err = target_pos - child.position;
                    child.velocity +=
                        (pos_err * stiffness - (child.velocity - parent.velocity) * damping) * dt;
                    child.position += child.velocity * dt;
                }
            }
        }
        MechanicalKind::Hinge { .. } | MechanicalKind::Rotator => {
            let angle_rad = f64::from(state.current_value);
            let target_rot =
                (parent.rotation * DQuat::from_axis_angle(local_axis, angle_rad)).normalize();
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
                    child.angular_velocity = parent.angular_velocity + world_axis * spin_rate;
                }
                JointCouplingMode::Dynamic { stiffness, damping } => {
                    let pos_err = target_pos - child.position;
                    child.velocity +=
                        (pos_err * stiffness - (child.velocity - parent.velocity) * damping) * dt;
                    child.position += child.velocity * dt;
                    let rot_err = (target_rot * child.rotation.conjugate()).normalize();
                    let (err_axis, err_angle) = rot_err.to_axis_angle();
                    child.angular_velocity += (err_axis * err_angle * stiffness
                        - (child.angular_velocity - parent.angular_velocity) * damping)
                        * dt;
                    integrate_child_rotation(child, dt);
                }
            }
        }
    }
}

fn integrate_child_rotation(child: &mut VoxelBody, dt: f64) {
    let speed = child.angular_velocity.length();
    if speed > 0.0 {
        let axis = child.angular_velocity / speed;
        child.rotation = (DQuat::from_axis_angle(axis, speed * dt) * child.rotation).normalize();
    }
}

#[inline]
fn slew_toward(current: f32, target: f32, max_delta: f32) -> f32 {
    let diff = target - current;
    if diff.abs() <= max_delta {
        target
    } else {
        diff.signum().mul_add(max_delta, current)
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
        apply_joint_constraints, apply_signal_input, set_hinge_angle, set_motor_angular_velocity,
        set_piston_target, set_rotator_rate, step_mechanical,
    };

    #[test]
    fn motor_angular_velocity_updates_target_value() {
        let pos = WorldPos { x: 1, y: 2, z: 3 };
        let mut mechanical = FxHashMap::from_iter([(
            pos,
            MechanicalState {
                kind: MechanicalKind::Motor {
                    max_angular_velocity_rad_per_s: 10.0,
                },
                signal_input: 0,
                current_value: 0.0,
                target_value: 0.0,
            },
        )]);

        set_motor_angular_velocity(&mut mechanical, pos, 4.5).expect("set motor angular velocity");

        assert!(
            (mechanical
                .get(&pos)
                .expect("motor state should remain present")
                .target_value
                - 4.5)
                .abs()
                < 1e-6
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

        assert!(
            (mechanical
                .get(&pos)
                .expect("piston state should remain present")
                .target_value
                - 3.0)
                .abs()
                < 1e-6
        );
    }

    fn build_articulation_fixture() -> (
        FxHashMap<WorldPos, MechanicalState>,
        BodyRegistry,
        Vec<MechanicalJoint>,
        [WorldPos; 4],
    ) {
        let positions = [
            WorldPos { x: 0, y: 0, z: 0 },
            WorldPos { x: 1, y: 0, z: 0 },
            WorldPos { x: 2, y: 0, z: 0 },
            WorldPos { x: 3, y: 0, z: 0 },
        ];
        let mechanical = FxHashMap::from_iter([
            (
                positions[0],
                MechanicalState {
                    kind: MechanicalKind::Piston { max_extension: 4 },
                    signal_input: 0,
                    current_value: 0.0,
                    target_value: 0.0,
                },
            ),
            (
                positions[1],
                MechanicalState {
                    kind: MechanicalKind::Motor {
                        max_angular_velocity_rad_per_s: 12.0,
                    },
                    signal_input: 0,
                    current_value: 0.0,
                    target_value: 0.0,
                },
            ),
            (
                positions[2],
                MechanicalState {
                    kind: MechanicalKind::Hinge { max_angle: 1.5 },
                    signal_input: 0,
                    current_value: 0.0,
                    target_value: 0.0,
                },
            ),
            (
                positions[3],
                MechanicalState {
                    kind: MechanicalKind::Rotator,
                    signal_input: 0,
                    current_value: 0.0,
                    target_value: 0.0,
                },
            ),
        ]);
        let mut bodies = BodyRegistry::new();
        for id in 1..=4 {
            let mut body = VoxelBody::new(id);
            body.mass = 10.0;
            bodies.insert(body);
        }
        let joints = vec![
            MechanicalJoint {
                block_pos: positions[0],
                parent_body_id: None,
                child_body_id: 1,
                anchor_offset: DVec3::new(0.0, 2.0, 0.0),
                child_local_offset: DVec3::ZERO,
                axis: DVec3::Y,
                mode: JointCouplingMode::Kinematic,
            },
            MechanicalJoint {
                block_pos: positions[1],
                parent_body_id: None,
                child_body_id: 2,
                anchor_offset: DVec3::new(5.0, 0.0, 0.0),
                child_local_offset: DVec3::ZERO,
                axis: DVec3::Y,
                mode: JointCouplingMode::Kinematic,
            },
            MechanicalJoint {
                block_pos: positions[2],
                parent_body_id: None,
                child_body_id: 3,
                anchor_offset: DVec3::new(10.0, 0.0, 0.0),
                child_local_offset: DVec3::new(1.0, 0.0, 0.0),
                axis: DVec3::Z,
                mode: JointCouplingMode::Kinematic,
            },
            MechanicalJoint {
                block_pos: positions[3],
                parent_body_id: None,
                child_body_id: 4,
                anchor_offset: DVec3::new(15.0, 0.0, 0.0),
                child_local_offset: DVec3::ZERO,
                axis: DVec3::Y,
                mode: JointCouplingMode::Kinematic,
            },
        ];
        (mechanical, bodies, joints, positions)
    }

    #[test]
    fn piston_motor_hinge_and_rotator_articulate_voxel_bodies() {
        let (mut mechanical, mut bodies, joints, positions) = build_articulation_fixture();

        apply_signal_input(mechanical.get_mut(&positions[0]).expect("piston"), 15);
        set_motor_angular_velocity(&mut mechanical, positions[1], std::f32::consts::TAU)
            .expect("motor angular velocity");
        set_hinge_angle(&mut mechanical, positions[2], 1.0).expect("hinge angle");
        set_rotator_rate(&mut mechanical, positions[3], std::f32::consts::PI)
            .expect("rotator rate");

        for _ in 0..40 {
            step_mechanical(&mut mechanical, 0.05, MechanicalStepConfig::default());
            let coupling_stats = apply_joint_constraints(&mechanical, &joints, &mut bodies, 0.05);
            assert_eq!(coupling_stats.articulated_joints, 4);
        }

        assert!((mechanical[&positions[0]].current_value - 4.0).abs() < 1e-4);
        assert!((bodies.get(1).expect("piston body").position.y - 6.0).abs() < 1e-4);

        assert!((mechanical[&positions[1]].current_value - std::f32::consts::TAU).abs() < 1e-4);
        assert!(
            (bodies.get(2).expect("motor body").angular_velocity.y - std::f64::consts::TAU).abs()
                < 1e-3
        );

        assert!((mechanical[&positions[2]].current_value - 1.0).abs() < 1e-4);
        let expected_rot = DQuat::from_axis_angle(DVec3::Z, 1.0);
        let expected_pos = DVec3::new(10.0, 0.0, 0.0) - expected_rot * DVec3::new(1.0, 0.0, 0.0);
        assert!((bodies.get(3).expect("hinge body").position - expected_pos).length() < 1e-4);

        assert!(mechanical[&positions[3]].current_value >= 0.0);
        assert!(mechanical[&positions[3]].current_value < std::f32::consts::TAU);
    }
}
