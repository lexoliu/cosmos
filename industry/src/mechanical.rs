use std::fmt::{Display, Formatter};

use cosmos_core::coord::WorldPos;
use cosmos_core::signal::SignalStrength;
use rustc_hash::FxHashMap;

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
    if rpm.abs() > max_rpm {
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
    if !(0.0..=max_extension).contains(&position) {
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

#[cfg(test)]
mod tests {
    use super::{MechanicalKind, MechanicalState, set_motor_speed, set_piston_target};
    use cosmos_core::coord::WorldPos;
    use rustc_hash::FxHashMap;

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
}
