use cosmos_core::signal::SignalStrength;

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
