use serde::{Deserialize, Serialize};

pub type SignalStrength = u8;
pub type SignalChannel = u8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GateKind {
    And,
    Or,
    Not,
    Xor,
    Latch,
    Comparator,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SensorKind {
    Temperature,
    Light,
    Pressure,
    EntityDetect,
    ItemDetect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActuatorKind {
    Piston,
    Motor,
    Valve,
    Lamp,
    Dispenser,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SignalBehavior {
    None,
    Wire { max_channels: u8 },
    Source { strength: SignalStrength },
    Gate(GateKind),
    Sensor(SensorKind),
    Actuator(ActuatorKind),
    Timer { period_ticks: u32 },
}
