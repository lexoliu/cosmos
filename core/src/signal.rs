use serde::{Deserialize, Serialize};

/// Discrete signal strength carried on a wire channel.
pub type SignalStrength = u8;
/// Zero-based multiplexed signal channel index.
pub type SignalChannel = u8;

/// Combinational or sequential logic gate function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GateKind {
    /// Logical conjunction.
    And,
    /// Logical disjunction.
    Or,
    /// Logical negation.
    Not,
    /// Exclusive disjunction.
    Xor,
    /// Bistable state latch.
    Latch,
    /// Analog strength comparator.
    Comparator,
}

/// Physical quantity measured by a signal sensor block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SensorKind {
    /// Local voxel temperature sensor.
    Temperature,
    /// Ambient light intensity sensor.
    Light,
    /// Local fluid or gas pressure sensor.
    Pressure,
    /// Proximity actor/entity detector.
    EntityDetect,
    /// Inventory or dropped-item detector.
    ItemDetect,
}

/// Mechanical or visual action driven by a signal actuator block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActuatorKind {
    /// Linear push/pull piston.
    Piston,
    /// Rotary torque actuator.
    Motor,
    /// Fluid or gas flow valve.
    Valve,
    /// Switchable light emitter.
    Lamp,
    /// Item or fluid dispenser.
    Dispenser,
}

/// Signal-network participation role of a voxel material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SignalBehavior {
    /// Does not participate in signal routing.
    None,
    /// Conductive signal wire supporting up to `max_channels` channels.
    Wire {
        /// Maximum simultaneous channels carried by this wire.
        max_channels: u8,
    },
    /// Constant-strength signal emitter.
    Source {
        /// Output signal strength.
        strength: SignalStrength,
    },
    /// Logic gate evaluating incoming channels.
    Gate(GateKind),
    /// Environmental or entity sensor.
    Sensor(SensorKind),
    /// Signal-driven actuator.
    Actuator(ActuatorKind),
    /// Periodic pulse generator.
    Timer {
        /// Pulse period in simulation ticks.
        period_ticks: u32,
    },
}
