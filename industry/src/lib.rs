#![forbid(unsafe_code)]

pub mod agriculture;
pub mod catalog;
pub mod logistics;
pub mod machine;
pub mod mechanical;
pub mod power;
pub mod signal_network;

pub use agriculture::{
    AgriCatchUpStats, AgriEnvSummary, AgricultureActionError, AgricultureConfig,
    AgricultureContext, AgricultureStepStats, ChunkAgriData, CropState, SoilState,
    catch_up_chunk_agriculture, compute_light_at, compute_light_with_lamps, crop_for_seed_material,
    fertilize_crop, harvest_crop, plant_crop, sapling_light, step_agriculture,
    step_agriculture_active, step_agriculture_with_context,
};
pub use catalog::{
    IndustryAssetError, MachineDef, MachineRegistry, StaticMachineDef, validate_crops,
    validate_recipes,
};
pub use cosmos_core::item::ItemStack;
pub use logistics::{
    HopperRouteConfig, LogisticsActionError, LogisticsKind, LogisticsNetwork, LogisticsRegistries,
    LogisticsState, LogisticsStepStats, PumpRouteConfig, SorterRouteConfig,
};
pub use machine::{MachineState, MachineStatus, MachineTickResult, step_machines_with_power};
pub use mechanical::{
    JointCouplingMode, MechanicalActionError, MechanicalBodyStore, MechanicalCouplingStats,
    MechanicalJoint, MechanicalKind, MechanicalState, MechanicalStepConfig,
    apply_joint_constraints, apply_signal_events_to_mechanical, apply_signal_input,
    motor_angular_velocity_rad_per_s, set_hinge_angle, set_motor_angular_velocity, set_motor_speed,
    set_piston_target, set_rotator_rate, step_mechanical,
};
pub use power::{
    GeneratorCatchUpReport, GeneratorKind, GeneratorState, PowerConsumer, PowerGridState,
    PowerNetwork, PowerStepStats,
};
pub use signal_network::{
    ActuatorConfig, ActuatorState, GateConfig, MAX_SIGNAL_STRENGTH, SIGNAL_CHANNEL_COUNT,
    SensorConfig, SignalActuatorEvent, SignalNetworkState, SignalStepStats, SignalVoxelState,
    SignalWorldInputs, TimerState, step_signals, step_signals_active,
};

#[must_use]
pub fn machine_power_demand_milliwatts(machine: Option<&MachineDef>) -> i32 {
    machine
        .map(|machine| (machine.base_power_watts * 1000.0).round() as i32)
        .unwrap_or(0)
}

#[must_use]
pub const fn power_satisfaction_milli(powered: bool) -> u16 {
    if powered { 1000 } else { 0 }
}

#[must_use]
pub fn power_satisfaction_ratio_milli(satisfaction: f32) -> u16 {
    (satisfaction.clamp(0.0, 1.0) * 1000.0).round() as u16
}
