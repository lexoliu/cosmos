#![forbid(unsafe_code)]

pub mod agriculture;
pub mod catalog;
pub mod logistics;
pub mod machine;
pub mod mechanical;
pub mod power;
pub mod signal_network;

pub use agriculture::{
    AgricultureConfig, AgricultureStepStats, ChunkAgriData, CropState, SoilState, step_agriculture,
};
pub use catalog::{MachineDef, MachineRegistry, StaticMachineDef};
pub use cosmos_core::item::ItemStack;
pub use logistics::{LogisticsKind, LogisticsState};
pub use machine::{MachineState, MachineStatus};
pub use mechanical::{MechanicalKind, MechanicalState};
pub use power::PowerNetwork;
pub use signal_network::{SignalNetworkState, SignalVoxelState};

#[must_use]
pub fn machine_power_demand_milliwatts(machine: Option<&MachineDef>) -> i32 {
    machine
        .map(|machine| (machine.base_power_watts * 1000.0).round() as i32)
        .unwrap_or(0)
}

#[must_use]
pub const fn power_satisfaction_milli(powered: bool) -> u16 {
    if powered {
        1000
    } else {
        0
    }
}
