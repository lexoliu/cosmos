use cosmos_core::coord::ChunkCoord;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalStepConfig {
    pub dt_seconds: f32,
    pub convection_threshold_kelvin: f32,
    pub radiation_constant: f32,
}

impl Default for ThermalStepConfig {
    fn default() -> Self {
        Self {
            dt_seconds: 0.05,
            convection_threshold_kelvin: 5.0,
            radiation_constant: 0.001,
        }
    }
}

pub fn step_thermal(_active: &[ChunkCoord], _config: ThermalStepConfig) {
    // Phase 3 implementation lands later; scaffold keeps simulation API stable.
}
