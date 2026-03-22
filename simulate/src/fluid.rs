use cosmos_core::coord::ChunkCoord;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluidStepConfig {
    pub dt_seconds: f32,
    pub equalize_every_n_ticks: u32,
}

impl Default for FluidStepConfig {
    fn default() -> Self {
        Self {
            dt_seconds: 0.05,
            equalize_every_n_ticks: 4,
        }
    }
}

pub fn step_fluid(_active: &[ChunkCoord], _config: FluidStepConfig) {
    // Phase 3 implementation lands later.
}
