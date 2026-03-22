use cosmos_core::coord::ChunkCoord;
use glam::Vec3;
use rustc_hash::FxHashMap;

#[derive(Debug, Default, Clone)]
pub struct WeatherState {
    pub wind: FxHashMap<ChunkCoord, Vec3>,
}

impl WeatherState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn wind_at(&self, coord: ChunkCoord) -> Vec3 {
        self.wind.get(&coord).copied().unwrap_or(Vec3::ZERO)
    }
}

pub fn step_weather(_active: &[ChunkCoord], _state: &mut WeatherState) {
    // Phase 3 implementation lands later.
}
