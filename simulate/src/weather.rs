use cosmos_core::coord::ChunkCoord;
use cosmos_voxel::VoxelWorld;
use glam::Vec3;
use rustc_hash::FxHashMap;

/// Per-chunk wind field maintained by the weather subsystem.
#[derive(Debug, Default, Clone)]
pub struct WeatherState {
    /// Current 3D wind vector (m/s) per simulated chunk.
    pub wind: FxHashMap<ChunkCoord, Vec3>,
}

impl WeatherState {
    /// Creates an empty weather state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the wind vector (m/s) at `coord`, defaulting to `Vec3::ZERO`.
    #[must_use]
    pub fn wind_at(&self, coord: ChunkCoord) -> Vec3 {
        self.wind.get(&coord).copied().unwrap_or(Vec3::ZERO)
    }
}

/// Configuration parameters for a weather tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherStepConfig {
    /// Gain converting inter-chunk temperature gradients to wind velocity.
    pub convection_constant: f32,
}

impl Default for WeatherStepConfig {
    fn default() -> Self {
        Self {
            convection_constant: 0.02,
        }
    }
}

/// Updates chunk wind vectors from inter-chunk thermal gradients.
pub fn step_weather(
    world: &VoxelWorld,
    active: &[ChunkCoord],
    state: &mut WeatherState,
    config: WeatherStepConfig,
) {
    for &coord in active {
        let center_temp = average_chunk_temperature(world, coord);
        let grad_x = average_chunk_temperature(
            world,
            ChunkCoord {
                x: coord.x + 1,
                y: coord.y,
                z: coord.z,
            },
        ) - average_chunk_temperature(
            world,
            ChunkCoord {
                x: coord.x - 1,
                y: coord.y,
                z: coord.z,
            },
        );
        let grad_y = average_chunk_temperature(
            world,
            ChunkCoord {
                x: coord.x,
                y: coord.y + 1,
                z: coord.z,
            },
        ) - average_chunk_temperature(
            world,
            ChunkCoord {
                x: coord.x,
                y: coord.y - 1,
                z: coord.z,
            },
        );
        let grad_z = average_chunk_temperature(
            world,
            ChunkCoord {
                x: coord.x,
                y: coord.y,
                z: coord.z + 1,
            },
        ) - average_chunk_temperature(
            world,
            ChunkCoord {
                x: coord.x,
                y: coord.y,
                z: coord.z - 1,
            },
        );
        let thermal_bias = (center_temp - 293.0) * 0.001;
        let wind = Vec3::new(-grad_x, thermal_bias - grad_y, -grad_z) * config.convection_constant;
        state.wind.insert(coord, wind);
    }
}

fn average_chunk_temperature(world: &VoxelWorld, coord: ChunkCoord) -> f32 {
    let Some(chunk) = world.get_chunk(coord) else {
        return 293.0;
    };
    let mut total = 0.0f32;
    for index in 0..cosmos_core::coord::CHUNK_VOLUME {
        let local = cosmos_core::coord::LocalPos::from_index(index);
        total += chunk.get(local).temperature_kelvin();
    }
    #[allow(clippy::cast_precision_loss)]
    let denom = cosmos_core::coord::CHUNK_VOLUME as f32;
    total / denom
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::{WeatherState, WeatherStepConfig, step_weather};

    #[test]
    fn weather_points_away_from_hotter_neighbor() {
        let mut world = VoxelWorld::new();
        let center = ChunkCoord { x: 0, y: 0, z: 0 };
        let east = ChunkCoord { x: 1, y: 0, z: 0 };
        let _ = world.set_voxel(
            WorldPos { x: 0, y: 0, z: 0 },
            Voxel::solid(2).with_temperature_kelvin(300.0),
        );
        let _ = world.set_voxel(
            WorldPos { x: 32, y: 0, z: 0 },
            Voxel::solid(2).with_temperature_kelvin(1200.0),
        );
        let mut state = WeatherState::new();
        step_weather(
            &world,
            &[center, east],
            &mut state,
            WeatherStepConfig::default(),
        );
        assert!(state.wind_at(center).x < 0.0);
    }
}
