use rayon::prelude::*;

use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::material::MaterialRegistry;
use cosmos_voxel::VoxelWorld;

/// Configuration parameters for combustion ticks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurningStepConfig {
    /// Temperature rise applied to an actively burning voxel per tick (K).
    pub heat_gain_kelvin: f32,
    /// Oxygen partial-pressure decrement consumed per combustion event (Pa).
    pub oxygen_pressure_cost_pa: f32,
}

impl Default for BurningStepConfig {
    fn default() -> Self {
        Self {
            heat_gain_kelvin: 120.0,
            oxygen_pressure_cost_pa: 20_000.0,
        }
    }
}

/// Summary counters returned by [`step_burning`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BurningStepStats {
    /// Number of neighbouring flammable voxels heated by active fires.
    pub ignited_neighbors: usize,
    /// Number of fuel voxels fully consumed this tick.
    pub consumed_voxels: usize,
}

/// Steps combustion across `active` chunks.
pub fn step_burning(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: BurningStepConfig,
) -> BurningStepStats {
    let mut consumed_voxels = 0usize;
    let ignition_targets = active
        .par_iter()
        .map(|&coord| collect_burning_updates(world, coord, materials, config))
        .reduce(Vec::new, |mut acc, mut next| {
            acc.append(&mut next);
            acc
        });

    for (burning_pos, oxygen_pos, ignite_pos) in &ignition_targets {
        let mut burning = world.get_voxel(*burning_pos);
        if burning.material == 0 {
            continue;
        }
        burning.set_temperature_kelvin(burning.temperature_kelvin() + config.heat_gain_kelvin);
        let _ = world.set_voxel(*burning_pos, burning);

        let mut oxygen = world.get_voxel(*oxygen_pos);
        oxygen.set_pressure_pascal(
            (oxygen.pressure_pascal() - config.oxygen_pressure_cost_pa).max(0.0),
        );
        let _ = world.set_voxel(*oxygen_pos, oxygen);

        let mut target = world.get_voxel(*ignite_pos);
        target.set_temperature_kelvin(
            config
                .heat_gain_kelvin
                .mul_add(0.5, target.temperature_kelvin()),
        );
        let ignition_point = materials[target.material].ignition_point.unwrap_or(0.0);
        if ignition_point > 0.0 && target.temperature_kelvin() >= ignition_point {
            target.material = 0;
            target.fluid_type = 0;
            target.fluid_level = 0;
            target.set_pressure_pascal(0.0);
            consumed_voxels += 1;
        }
        let _ = world.set_voxel(*ignite_pos, target);
    }

    BurningStepStats {
        ignited_neighbors: ignition_targets.len(),
        consumed_voxels,
    }
}

fn collect_burning_updates(
    world: &VoxelWorld,
    coord: ChunkCoord,
    materials: &MaterialRegistry,
    config: BurningStepConfig,
) -> Vec<(WorldPos, WorldPos, WorldPos)> {
    let mut updates = Vec::new();
    let Some(chunk) = world.get_chunk(coord) else {
        return updates;
    };

    for index in 0..cosmos_core::coord::CHUNK_VOLUME {
        let local = cosmos_core::coord::LocalPos::from_index(index);
        let burning_pos = coord.to_world_pos(local);
        let burning = chunk.get(local);
        if burning.material == 0 {
            continue;
        }
        let Some(ignition_point) = materials[burning.material].ignition_point else {
            continue;
        };
        if ignition_point <= 0.0 || burning.temperature_kelvin() < ignition_point {
            continue;
        }

        for oxygen_pos in neighbors_6(burning_pos) {
            let oxygen = world.get_voxel(oxygen_pos);
            if oxygen.material != 0 || oxygen.pressure_pascal() < config.oxygen_pressure_cost_pa {
                continue;
            }
            for ignite_pos in neighbors_6(burning_pos) {
                if ignite_pos == oxygen_pos {
                    continue;
                }
                let target = world.get_voxel(ignite_pos);
                if target.material == 0 {
                    continue;
                }
                if materials[target.material].ignition_point.unwrap_or(0.0) <= 0.0 {
                    continue;
                }
                updates.push((burning_pos, oxygen_pos, ignite_pos));
                break;
            }
            break;
        }
    }

    updates
}

const fn neighbors_6(world_pos: WorldPos) -> [WorldPos; 6] {
    [
        WorldPos {
            x: world_pos.x + 1,
            y: world_pos.y,
            z: world_pos.z,
        },
        WorldPos {
            x: world_pos.x - 1,
            y: world_pos.y,
            z: world_pos.z,
        },
        WorldPos {
            x: world_pos.x,
            y: world_pos.y + 1,
            z: world_pos.z,
        },
        WorldPos {
            x: world_pos.x,
            y: world_pos.y - 1,
            z: world_pos.z,
        },
        WorldPos {
            x: world_pos.x,
            y: world_pos.y,
            z: world_pos.z + 1,
        },
        WorldPos {
            x: world_pos.x,
            y: world_pos.y,
            z: world_pos.z - 1,
        },
    ]
}
