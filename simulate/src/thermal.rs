use rayon::prelude::*;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::voxel::{DEFAULT_TEMPERATURE_KELVIN, encode_temperature_kelvin};
use cosmos_voxel::VoxelWorld;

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

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ThermalStepStats {
    pub updated_voxels: usize,
    pub convective_exchanges: usize,
}

pub fn step_thermal(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: ThermalStepConfig,
) -> ThermalStepStats {
    let conduction_updates = active
        .par_iter()
        .filter_map(|&coord| world.get_chunk(coord).map(|chunk| (coord, chunk)))
        .map(|(coord, chunk)| {
            let mut updates = Vec::new();
            for index in 0..CHUNK_VOLUME {
                let local = LocalPos::from_index(index);
                let world_pos = coord.to_world_pos(local);
                let voxel = chunk.get(local);
                let current_temp = voxel.temperature_kelvin();
                if voxel.material == 0 && current_temp == DEFAULT_TEMPERATURE_KELVIN {
                    continue;
                }

                let props = &materials[voxel.material];
                // Convert SI volumetric heat capacity (J/(m^3*K)) safely while preserving
                // explicit stability across high-conductivity SI materials.
                let thermal_capacity = (props.density * props.specific_heat).max(1.0);
                let mut delta = 0.0;
                let mut radiating_faces = 0u8;

                for neighbor_pos in neighbors_6(world_pos) {
                    let neighbor = world.get_voxel(neighbor_pos);
                    if neighbor.material == 0 {
                        radiating_faces += 1;
                        continue;
                    }
                    let neighbor_props = &materials[neighbor.material];
                    let k_sum = props.thermal_conductivity + neighbor_props.thermal_conductivity;
                    let k_eff = if k_sum > 0.0 {
                        2.0 * props.thermal_conductivity * neighbor_props.thermal_conductivity
                            / k_sum
                    } else {
                        0.0
                    };
                    let neighbor_temp = neighbor.temperature_kelvin();
                    let raw_delta = k_eff * (neighbor_temp - current_temp) * config.dt_seconds
                        / thermal_capacity;
                    // Clamp single-step exchange so FTCS stays bounded on 6-neighbor grids.
                    let max_step = (neighbor_temp - current_temp).abs() / 6.0;
                    delta += raw_delta.clamp(-max_step, max_step);
                    if neighbor_props.phase_at_293k == Phase::Gas {
                        radiating_faces += 1;
                    }
                }

                if current_temp > 800.0 && radiating_faces > 0 {
                    delta -= config.radiation_constant
                        * f32::from(radiating_faces)
                        * (current_temp / 1000.0).powi(4)
                        * 50.0
                        * config.dt_seconds;
                }

                let next_temp = current_temp + delta;
                if encode_temperature_kelvin(next_temp) != encode_temperature_kelvin(current_temp) {
                    updates.push((world_pos, next_temp));
                }
            }
            updates
        })
        .reduce(Vec::new, |mut acc, mut updates| {
            acc.append(&mut updates);
            acc
        });

    let mut updated_voxels = 0usize;
    for (world_pos, next_temp) in conduction_updates {
        let mut voxel = world.get_voxel(world_pos);
        if encode_temperature_kelvin(voxel.temperature_kelvin())
            == encode_temperature_kelvin(next_temp)
        {
            continue;
        }
        voxel.set_temperature_kelvin(next_temp);
        let _ = world.set_voxel(world_pos, voxel);
        updated_voxels += 1;
    }

    let convection_swaps =
        collect_convection_swaps(world, active, materials, config.convection_threshold_kelvin);
    for (lower_pos, upper_pos) in &convection_swaps {
        let mut lower = world.get_voxel(*lower_pos);
        let mut upper = world.get_voxel(*upper_pos);
        let lower_temp = lower.temperature_kelvin();
        let upper_temp = upper.temperature_kelvin();
        let lower_pressure = lower.pressure_pascal();
        let upper_pressure = upper.pressure_pascal();
        lower.set_temperature_kelvin(upper_temp);
        upper.set_temperature_kelvin(lower_temp);
        lower.set_pressure_pascal(upper_pressure);
        upper.set_pressure_pascal(lower_pressure);
        let _ = world.set_voxel(*lower_pos, lower);
        let _ = world.set_voxel(*upper_pos, upper);
    }

    ThermalStepStats {
        updated_voxels,
        convective_exchanges: convection_swaps.len(),
    }
}

fn collect_convection_swaps(
    world: &VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
    threshold_kelvin: f32,
) -> Vec<(WorldPos, WorldPos)> {
    let mut swaps = Vec::new();
    for &coord in active {
        let Some(chunk) = world.get_chunk(coord) else {
            continue;
        };
        for index in 0..CHUNK_VOLUME {
            let local = LocalPos::from_index(index);
            let world_pos = coord.to_world_pos(local);
            let upper_pos = WorldPos {
                x: world_pos.x,
                y: world_pos.y + 1,
                z: world_pos.z,
            };
            let lower = chunk.get(local);
            let upper = world.get_voxel(upper_pos);
            if !supports_convection(lower, materials) || !supports_convection(upper, materials) {
                continue;
            }
            if lower.material != upper.material {
                continue;
            }
            if lower.temperature_kelvin() - upper.temperature_kelvin() > threshold_kelvin {
                swaps.push((world_pos, upper_pos));
            }
        }
    }
    swaps
}

fn supports_convection(voxel: cosmos_core::voxel::Voxel, materials: &MaterialRegistry) -> bool {
    voxel.material != 0
        && matches!(
            materials[voxel.material].phase_at_293k,
            Phase::Liquid | Phase::Gas
        )
}

fn neighbors_6(world_pos: WorldPos) -> [WorldPos; 6] {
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

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;
    use proptest::prelude::*;

    use super::{ThermalStepConfig, step_thermal};

    fn test_materials() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials")
    }

    #[test]
    fn thermal_step_moves_temperatures_toward_equilibrium() {
        let materials = test_materials();
        let copper = materials.id_of("copper").expect("copper material");
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let _ = world.set_voxel(
            WorldPos { x: 0, y: 0, z: 0 },
            Voxel::solid(copper).with_temperature_kelvin(900.0),
        );
        let _ = world.set_voxel(
            WorldPos { x: 1, y: 0, z: 0 },
            Voxel::solid(copper).with_temperature_kelvin(300.0),
        );

        let stats = step_thermal(
            &mut world,
            &[coord],
            &materials,
            ThermalStepConfig {
                dt_seconds: 600.0,
                ..ThermalStepConfig::default()
            },
        );
        assert!(stats.updated_voxels >= 2);
        assert!(
            world
                .get_voxel(WorldPos { x: 0, y: 0, z: 0 })
                .temperature_kelvin()
                < 900.0
        );
        assert!(
            world
                .get_voxel(WorldPos { x: 1, y: 0, z: 0 })
                .temperature_kelvin()
                > 300.0
        );
    }

    #[test]
    fn thermal_step_swaps_hotter_liquid_upward() {
        let materials = test_materials();
        let water = materials.id_of("water").expect("water material");
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let _ = world.set_voxel(
            WorldPos { x: 0, y: 0, z: 0 },
            Voxel::solid(water)
                .with_fluid(water, u8::MAX)
                .with_temperature_kelvin(420.0),
        );
        let _ = world.set_voxel(
            WorldPos { x: 0, y: 1, z: 0 },
            Voxel::solid(water)
                .with_fluid(water, u8::MAX)
                .with_temperature_kelvin(300.0),
        );

        let stats = step_thermal(
            &mut world,
            &[coord],
            &materials,
            ThermalStepConfig::default(),
        );
        assert!(stats.convective_exchanges >= 1);
        assert!(
            world
                .get_voxel(WorldPos { x: 0, y: 1, z: 0 })
                .temperature_kelvin()
                >= 419.5
        );
    }

    proptest! {
        #[test]
        fn sealed_solid_pair_preserves_total_temperature_within_rounding(
            left in 0u16..800,
            right in 0u16..800,
        ) {
            let materials = test_materials();
            let mut world = VoxelWorld::new();
            let coord = ChunkCoord { x: 0, y: 0, z: 0 };
            let left_pos = WorldPos { x: 0, y: 0, z: 0 };
            let right_pos = WorldPos { x: 1, y: 0, z: 0 };
            let stone = materials.id_of("stone").expect("stone material");

            let _ = world.set_voxel(
                left_pos,
                Voxel::solid(stone).with_temperature_kelvin(f32::from(left)),
            );
            let _ = world.set_voxel(
                right_pos,
                Voxel::solid(stone).with_temperature_kelvin(f32::from(right)),
            );

            let total_before = f32::from(left) + f32::from(right);
            let diff_before = (f32::from(left) - f32::from(right)).abs();

            let _ = step_thermal(
                &mut world,
                &[coord],
                &materials,
                ThermalStepConfig::default(),
            );

            let left_after = world.get_voxel(left_pos).temperature_kelvin();
            let right_after = world.get_voxel(right_pos).temperature_kelvin();
            let total_after = left_after + right_after;
            let diff_after = (left_after - right_after).abs();

            prop_assert!((total_after - total_before).abs() <= 0.125);
            prop_assert!(diff_after <= diff_before + 1e-4);
        }
    }
}
