pub mod active;
pub mod burning;
pub mod chemistry;
pub mod fluid;
pub mod granular;
pub mod thermal;
pub mod weather;

pub use active::{ActiveChunks, SimKind};
pub use burning::{BurningStepConfig, BurningStepStats, step_burning};
pub use chemistry::{ChemistryStepStats, step_chemistry};
pub use fluid::{FluidStepConfig, FluidStepStats, step_fluid};
pub use granular::{GranularStepStats, step_granular};
pub use thermal::{ThermalStepConfig, ThermalStepStats, step_thermal};
pub use weather::{WeatherState, WeatherStepConfig, step_weather};

use cosmos_core::coord::{ChunkCoord, LocalPos};
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_voxel::VoxelWorld;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PhaseChangeStats {
    pub changed_voxels: usize,
}

pub fn step_phase_change(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
) -> PhaseChangeStats {
    let mut changed_voxels = 0usize;
    for &coord in active {
        let Some(chunk) = world.get_chunk(coord) else {
            continue;
        };
        let mut updates = Vec::new();
        for index in 0..cosmos_core::coord::CHUNK_VOLUME {
            let local = LocalPos::from_index(index);
            let voxel = chunk.get(local);
            if voxel.material == 0 {
                continue;
            }
            let props = &materials[voxel.material];
            let next = match props.phase_at_293k {
                Phase::Solid => {
                    if f32::from(voxel.temperature) > props.melting_point {
                        Some(((voxel.material as u8).max(1), u8::MAX))
                    } else {
                        None
                    }
                }
                Phase::Liquid => {
                    if f32::from(voxel.temperature) > props.boiling_point {
                        Some(((voxel.material as u8).max(1), u8::MAX / 4))
                    } else if f32::from(voxel.temperature) < props.melting_point {
                        Some((0, 0))
                    } else {
                        None
                    }
                }
                Phase::Gas => {
                    if f32::from(voxel.temperature) < props.boiling_point {
                        Some(((voxel.material as u8).max(1), u8::MAX / 2))
                    } else {
                        None
                    }
                }
            };
            if let Some((fluid_type, fluid_level)) = next {
                updates.push((coord.to_world_pos(local), fluid_type, fluid_level));
            }
        }
        for (world_pos, fluid_type, fluid_level) in updates {
            let mut voxel = world.get_voxel(world_pos);
            voxel.fluid_type = fluid_type;
            voxel.fluid_level = fluid_level;
            let _ = world.set_voxel(world_pos, voxel);
            changed_voxels += 1;
        }
    }
    PhaseChangeStats { changed_voxels }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::step_phase_change;

    #[test]
    fn hot_water_enters_fluid_phase_overlay() {
        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials");
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let pos = WorldPos { x: 0, y: 0, z: 0 };
        let _ = world.set_voxel(
            pos,
            Voxel {
                material: 4,
                temperature: 400,
                ..Voxel::VACUUM
            },
        );

        let stats = step_phase_change(&mut world, &[coord], &materials);
        assert!(stats.changed_voxels >= 1);
        assert!(world.get_voxel(pos).fluid_level > 0);
    }
}
