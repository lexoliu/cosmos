use rayon::prelude::*;

use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::Voxel;
use cosmos_voxel::VoxelWorld;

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

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FluidStepStats {
    pub downward_moves: usize,
    pub lateral_equalizations: usize,
    pub pressure_equalizations: usize,
}

pub fn step_fluid(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: FluidStepConfig,
    tick: u64,
) -> FluidStepStats {
    let active_coords = active.to_vec();
    let mut moves = collect_downward_moves(world, &active_coords, materials);
    let downward_moves = moves.len();
    apply_transfers(world, &moves);

    let lateral =
        collect_lateral_equalizations(world, &active_coords, materials, config.dt_seconds);
    let lateral_equalizations = lateral.len();
    apply_transfers(world, &lateral);
    moves.extend(lateral);

    let pressure_equalizations =
        if tick.is_multiple_of(u64::from(config.equalize_every_n_ticks.max(1))) {
            let pressure = collect_pressure_equalizations(world, &active_coords);
            let count = pressure.len();
            apply_level_sets(world, &pressure);
            count
        } else {
            0
        };

    FluidStepStats {
        downward_moves,
        lateral_equalizations,
        pressure_equalizations,
    }
}

#[derive(Debug, Clone, Copy)]
struct FluidTransfer {
    from: WorldPos,
    to: WorldPos,
    amount: u8,
}

#[derive(Debug, Clone)]
struct FluidLevelSet {
    cells: Vec<WorldPos>,
    target_level: u8,
    remainder: usize,
}

fn collect_downward_moves(
    world: &VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
) -> Vec<FluidTransfer> {
    active
        .par_iter()
        .map(|&coord| {
            let mut local_moves = Vec::new();
            let Some(chunk) = world.get_chunk(coord) else {
                return local_moves;
            };
            for index in (0..cosmos_core::coord::CHUNK_VOLUME).rev() {
                let local = cosmos_core::coord::LocalPos::from_index(index);
                let pos = coord.to_world_pos(local);
                let voxel = chunk.get(local);
                if voxel.fluid_level == 0 || voxel.material == 0 {
                    continue;
                }
                let below_pos = WorldPos {
                    x: pos.x,
                    y: pos.y - 1,
                    z: pos.z,
                };
                let below = world.get_voxel(below_pos);
                if !can_receive_fluid(voxel, below, materials) {
                    continue;
                }
                let free_capacity = u8::MAX.saturating_sub(below.fluid_level);
                if free_capacity == 0 {
                    continue;
                }
                let amount = voxel.fluid_level.min(free_capacity);
                if amount > 0 {
                    local_moves.push(FluidTransfer {
                        from: pos,
                        to: below_pos,
                        amount,
                    });
                }
            }
            local_moves
        })
        .reduce(Vec::new, |mut acc, mut next| {
            acc.append(&mut next);
            acc
        })
}

fn collect_lateral_equalizations(
    world: &VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
    dt_seconds: f32,
) -> Vec<FluidTransfer> {
    let horizontal_offsets = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    active
        .par_iter()
        .map(|&coord| {
            let mut local_moves = Vec::new();
            let Some(chunk) = world.get_chunk(coord) else {
                return local_moves;
            };
            for index in 0..cosmos_core::coord::CHUNK_VOLUME {
                let local = cosmos_core::coord::LocalPos::from_index(index);
                let pos = coord.to_world_pos(local);
                let voxel = chunk.get(local);
                if voxel.fluid_level == 0 || voxel.material == 0 {
                    continue;
                }
                let props = &materials[voxel.material];
                let transfer_scale =
                    ((1.0 / props.viscosity.max(1.0)) * dt_seconds * 20.0).clamp(0.1, 1.0);
                for (dx, dz) in horizontal_offsets {
                    let neighbor_pos = WorldPos {
                        x: pos.x + i64::from(dx),
                        y: pos.y,
                        z: pos.z + i64::from(dz),
                    };
                    let neighbor = world.get_voxel(neighbor_pos);
                    if neighbor.material != 0 && neighbor.material != voxel.material {
                        continue;
                    }
                    if neighbor.fluid_level >= voxel.fluid_level {
                        continue;
                    }
                    let diff = voxel.fluid_level - neighbor.fluid_level;
                    let amount = ((f32::from(diff) * 0.5) * transfer_scale).round() as u8;
                    if amount == 0 {
                        continue;
                    }
                    local_moves.push(FluidTransfer {
                        from: pos,
                        to: neighbor_pos,
                        amount,
                    });
                }
            }
            local_moves
        })
        .reduce(Vec::new, |mut acc, mut next| {
            acc.append(&mut next);
            acc
        })
}

fn collect_pressure_equalizations(world: &VoxelWorld, active: &[ChunkCoord]) -> Vec<FluidLevelSet> {
    use rustc_hash::FxHashSet;

    let mut visited = FxHashSet::default();
    let mut sets = Vec::new();

    for &coord in active {
        let Some(chunk) = world.get_chunk(coord) else {
            continue;
        };
        for index in 0..cosmos_core::coord::CHUNK_VOLUME {
            let local = cosmos_core::coord::LocalPos::from_index(index);
            let start = coord.to_world_pos(local);
            if visited.contains(&start) {
                continue;
            }
            let start_voxel = chunk.get(local);
            if start_voxel.material == 0 || start_voxel.fluid_level == 0 {
                continue;
            }

            let mut stack = vec![start];
            let mut cells = Vec::new();
            let mut total_level = 0usize;

            while let Some(pos) = stack.pop() {
                if !visited.insert(pos) {
                    continue;
                }
                let voxel = world.get_voxel(pos);
                if voxel.material != start_voxel.material || voxel.fluid_level == 0 {
                    continue;
                }
                cells.push(pos);
                total_level += usize::from(voxel.fluid_level);
                for neighbor in horizontal_neighbors(pos) {
                    if !visited.contains(&neighbor) {
                        let next = world.get_voxel(neighbor);
                        if next.material == start_voxel.material && next.fluid_level > 0 {
                            stack.push(neighbor);
                        }
                    }
                }
            }

            if cells.len() > 1 {
                let target_level = (total_level / cells.len()) as u8;
                let remainder = total_level % cells.len();
                sets.push(FluidLevelSet {
                    cells,
                    target_level,
                    remainder,
                });
            }
        }
    }

    sets
}

fn apply_transfers(world: &mut VoxelWorld, transfers: &[FluidTransfer]) {
    for transfer in transfers {
        let mut from = world.get_voxel(transfer.from);
        let mut to = world.get_voxel(transfer.to);
        if from.fluid_level < transfer.amount {
            continue;
        }
        if to.material != 0 && to.material != from.material {
            continue;
        }
        let transfer_material = from.material;
        let transfer_fluid_type = from.fluid_type;
        let transfer_temperature = from.temperature;
        from.fluid_level -= transfer.amount;
        if from.fluid_level == 0 {
            from.fluid_type = 0;
            from.material = 0;
        }
        if to.material == 0 {
            to.material = transfer_material;
            to.fluid_type = transfer_fluid_type.max(1);
            to.temperature = transfer_temperature;
        }
        to.fluid_level = to.fluid_level.saturating_add(transfer.amount);
        let _ = world.set_voxel(transfer.from, from);
        let _ = world.set_voxel(transfer.to, to);
    }
}

fn apply_level_sets(world: &mut VoxelWorld, sets: &[FluidLevelSet]) {
    for set in sets {
        for (index, &pos) in set.cells.iter().enumerate() {
            let mut voxel = world.get_voxel(pos);
            let extra = usize::from(index < set.remainder) as u8;
            voxel.fluid_level = set.target_level.saturating_add(extra);
            if voxel.fluid_level == 0 {
                voxel.fluid_type = 0;
                voxel.material = 0;
            }
            let _ = world.set_voxel(pos, voxel);
        }
    }
}

fn can_receive_fluid(source: Voxel, target: Voxel, materials: &MaterialRegistry) -> bool {
    if target.material == 0 {
        return true;
    }
    if target.material == source.material {
        return true;
    }
    let source_density = materials[source.material].density;
    let target_density = materials[target.material].density;
    source_density > target_density
}

fn horizontal_neighbors(pos: WorldPos) -> [WorldPos; 4] {
    [
        WorldPos {
            x: pos.x + 1,
            y: pos.y,
            z: pos.z,
        },
        WorldPos {
            x: pos.x - 1,
            y: pos.y,
            z: pos.z,
        },
        WorldPos {
            x: pos.x,
            y: pos.y,
            z: pos.z + 1,
        },
        WorldPos {
            x: pos.x,
            y: pos.y,
            z: pos.z - 1,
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

    use super::{FluidStepConfig, step_fluid};

    fn test_materials() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials")
    }

    #[test]
    fn fluid_flows_downward_first() {
        let materials = test_materials();
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let source = WorldPos { x: 0, y: 1, z: 0 };
        let _ = world.set_voxel(
            source,
            Voxel {
                material: 4,
                fluid_type: 4,
                fluid_level: 200,
                ..Voxel::VACUUM
            },
        );

        let stats = step_fluid(
            &mut world,
            &[coord],
            &materials,
            FluidStepConfig::default(),
            1,
        );
        let lower_layer_total = [
            WorldPos { x: 0, y: 0, z: 0 },
            WorldPos { x: 1, y: 0, z: 0 },
            WorldPos { x: -1, y: 0, z: 0 },
            WorldPos { x: 0, y: 0, z: 1 },
            WorldPos { x: 0, y: 0, z: -1 },
        ]
        .into_iter()
        .map(|pos| u16::from(world.get_voxel(pos).fluid_level))
        .sum::<u16>();
        assert!(stats.downward_moves >= 1);
        assert!(lower_layer_total > 0);
        assert!(world.get_voxel(source).fluid_level < 200);
    }

    #[test]
    fn pressure_equalization_flattens_connected_surface() {
        let materials = test_materials();
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let _ = world.set_voxel(
            WorldPos { x: 0, y: -1, z: 0 },
            Voxel {
                material: 1,
                ..Voxel::VACUUM
            },
        );
        let _ = world.set_voxel(
            WorldPos { x: 1, y: -1, z: 0 },
            Voxel {
                material: 1,
                ..Voxel::VACUUM
            },
        );
        let _ = world.set_voxel(
            WorldPos { x: 0, y: 0, z: 0 },
            Voxel {
                material: 4,
                fluid_type: 4,
                fluid_level: 255,
                ..Voxel::VACUUM
            },
        );
        let _ = world.set_voxel(
            WorldPos { x: 1, y: 0, z: 0 },
            Voxel {
                material: 4,
                fluid_type: 4,
                fluid_level: 0,
                ..Voxel::VACUUM
            },
        );

        let stats = step_fluid(
            &mut world,
            &[coord],
            &materials,
            FluidStepConfig::default(),
            4,
        );
        assert!(stats.pressure_equalizations >= 1);
        let a = world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).fluid_level;
        let b = world.get_voxel(WorldPos { x: 1, y: 0, z: 0 }).fluid_level;
        assert!((i16::from(a) - i16::from(b)).abs() <= 1);
    }

    proptest! {
        #[test]
        fn sealed_fluid_pair_conserves_total_volume(left in any::<u8>(), right in any::<u8>()) {
            let materials = test_materials();
            let mut world = VoxelWorld::new();
            let coord = ChunkCoord { x: 0, y: 0, z: 0 };
            for x in [-1_i64, 0, 1, 2] {
                let _ = world.set_voxel(
                    WorldPos { x, y: -1, z: 0 },
                    Voxel {
                        material: 1,
                        ..Voxel::VACUUM
                    },
                );
            }
            for wall in [
                WorldPos { x: -1, y: 0, z: 0 },
                WorldPos { x: 2, y: 0, z: 0 },
                WorldPos { x: 0, y: 0, z: -1 },
                WorldPos { x: 0, y: 0, z: 1 },
                WorldPos { x: 1, y: 0, z: -1 },
                WorldPos { x: 1, y: 0, z: 1 },
            ] {
                let _ = world.set_voxel(
                    wall,
                    Voxel {
                        material: 1,
                        ..Voxel::VACUUM
                    },
                );
            }
            let _ = world.set_voxel(
                WorldPos { x: 0, y: 0, z: 0 },
                Voxel {
                    material: 4,
                    fluid_type: 4,
                    fluid_level: left,
                    ..Voxel::VACUUM
                },
            );
            let _ = world.set_voxel(
                WorldPos { x: 1, y: 0, z: 0 },
                Voxel {
                    material: 4,
                    fluid_type: 4,
                    fluid_level: right,
                    ..Voxel::VACUUM
                },
            );

            let total_before = u16::from(left) + u16::from(right);
            let _ = step_fluid(&mut world, &[coord], &materials, FluidStepConfig::default(), 4);
            let total_after = u16::from(world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).fluid_level)
                + u16::from(world.get_voxel(WorldPos { x: 1, y: 0, z: 0 }).fluid_level);
            prop_assert_eq!(total_after, total_before);
        }
    }
}
