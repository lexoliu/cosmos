use glam::{DMat3, DVec3};
use rayon::prelude::*;

use cosmos_core::coord::LocalPos;
use cosmos_core::material::MaterialRegistry;
use cosmos_voxel::ChunkData;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MassProperties {
    pub mass: f64,
    pub center_of_mass: DVec3,
    pub inertia_tensor: DMat3,
}

impl Default for MassProperties {
    fn default() -> Self {
        Self {
            mass: 0.0,
            center_of_mass: DVec3::ZERO,
            inertia_tensor: DMat3::ZERO,
        }
    }
}

pub fn accumulate_chunk_mass(chunk: &ChunkData, materials: &MaterialRegistry) -> MassProperties {
    let (mass, weighted_pos) = chunk
        .material
        .par_iter()
        .enumerate()
        .fold(
            || (0.0_f64, DVec3::ZERO),
            |(mass_acc, pos_acc), (index, &material_id)| {
                let voxel_mass = f64::from(materials[material_id].density);
                if voxel_mass == 0.0 {
                    return (mass_acc, pos_acc);
                }
                let pos = voxel_center(chunk, index);
                (mass_acc + voxel_mass, pos_acc + pos * voxel_mass)
            },
        )
        .reduce(
            || (0.0_f64, DVec3::ZERO),
            |(mass_a, pos_a), (mass_b, pos_b)| (mass_a + mass_b, pos_a + pos_b),
        );

    if mass == 0.0 {
        return MassProperties::default();
    }

    let center_of_mass = weighted_pos / mass;
    let inertia_tensor = chunk
        .material
        .par_iter()
        .enumerate()
        .fold(
            || DMat3::ZERO,
            |tensor_acc, (index, &material_id)| {
                let voxel_mass = f64::from(materials[material_id].density);
                if voxel_mass == 0.0 {
                    return tensor_acc;
                }
                let offset = voxel_center(chunk, index) - center_of_mass;
                tensor_acc + point_mass_inertia(voxel_mass, offset)
            },
        )
        .reduce(|| DMat3::ZERO, |a, b| a + b);

    MassProperties {
        mass,
        center_of_mass,
        inertia_tensor,
    }
}

pub fn point_mass_inertia(mass: f64, offset: DVec3) -> DMat3 {
    let distance_sq = offset.length_squared();
    let diagonal = DMat3::from_diagonal(DVec3::splat(distance_sq));
    let outer = DMat3::from_cols(offset * offset.x, offset * offset.y, offset * offset.z);
    (diagonal - outer) * mass
}

fn voxel_center(chunk: &ChunkData, index: usize) -> DVec3 {
    let local = LocalPos::from_index(index);
    let world = chunk.coord().to_world_pos(local);
    DVec3::new(
        world.x as f64 + 0.5,
        world.y as f64 + 0.5,
        world.z as f64 + 0.5,
    )
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::ChunkCoord;
    use cosmos_core::material::MaterialRegistry;
    use cosmos_voxel::ChunkData;

    use super::accumulate_chunk_mass;

    #[test]
    fn vacuum_chunk_has_zero_mass() {
        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials");
        let chunk = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
        let props = accumulate_chunk_mass(&chunk, &materials);
        assert_eq!(props.mass, 0.0);
    }

    #[test]
    fn occupied_chunk_has_symmetric_inertia_tensor() {
        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials");
        let mut chunk = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
        chunk.material[0] = 1;
        chunk.material[1] = 1;
        let props = accumulate_chunk_mass(&chunk, &materials);
        assert!(props.mass > 0.0);
        assert!((props.inertia_tensor.y_axis.x - props.inertia_tensor.x_axis.y).abs() < 1e-9);
        assert!((props.inertia_tensor.z_axis.x - props.inertia_tensor.x_axis.z).abs() < 1e-9);
        assert!((props.inertia_tensor.z_axis.y - props.inertia_tensor.y_axis.z).abs() < 1e-9);
    }
}
