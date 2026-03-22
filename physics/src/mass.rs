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
                let density = f64::from(materials[material_id].density);
                if density == 0.0 {
                    return (mass_acc, pos_acc);
                }
                let local = LocalPos::from_index(index);
                let pos = DVec3::new(f64::from(local.x), f64::from(local.y), f64::from(local.z));
                let mass = density;
                (mass_acc + mass, pos_acc + pos * mass)
            },
        )
        .reduce(
            || (0.0_f64, DVec3::ZERO),
            |(mass_a, pos_a), (mass_b, pos_b)| (mass_a + mass_b, pos_a + pos_b),
        );

    if mass == 0.0 {
        return MassProperties::default();
    }

    MassProperties {
        mass,
        center_of_mass: weighted_pos / mass,
        inertia_tensor: DMat3::ZERO,
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::ChunkCoord;
    use cosmos_core::material::MaterialRegistry;
    use cosmos_voxel::ChunkData;

    use super::accumulate_chunk_mass;

    #[test]
    fn vacuum_chunk_has_zero_mass() {
        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../assets/materials.toml")))
            .expect("parse materials");
        let chunk = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
        let props = accumulate_chunk_mass(&chunk, &materials);
        assert_eq!(props.mass, 0.0);
    }
}
