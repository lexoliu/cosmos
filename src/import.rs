use cosmos_core::voxel::MaterialId;

#[derive(Debug, Clone, PartialEq)]
pub struct ImportedTriangle {
    pub positions: [[f32; 3]; 3],
    pub material: MaterialId,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ImportedScene {
    pub triangles: Vec<ImportedTriangle>,
}

impl ImportedScene {
    #[must_use]
    pub fn new() -> Self {
        Self { triangles: Vec::new() }
    }
}

#[cfg(test)]
mod tests {
    use super::{ImportedScene, ImportedTriangle, VoxelizationConfig};

    #[test]
    fn imported_scene_starts_empty() {
        assert!(ImportedScene::new().triangles.is_empty());
    }

    #[test]
    fn voxelization_config_has_nonzero_resolution() {
        assert!(VoxelizationConfig::default().resolution > 0);
    }

    #[test]
    fn imported_triangle_keeps_material() {
        let tri = ImportedTriangle {
            positions: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            material: 7,
        };
        assert_eq!(tri.material, 7);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoxelizationConfig {
    pub resolution: u32,
}

impl Default for VoxelizationConfig {
    fn default() -> Self {
        Self { resolution: 256 }
    }
}
