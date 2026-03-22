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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoxelizationConfig {
    pub resolution: u32,
}

impl Default for VoxelizationConfig {
    fn default() -> Self {
        Self { resolution: 256 }
    }
}
