#![cfg_attr(not(test), allow(dead_code))]

use anyhow::{Context, anyhow};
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
    pub const fn new() -> Self {
        Self {
            triangles: Vec::new(),
        }
    }

    pub fn from_gltf_bytes(bytes: &[u8], default_material: MaterialId) -> anyhow::Result<Self> {
        let (document, buffers, _images) = gltf::import_slice(bytes).context("parse gltf bytes")?;
        let mut triangles = Vec::new();
        for mesh in document.meshes() {
            for primitive in mesh.primitives() {
                let reader = primitive.reader(|buffer| Some(buffers[buffer.index()].0.as_slice()));
                let positions = reader
                    .read_positions()
                    .ok_or_else(|| anyhow!("gltf primitive missing positions"))?
                    .collect::<Vec<_>>();
                let indices = reader.read_indices().map_or_else(
                    || {
                        (0..u32::try_from(positions.len()).expect("position count overflowed u32"))
                            .collect()
                    },
                    |indices| indices.into_u32().collect::<Vec<_>>(),
                );
                assert!(
                    indices.len().is_multiple_of(3),
                    "gltf primitive indices must be a multiple of 3"
                );
                for triangle in indices.as_chunks::<3>().0 {
                    let [a, b, c] = [
                        positions[usize::try_from(triangle[0]).expect("index overflowed usize")],
                        positions[usize::try_from(triangle[1]).expect("index overflowed usize")],
                        positions[usize::try_from(triangle[2]).expect("index overflowed usize")],
                    ];
                    triangles.push(ImportedTriangle {
                        positions: [a, b, c],
                        material: default_material,
                    });
                }
            }
        }
        Ok(Self { triangles })
    }

    #[must_use]
    pub fn voxel_bounds(&self) -> Option<[[f32; 3]; 2]> {
        let mut iter = self
            .triangles
            .iter()
            .flat_map(|triangle| triangle.positions);
        let first = iter.next()?;
        let mut min = first;
        let mut max = first;
        for position in iter {
            for axis in 0..3 {
                min[axis] = min[axis].min(position[axis]);
                max[axis] = max[axis].max(position[axis]);
            }
        }
        Some([min, max])
    }

    #[must_use]
    pub fn voxelization_workgroup_count(&self, config: VoxelizationConfig) -> u32 {
        if self.triangles.is_empty() {
            return 0;
        }
        let tiles = config.resolution.div_ceil(config.workgroup_edge.max(1));
        tiles * tiles * tiles
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoxelizationConfig {
    pub resolution: u32,
    pub workgroup_edge: u32,
}

impl Default for VoxelizationConfig {
    fn default() -> Self {
        Self {
            resolution: 256,
            workgroup_edge: 8,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ImportedScene, ImportedTriangle, VoxelizationConfig};

    const TRIANGLE_GLTF: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/assets/triangle_test.gltf"
    ));

    #[test]
    fn imported_scene_starts_empty() {
        assert_eq!(ImportedScene::new().triangles.len(), 0);
    }

    #[test]
    fn voxelization_config_has_nonzero_resolution() {
        assert!(VoxelizationConfig::default().resolution > 0);
        assert!(VoxelizationConfig::default().workgroup_edge > 0);
    }

    #[test]
    fn imported_triangle_keeps_material() {
        let tri = ImportedTriangle {
            positions: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            material: 7,
        };
        assert_eq!(tri.material, 7);
    }

    #[test]
    fn gltf_scene_import_reads_single_triangle() {
        let scene = ImportedScene::from_gltf_bytes(TRIANGLE_GLTF.as_bytes(), 4)
            .expect("import triangle gltf");
        assert_eq!(scene.triangles.len(), 1);
        assert_eq!(scene.triangles[0].material, 4);
        assert_eq!(
            scene.voxel_bounds(),
            Some([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
        );
        assert!(scene.voxelization_workgroup_count(VoxelizationConfig::default()) > 0);
    }
}
