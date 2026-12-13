//! GPU-side material palette.
//!
//! `MaterialRegistry` holds the full physical description of every material;
//! the shading passes only need the optical part, so it is flattened into a
//! dense array indexed by material id and uploaded once as a storage buffer.
//!
//! The layout mirrors `MaterialGpu` in `assets/shaders/common/material.wgsl`:
//! two `vec4<f32>`s, 32 bytes, 16-byte aligned.

use bytemuck::{Pod, Zeroable};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::MaterialId;

/// One palette entry. Field packing is dictated by WGSL alignment rules, not
/// by readability: a bare `vec3<f32>` would still occupy 16 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct MaterialGpu {
    /// `rgb` = albedo, `w` = roughness.
    pub albedo_roughness: [f32; 4],
    /// `x` = metallic, `y` = emission, `z` = opacity, `w` = index of refraction.
    pub metallic_emission_opacity_ior: [f32; 4],
}

impl MaterialGpu {
    /// The reserved empty material: absorbs everything, reflects nothing.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            albedo_roughness: [0.0, 0.0, 0.0, 1.0],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.0],
        }
    }
}

/// Flatten a registry into a palette indexed by material id.
///
/// Ids are dense from 0 upward in the registry, but any gap is filled with the
/// empty entry so the buffer stays directly indexable by id.
///
/// # Panics
///
/// Panics if `registry.len()` exceeds `MaterialId::MAX as usize + 1`.
#[must_use]
pub fn build_material_palette(registry: &MaterialRegistry) -> Vec<MaterialGpu> {
    let count = registry.len();
    let mut palette = Vec::with_capacity(count.max(1));
    for id in 0..count {
        let id = MaterialId::try_from(id).expect("material id overflowed MaterialId");
        let Some(def) = registry.get(id) else {
            palette.push(MaterialGpu::empty());
            continue;
        };
        let optical = &def.optical;
        palette.push(MaterialGpu {
            albedo_roughness: [
                optical.albedo[0],
                optical.albedo[1],
                optical.albedo[2],
                optical.roughness,
            ],
            metallic_emission_opacity_ior: [
                optical.metallic,
                optical.emission,
                optical.opacity,
                optical.ior,
            ],
        });
    }
    // Index 0 is the empty material regardless of what the registry says, so
    // shading a hole never lights up.
    if let Some(first) = palette.first_mut() {
        *first = MaterialGpu::empty();
    }
    if palette.is_empty() {
        palette.push(MaterialGpu::empty());
    }
    palette
}

#[cfg(test)]
mod tests {
    use cosmos_core::material::MaterialRegistry;

    use super::{MaterialGpu, build_material_palette};

    /// The registry the game actually ships, parsed from the same TOML the
    /// rest of the workspace tests against.
    fn bundled() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("bundled materials.toml parses")
    }

    #[test]
    fn palette_entry_matches_the_wgsl_struct_size() {
        // Two vec4<f32> in a WGSL storage buffer.
        assert_eq!(std::mem::size_of::<MaterialGpu>(), 32);
        assert_eq!(std::mem::align_of::<MaterialGpu>(), 4);
    }

    #[test]
    fn palette_covers_every_registry_id() {
        let registry = bundled();
        let palette = build_material_palette(&registry);
        assert_eq!(palette.len(), registry.len());
        assert!(palette.len() > 1, "bundled registry should have materials");
    }

    #[test]
    fn empty_material_is_always_index_zero() {
        let registry = bundled();
        let palette = build_material_palette(&registry);
        assert_eq!(palette[0], MaterialGpu::empty());
    }

    #[test]
    fn optical_properties_reach_the_palette() {
        let registry = bundled();
        let palette = build_material_palette(&registry);
        let stone_id = registry.id_of("stone").expect("bundled registry has stone");
        let stone = registry.get(stone_id).expect("stone id resolves");
        let entry = palette[usize::from(stone_id)];

        assert_eq!(
            entry.albedo_roughness,
            [
                stone.optical.albedo[0],
                stone.optical.albedo[1],
                stone.optical.albedo[2],
                stone.optical.roughness,
            ]
        );
        assert_eq!(
            entry.metallic_emission_opacity_ior,
            [
                stone.optical.metallic,
                stone.optical.emission,
                stone.optical.opacity,
                stone.optical.ior,
            ]
        );
    }

    /// Distinct materials must reach the GPU as distinct entries — the whole
    /// point of the palette is that stone and iron no longer shade the same.
    #[test]
    fn distinct_materials_have_distinct_entries() {
        let registry = bundled();
        let palette = build_material_palette(&registry);
        let stone = usize::from(registry.id_of("stone").expect("stone exists"));
        let dirt = usize::from(registry.id_of("dirt").expect("dirt exists"));
        assert_ne!(
            palette[stone].albedo_roughness,
            palette[dirt].albedo_roughness
        );
    }
}
