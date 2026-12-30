//! GPU-side material palette.
//!
//! `MaterialRegistry` holds the full physical description of every material;
//! the shading, reflection, and subsurface passes need the entire `OpticalProps`
//! struct, so it is flattened into a dense array indexed by material id and
//! uploaded once as a storage buffer.
//!
//! The layout mirrors `MaterialGpu` in `assets/shaders/common/material.wgsl`:
//! four `vec4<f32>`s, 64 bytes, 16-byte aligned.

use bytemuck::{Pod, Zeroable};
use cosmos_core::material::{MaterialRegistry, OpticalProps, Phase};
use cosmos_core::voxel::{MaterialId, decode_liquid_fraction};

/// Optical flag marking rough, translucent foliage materials (such as leaves).
///
/// Stored in the fourth lane of [`MaterialGpu::subsurface_color_pad`] so
/// shaders ray-march a deterministic 3D porous sub-voxel cluster structure
/// with wind sway rather than a flat solid cube.
pub const MATERIAL_FLAG_POROUS_FOLIAGE: f32 = 1.0;

/// Optical flag marking woody tree-trunk / timber materials (`material.wood`).
///
/// Stored in the fourth lane of [`MaterialGpu::subsurface_color_pad`] so
/// procedural surface evaluation renders anisotropic furrowed bark on vertical
/// trunk faces and concentric growth rings on cut end-grain faces.
pub const MATERIAL_FLAG_WOOD_BARK: f32 = 2.0;

/// Optical flag marking grassy turf materials (`material.grass`).
pub const MATERIAL_FLAG_GRASS_TURF: f32 = 3.0;

/// Optical flag marking wind-sculpted snow materials (`material.snow`).
pub const MATERIAL_FLAG_SNOW_DRIFT: f32 = 4.0;

/// Optical flag marking granular soils (`material.dirt`, `clay`, `farmland`, `ash`).
pub const MATERIAL_FLAG_GRANULAR_SOIL: f32 = 5.0;

/// Optical flag marking molten lava with animated basalt crust and glowing cracks (`material.lava`).
pub const MATERIAL_FLAG_MOLTEN_LAVA: f32 = 6.0;

/// Optical flag marking wind-rippled silica sand (`material.sand`).
pub const MATERIAL_FLAG_SAND_RIPPLE: f32 = 7.0;

/// Optical flag marking packed rounded cobbles and gravel aggregate (`material.gravel`).
pub const MATERIAL_FLAG_GRAVEL_COBBLE: f32 = 8.0;

/// Optical flag marking mineral ore veins embedded in fractured host rock (`material.iron_ore`, `copper_ore`).
pub const MATERIAL_FLAG_ORE_VEIN: f32 = 9.0;

/// Optical flag marking glacial fractured ice and architectural glass (`material.ice`, `glass`).
pub const MATERIAL_FLAG_CRYSTAL_ICE: f32 = 10.0;

/// Optical flag marking brushed, machined, and panelled industrial metals (`material.iron`, `copper`, `steel`, `pump`, `processor_block`, `service_robot`).
pub const MATERIAL_FLAG_ENGINEERED_METAL: f32 = 11.0;

/// Optical flag marking biological organic tissues and carapaces (`material.flesh`, `bone`, `chitin`, `scale`, `bioluminescent_fungi`).
pub const MATERIAL_FLAG_ORGANIC_BIO: f32 = 12.0;

/// Optical flag marking refractory masonry brickwork (`material.furnace`).
pub const MATERIAL_FLAG_MASONRY_BRICK: f32 = 13.0;

// Surface classes shared with common/material.wgsl. Class 14 is animal fur.
const BIRCH_BARK: f32 = 15.0;
const CACTUS_STEM: f32 = 16.0;
const PINE_NEEDLES: f32 = 17.0;
const COAL: f32 = 18.0;
const TILLED_SOIL: f32 = 20.0;
const CLAY: f32 = 21.0;
const ASH: f32 = 22.0;

/// One palette entry carrying every field of [`OpticalProps`].
///
/// Field packing is dictated by WGSL alignment rules: four `vec4<f32>`s
/// (64 bytes, 16-byte aligned in storage buffers) avoid bare `vec3<f32>`
/// padding surprises while transmitting `albedo`, `roughness`, `metallic`,
/// `emission`, `opacity`, `ior`, volumetric `absorption`, `subsurface`, and
/// `subsurface_color` without dropping any property.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct MaterialGpu {
    /// `rgb` = albedo, `w` = roughness.
    pub albedo_roughness: [f32; 4],
    /// `x` = metallic, `y` = emission, `z` = opacity, `w` = index of refraction.
    pub metallic_emission_opacity_ior: [f32; 4],
    /// `rgb` = volumetric Beer-Lambert absorption (m⁻¹), `w` = subsurface factor `[0, 1]`.
    pub absorption_subsurface: [f32; 4],
    /// `rgb` = subsurface scattering tint, `w` = optical material flags (`0.0` =
    /// solid/continuous medium, `1.0` = porous foliage cluster).
    pub subsurface_color_pad: [f32; 4],
}

/// Palette indices for one liquid species. Full cells keep their registry
/// material. Intermediate levels are private to the render snapshot.
#[derive(Debug, Clone, Copy)]
pub struct LiquidLayers {
    full: MaterialId,
    first: MaterialId,
}

impl LiquidLayers {
    /// Append the partial levels after the session's optical materials.
    ///
    /// # Panics
    /// The base material must be in the palette, with room for 254 new
    /// entries in the 16-bit S64 material index space.
    #[must_use]
    pub fn append(palette: &mut Vec<MaterialGpu>, full: MaterialId) -> Self {
        let optical = palette[usize::from(full)];
        let first = MaterialId::try_from(palette.len()).expect("liquid palette is full");
        let count = u16::from(u8::MAX) - 1;
        first
            .checked_add(count - 1)
            .expect("liquid levels exceed S64 material capacity");
        palette.extend((1..u8::MAX).map(|level| {
            let mut layer = optical;
            // A negative class marks a partial volume. The shader restores
            // the original optical record before evaluating any surface.
            #[expect(
                clippy::cast_possible_truncation,
                reason = "an 8-bit fill is resolved to f32 for the GPU"
            )]
            let height = decode_liquid_fraction(level) as f32;
            layer.subsurface_color_pad = [f32::from(full), 0.0, 0.0, -height];
            layer
        }));
        Self { full, first }
    }

    /// Return the S64 entry for an authoritative fill level.
    #[must_use]
    pub fn material(self, level: u8) -> MaterialId {
        match level {
            0 => 0,
            u8::MAX => self.full,
            _ => self.first + (u16::from(level) - 1),
        }
    }
}

impl MaterialGpu {
    pub(crate) const fn is_grass_turf(&self) -> bool {
        self.subsurface_color_pad[3].round_ties_even().to_bits()
            == MATERIAL_FLAG_GRASS_TURF.to_bits()
    }

    // Negative classes are partially filled liquids. A ray can also
    // pass between blades or through gaps in the two foliage classes.
    pub(crate) const fn has_subcell_geometry(&self) -> bool {
        let kind = self.subsurface_color_pad[3];
        let class = kind.round_ties_even().to_bits();
        kind < 0.0
            || self.is_grass_turf()
            || class == MATERIAL_FLAG_POROUS_FOLIAGE.to_bits()
            || class == PINE_NEEDLES.to_bits()
    }

    /// Mirror the class tag and opaque-panel exception in `is_crystal`.
    pub(crate) fn is_transparent_crystal(&self) -> bool {
        self.subsurface_color_pad[3].round_ties_even().to_bits()
            == MATERIAL_FLAG_CRYSTAL_ICE.to_bits()
            && self.metallic_emission_opacity_ior[2] < 0.99
    }

    /// The reserved empty material (vacuum): absorbs nothing, emits nothing,
    /// reflects nothing.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            albedo_roughness: [0.0, 0.0, 0.0, 1.0],
            metallic_emission_opacity_ior: [0.0, 0.0, 0.0, 1.0],
            absorption_subsurface: [0.0, 0.0, 0.0, 0.0],
            subsurface_color_pad: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Pack a full [`OpticalProps`] record into a GPU palette entry without
    /// dropping any optical field.
    #[must_use]
    pub const fn from_optical(optical: &OpticalProps) -> Self {
        Self {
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
            absorption_subsurface: [
                optical.absorption[0],
                optical.absorption[1],
                optical.absorption[2],
                optical.subsurface,
            ],
            subsurface_color_pad: [
                optical.subsurface_color[0],
                optical.subsurface_color[1],
                optical.subsurface_color[2],
                0.0,
            ],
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
        let mut gpu = MaterialGpu::from_optical(&def.optical);
        match def.display_name_key.as_ref() {
            "material.wood" | "material.workbench" | "material.bed_block" => {
                gpu.subsurface_color_pad[3] = MATERIAL_FLAG_WOOD_BARK;
            }
            "material.birch_wood" => gpu.subsurface_color_pad[3] = BIRCH_BARK,
            "material.cactus" => gpu.subsurface_color_pad[3] = CACTUS_STEM,
            "material.frost_needles" => gpu.subsurface_color_pad[3] = PINE_NEEDLES,
            "material.grass" => {
                gpu.subsurface_color_pad[3] = MATERIAL_FLAG_GRASS_TURF;
            }
            "material.snow" => {
                gpu.subsurface_color_pad[3] = MATERIAL_FLAG_SNOW_DRIFT;
            }
            "material.coal" => gpu.subsurface_color_pad[3] = COAL,
            "material.clay" => gpu.subsurface_color_pad[3] = CLAY,
            "material.farmland" => gpu.subsurface_color_pad[3] = TILLED_SOIL,
            "material.ash" => gpu.subsurface_color_pad[3] = ASH,
            "material.dirt" => {
                gpu.subsurface_color_pad[3] = MATERIAL_FLAG_GRANULAR_SOIL;
            }
            "material.lava" | "material.campfire" => {
                gpu.subsurface_color_pad[3] = MATERIAL_FLAG_MOLTEN_LAVA;
            }
            "material.sand" => {
                gpu.subsurface_color_pad[3] = MATERIAL_FLAG_SAND_RIPPLE;
            }
            "material.gravel" => {
                gpu.subsurface_color_pad[3] = MATERIAL_FLAG_GRAVEL_COBBLE;
            }
            "material.iron_ore" | "material.copper_ore" => {
                gpu.subsurface_color_pad[3] = MATERIAL_FLAG_ORE_VEIN;
            }
            "material.ice" | "material.glass" | "material.solar_panel" => {
                gpu.subsurface_color_pad[3] = MATERIAL_FLAG_CRYSTAL_ICE;
            }
            "material.iron"
            | "material.copper"
            | "material.steel"
            | "material.pump"
            | "material.processor_block"
            | "material.service_robot"
            | "material.casting_table"
            | "material.steam_engine"
            | "material.crusher"
            | "material.press"
            | "material.assembler"
            | "material.printer_3d"
            | "material.generator"
            | "material.wire_block"
            | "material.control_seat"
            | "material.thruster_block"
            | "material.fuel_tank"
            | "material.wing_block"
            | "material.hull_block"
            | "material.chemical_reactor" => {
                gpu.subsurface_color_pad[3] = MATERIAL_FLAG_ENGINEERED_METAL;
            }
            "material.flesh"
            | "material.bone"
            | "material.chitin"
            | "material.scale"
            | "material.bioluminescent_fungi" => {
                gpu.subsurface_color_pad[3] = MATERIAL_FLAG_ORGANIC_BIO;
            }
            "material.furnace" | "material.stone_mill" => {
                gpu.subsurface_color_pad[3] = MATERIAL_FLAG_MASONRY_BRICK;
            }
            _ if def.phase_at_293k == Phase::Solid
                && def.optical.opacity > 0.0
                && def.optical.opacity < 0.95
                && def.optical.roughness >= 0.5
                && def.optical.subsurface > 0.25 =>
            {
                gpu.subsurface_color_pad[3] = MATERIAL_FLAG_POROUS_FOLIAGE;
            }
            _ => {}
        }
        palette.push(gpu);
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
    use cosmos_core::material::{MaterialRegistry, OpticalProps};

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
        // Four vec4<f32> in a WGSL storage buffer (64 bytes, 16-byte aligned).
        assert_eq!(std::mem::size_of::<MaterialGpu>(), 64);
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
    fn full_optical_properties_reach_the_palette() {
        let registry = bundled();
        let palette = build_material_palette(&registry);

        for name in [
            "stone",
            "iron",
            "water",
            "wood",
            "birch_wood",
            "cactus",
            "frost_needles",
            "mangrove_leaves",
        ] {
            let id = registry.id_of(name).expect("bundled registry has material");
            let def = registry.get(id).expect("material id resolves");
            let entry = palette[usize::from(id)];

            assert_eq!(
                entry.albedo_roughness,
                [
                    def.optical.albedo[0],
                    def.optical.albedo[1],
                    def.optical.albedo[2],
                    def.optical.roughness,
                ],
                "{name}: albedo/roughness mismatch"
            );
            assert_eq!(
                entry.metallic_emission_opacity_ior,
                [
                    def.optical.metallic,
                    def.optical.emission,
                    def.optical.opacity,
                    def.optical.ior,
                ],
                "{name}: metallic/emission/opacity/ior mismatch"
            );
            assert_eq!(
                entry.absorption_subsurface,
                [
                    def.optical.absorption[0],
                    def.optical.absorption[1],
                    def.optical.absorption[2],
                    def.optical.subsurface,
                ],
                "{name}: absorption/subsurface mismatch"
            );
            let expected_flag = match name {
                "wood" => super::MATERIAL_FLAG_WOOD_BARK,
                "birch_wood" => super::BIRCH_BARK,
                "cactus" => super::CACTUS_STEM,
                "frost_needles" => super::PINE_NEEDLES,
                "mangrove_leaves" => super::MATERIAL_FLAG_POROUS_FOLIAGE,
                "iron" => super::MATERIAL_FLAG_ENGINEERED_METAL,
                _ => 0.0,
            };
            assert_eq!(
                entry.subsurface_color_pad,
                [
                    def.optical.subsurface_color[0],
                    def.optical.subsurface_color[1],
                    def.optical.subsurface_color[2],
                    expected_flag,
                ],
                "{name}: subsurface_color mismatch"
            );
        }

        // Verify water's non-zero translucency fields survived intact without foliage flag.
        let water_id = registry.id_of("water").expect("water exists");
        let water_gpu = palette[usize::from(water_id)];
        assert!(water_gpu.metallic_emission_opacity_ior[2] < 1.0);
        assert!(water_gpu.absorption_subsurface[0] > 0.0);
        assert!(water_gpu.absorption_subsurface[3] > 0.0);
        assert!(water_gpu.subsurface_color_pad[2] > 0.0);
        assert_eq!(water_gpu.subsurface_color_pad[3], 0.0);

        // Leaves are solid, rough, partially opaque foliage with subsurface scattering.
        let leaves_id = registry.id_of("leaves").expect("leaves exists");
        assert_eq!(
            palette[usize::from(leaves_id)].subsurface_color_pad[3],
            super::MATERIAL_FLAG_POROUS_FOLIAGE
        );
        // Smooth translucent media (ice, glass) use crystal-ice surface class (never porous foliage).
        let ice_id = registry.id_of("ice").expect("ice exists");
        let glass_id = registry.id_of("glass").expect("glass exists");
        let panel_id = registry.id_of("solar_panel").expect("solar panel exists");
        assert!(palette[usize::from(ice_id)].is_transparent_crystal());
        assert!(palette[usize::from(glass_id)].is_transparent_crystal());
        assert!(!palette[usize::from(panel_id)].is_transparent_crystal());
        assert_eq!(
            palette[usize::from(ice_id)].subsurface_color_pad[3],
            super::MATERIAL_FLAG_CRYSTAL_ICE
        );
        assert_eq!(
            palette[usize::from(glass_id)].subsurface_color_pad[3],
            super::MATERIAL_FLAG_CRYSTAL_ICE
        );
    }

    #[test]
    fn from_optical_preserves_every_field() {
        let optical = OpticalProps {
            albedo: [0.6, 0.85, 0.95],
            roughness: 0.12,
            metallic: 0.0,
            emission: 0.25,
            ior: 1.31,
            opacity: 0.65,
            absorption: [0.45, 0.14, 0.05],
            subsurface: 0.78,
            subsurface_color: [0.55, 0.82, 1.0],
            _padding: 0.0,
        };
        let gpu = MaterialGpu::from_optical(&optical);
        assert_eq!(gpu.albedo_roughness, [0.6, 0.85, 0.95, 0.12]);
        assert_eq!(gpu.metallic_emission_opacity_ior, [0.0, 0.25, 0.65, 1.31]);
        assert_eq!(gpu.absorption_subsurface, [0.45, 0.14, 0.05, 0.78]);
        assert_eq!(gpu.subsurface_color_pad, [0.55, 0.82, 1.0, 0.0]);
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

    #[test]
    fn progression_and_ship_materials_map_to_expected_procedural_classes() {
        let registry = bundled();
        let palette = build_material_palette(&registry);
        for (name, expected_flag) in [
            ("coal", super::COAL),
            ("farmland", super::TILLED_SOIL),
            ("clay", super::CLAY),
            ("ash", super::ASH),
            ("workbench", super::MATERIAL_FLAG_WOOD_BARK),
            ("bed_block", super::MATERIAL_FLAG_WOOD_BARK),
            ("stone_mill", super::MATERIAL_FLAG_MASONRY_BRICK),
            ("campfire", super::MATERIAL_FLAG_MOLTEN_LAVA),
            ("solar_panel", super::MATERIAL_FLAG_CRYSTAL_ICE),
            ("casting_table", super::MATERIAL_FLAG_ENGINEERED_METAL),
            ("steam_engine", super::MATERIAL_FLAG_ENGINEERED_METAL),
            ("crusher", super::MATERIAL_FLAG_ENGINEERED_METAL),
            ("press", super::MATERIAL_FLAG_ENGINEERED_METAL),
            ("assembler", super::MATERIAL_FLAG_ENGINEERED_METAL),
            ("printer_3d", super::MATERIAL_FLAG_ENGINEERED_METAL),
            ("generator", super::MATERIAL_FLAG_ENGINEERED_METAL),
            ("wire_block", super::MATERIAL_FLAG_ENGINEERED_METAL),
            ("control_seat", super::MATERIAL_FLAG_ENGINEERED_METAL),
            ("thruster_block", super::MATERIAL_FLAG_ENGINEERED_METAL),
            ("fuel_tank", super::MATERIAL_FLAG_ENGINEERED_METAL),
            ("wing_block", super::MATERIAL_FLAG_ENGINEERED_METAL),
            ("hull_block", super::MATERIAL_FLAG_ENGINEERED_METAL),
            ("chemical_reactor", super::MATERIAL_FLAG_ENGINEERED_METAL),
        ] {
            let id = registry
                .id_of(name)
                .unwrap_or_else(|| panic!("missing material {name}"));
            assert_eq!(
                palette[usize::from(id)].subsurface_color_pad[3],
                expected_flag,
                "unexpected procedural class for {name}"
            );
        }
    }
}
