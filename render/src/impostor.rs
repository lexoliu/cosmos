//! Analytic spherical planet impostors rendered beyond the 4 km voxel horizon.

use bytemuck::{Pod, Zeroable};

/// World-space description of a distant planet or moon for impostor rendering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanetImpostorDesc {
    /// Planet centre in the shared `i64` voxel coordinate space (metres).
    pub center_m: [i64; 3],
    /// Solid surface radius in metres.
    pub radius_m: f32,
    /// Linear surface albedo (`rgb`).
    pub albedo: [f32; 3],
    /// Atmosphere shell height above the solid radius in metres.
    pub atmosphere_height_m: f32,
    /// Linear atmosphere rim scattering tint (`rgb`).
    pub atmosphere_tint: [f32; 3],
    /// Atmosphere rim glow intensity multiplier.
    pub atmosphere_intensity: f32,
}

/// One distant planet or moon rendered analytically beyond the 4 km S64 horizon.
///
/// Layout mirrors `PlanetImpostor` in `assets/shaders/atmosphere.wgsl` (48 bytes,
/// 16-byte aligned). Positions are camera-relative in metres (converted from the
/// shared `i64` voxel coordinate space on the CPU) to keep `f32` precision intact.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PlanetImpostorGpu {
    /// `xyz` = camera-relative planet centre (m), `w` = solid surface radius (m).
    /// A radius `<= 0.0` marks an inactive slot.
    pub rel_center_radius: [f32; 4],
    /// `rgb` = linear surface albedo, `w` = atmosphere shell height above surface (m).
    pub albedo_atmosphere: [f32; 4],
    /// `rgb` = linear atmosphere rim scattering tint, `w` = rim glow intensity.
    pub atmo_tint_density: [f32; 4],
}

impl PlanetImpostorGpu {
    /// Inactive placeholder slot so the GPU storage buffer always has at least
    /// one element.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            rel_center_radius: [0.0, 0.0, 0.0, 0.0],
            albedo_atmosphere: [0.0, 0.0, 0.0, 0.0],
            atmo_tint_density: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Construct a GPU planet impostor from shared `i64` world coordinates
    /// (metres), converting to camera-relative `f32` on the CPU.
    #[must_use]
    pub fn from_desc(
        desc: &PlanetImpostorDesc,
        camera_origin_m: [i64; 3],
        camera_offset_m: [f32; 3],
    ) -> Self {
        #[expect(
            clippy::cast_precision_loss,
            reason = "camera-relative planet distances intentionally lower from i64 metres to f32 for GPU shaders"
        )]
        let rel = [
            (desc.center_m[0] - camera_origin_m[0]) as f32 - camera_offset_m[0],
            (desc.center_m[1] - camera_origin_m[1]) as f32 - camera_offset_m[1],
            (desc.center_m[2] - camera_origin_m[2]) as f32 - camera_offset_m[2],
        ];
        Self {
            rel_center_radius: [rel[0], rel[1], rel[2], desc.radius_m.max(0.0)],
            albedo_atmosphere: [
                desc.albedo[0],
                desc.albedo[1],
                desc.albedo[2],
                desc.atmosphere_height_m.max(0.0),
            ],
            atmo_tint_density: [
                desc.atmosphere_tint[0],
                desc.atmosphere_tint[1],
                desc.atmosphere_tint[2],
                desc.atmosphere_intensity.max(0.0),
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{PlanetImpostorDesc, PlanetImpostorGpu};

    #[test]
    fn impostor_layout_matches_wgsl_size() {
        assert_eq!(std::mem::size_of::<PlanetImpostorGpu>(), 48);
        assert_eq!(std::mem::align_of::<PlanetImpostorGpu>(), 4);
    }

    #[test]
    fn world_coords_convert_to_camera_relative_f32() {
        let desc = PlanetImpostorDesc {
            center_m: [1_000_020_000, 1_000_000_000, 1_000_000_000],
            radius_m: 5_000.0,
            albedo: [0.2, 0.5, 0.8],
            atmosphere_height_m: 400.0,
            atmosphere_tint: [0.3, 0.6, 1.0],
            atmosphere_intensity: 1.2,
        };
        let impostor = PlanetImpostorGpu::from_desc(
            &desc,
            [1_000_000_000, 1_000_000_000, 1_000_000_000],
            [0.5, 1.5, 0.25],
        );
        assert!((impostor.rel_center_radius[0] - 19_999.5).abs() < 1e-3);
        assert!((impostor.rel_center_radius[1] + 1.5).abs() < 1e-3);
        assert!((impostor.rel_center_radius[2] + 0.25).abs() < 1e-3);
        assert_eq!(impostor.rel_center_radius[3], 5_000.0);
    }
}
