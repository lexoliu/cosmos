//! Bruneton/Hillaire atmospheric LUTs, temporal 3D froxel aerial perspective,
//! deterministic seeded 1024² starfield cubemap, and volumetric cloud noise /
//! weather map GPU resources.
//!
//! Parameters are derived from planetary radius, atmosphere height, surface
//! pressure, and atmospheric gas composition (matching `PlanetDef` in
//! `cosmos-planet`) so Earth-like, Desert, Frozen, Volcanic, Radiation, and
//! airless Asteroid worlds produce physically distinct skies.

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use wgpu::util::DeviceExt as _;

use crate::shader::{resolve_includes, sources};

// A cube face spans two radii. This samples the starter planet at
// 52 m or finer, outside the region covered by metre-scale voxels.
const SURFACE_FACE_SIZE: u32 = 192;
// At a 1 km cloud base a central equal-area texel spans 25 m,
// matching the smallest cells of the 32³ erosion volume.
pub(crate) const CLOUD_LIGHT_SIZE: u32 = 160;

/// One radial sample. The albedo includes any projected canopy, while the
/// growing conditions also apply to turf visible through gaps in the canopy.
#[derive(Clone, Copy, Debug)]
pub struct PlanetSurfaceSample {
    /// Mean linear reflectance of this patch.
    pub albedo: [f32; 3],
    /// Height relative to the reference sphere, in metres.
    pub elevation_m: f32,
    /// Fraction of senescent grass, from fresh green (0) to dry straw (1).
    pub senescence: f32,
}

impl PlanetSurfaceSample {
    // Linear straw reflectance from the resolved meadow tips. The mean of
    // the root and tip shading factors in filtered_albedo is (0.59 + 0.83)/2.
    pub(crate) const TURF: [f32; 4] = [0.31, 0.24, 0.08, 0.71];

    /// Average a stand of grass before blending in the crowns above it.
    #[must_use]
    pub fn turf_albedo(green: [f32; 3], senescence: f32) -> [f32; 3] {
        std::array::from_fn(|i| {
            Self::TURF[3] * (Self::TURF[i] - green[i]).mul_add(senescence, green[i])
        })
    }
}

/// The active planet beyond the resident voxels. RGB is linear albedo.
///
/// Alpha encodes the signed height relative to the reference sphere, using
/// the actual relief of this world to preserve small differences in slope.
#[derive(Debug)]
pub struct PlanetSurfaceMap {
    texels: Vec<[u8; 4]>,
    senescence: Vec<u8>,
    relief_m: f32,
}

impl PlanetSurfaceMap {
    /// Sample relief, visible colour and growing conditions together.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "cube coordinates are bounded by the face size"
    )]
    pub fn from_sampler(sample: impl Fn([f64; 3]) -> PlanetSurfaceSample + Sync) -> Self {
        let edge = SURFACE_FACE_SIZE as usize;
        let texel = |i: usize| {
            let coord = |k: usize| {
                2.0f64.mul_add(f64::from(k as u32), 1.0) / f64::from(SURFACE_FACE_SIZE) - 1.0
            };
            let u = coord(i % edge);
            let v = coord((i / edge) % edge);
            // WebGPU cube faces in +X, -X, +Y, -Y, +Z, -Z order.
            let p = match i / (edge * edge) {
                0 => [1.0, -v, -u],
                1 => [-1.0, -v, u],
                2 => [u, 1.0, v],
                3 => [u, -1.0, -v],
                4 => [u, -v, 1.0],
                _ => [-u, -v, -1.0],
            };
            let inv = u.mul_add(u, v.mul_add(v, 1.0)).sqrt().recip();
            sample(p.map(|x| x * inv))
        };
        let samples: Vec<_> = (0..6 * edge * edge).into_par_iter().map(texel).collect();
        Self::encode(samples)
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "UNORM channels are saturated before quantisation"
    )]
    fn encode(samples: Vec<PlanetSurfaceSample>) -> Self {
        // Zero marks an absent map. Even a flat planet has growing conditions.
        let relief_m = samples
            .iter()
            .map(|s| s.elevation_m.abs())
            .fold(1.0, f32::max);
        let unorm = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        let (texels, senescence) = samples
            .into_iter()
            .map(|sample| {
                let [r, g, b] = sample.albedo;
                let height = (sample.elevation_m / relief_m).mul_add(0.5, 0.5);
                ([r, g, b, height].map(unorm), unorm(sample.senescence))
            })
            .unzip();
        Self {
            texels,
            senescence,
            relief_m,
        }
    }

    fn upload(&self, queue: &wgpu::Queue, terrain: &wgpu::Texture, climate: &wgpu::Texture) {
        // One RGBA8 terrain texel and one R8 climate texel per direction.
        for (texture, data, texel_bytes) in [
            (terrain, bytemuck::cast_slice(&self.texels), 4),
            (climate, self.senescence.as_slice(), 1),
        ] {
            queue.write_texture(
                texture.as_image_copy(),
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(texture.width() * texel_bytes),
                    rows_per_image: Some(texture.height()),
                },
                texture.size(),
            );
        }
    }
}

/// Higher resolution surface between resident voxels and the planet cube.
/// The axes span a tangent plane whose normal points out of the planet.
#[derive(Debug)]
pub struct PlanetSurfaceRegion {
    axes: [[f32; 3]; 2],
    columns: Vec<[u32; 4]>,
    relief_m: f32,
}

impl PlanetSurfaceRegion {
    /// One column per metre voxel across the L1 region.
    pub const EDGE: u32 = 1024;
    /// Width of the tangent plane in metres.
    pub const WIDTH_M: f32 = crate::L1_MAX_DISTANCE_M;
    /// Distance between adjacent texel centres on the tangent plane.
    #[expect(
        clippy::cast_precision_loss,
        reason = "the grid edge fits exactly in f32"
    )]
    pub const SPACING_M: f32 = Self::WIDTH_M / Self::EDGE as f32;

    /// Encode ground and vertical occupancy in one integer texture. The
    /// unit axes point along increasing columns and rows respectively.
    ///
    /// # Panics
    ///
    /// Panics unless there are exactly `EDGE × EDGE` samples.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "local terrain heights and tree tips fit in whole i32 metres and f32"
    )]
    pub fn new(axes: [[f32; 3]; 2], samples: &[cosmos_core::biome::SurfaceColumn]) -> Self {
        assert_eq!(
            samples.len(),
            (Self::EDGE * Self::EDGE) as usize,
            "regional surface dimensions"
        );
        let mut relief_m = 1.0_f32;
        let columns = samples
            .iter()
            .map(|cell| {
                // Preserve the exponent and leading seven mantissa bits. At
                // 32 m relief this gives quarter-metre height increments.
                let ground = cell.elevation_m.to_bits() & 0xffff_0000;
                let base = f32::from_bits(ground).floor() as i32;
                relief_m = relief_m.max(cell.elevation_m.abs());
                let mut occupancy = |layer: cosmos_core::biome::PlantLayer| {
                    if layer.mask == 0 || layer.top_m <= base {
                        return 0;
                    }
                    relief_m = relief_m.max(layer.top_m as f32 + 0.5);
                    // Convert top-down coverage to one bit per metre above
                    // the ground. Only the first 32 levels are above this cell.
                    let height = layer.top_m.abs_diff(base);
                    let levels = layer.mask.reverse_bits();
                    if height > u32::BITS {
                        levels.checked_shl(height - u32::BITS).unwrap_or_default()
                    } else {
                        levels >> (u32::BITS - height)
                    }
                };
                [
                    ground | u32::from(cell.material),
                    u32::from(cell.wood.material) | (u32::from(cell.leaves.material) << 16),
                    occupancy(cell.wood),
                    occupancy(cell.leaves),
                ]
            })
            .collect();
        Self {
            axes,
            columns,
            relief_m,
        }
    }
}

pub(crate) fn region_texture(
    device: &wgpu::Device,
    edge: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    create_map_texture(
        device,
        "local terrain and canopy",
        edge,
        edge,
        wgpu::TextureFormat::Rgba32Uint,
    )
}

pub(crate) fn surface_cube(
    device: &wgpu::Device,
    edge: u32,
    format: wgpu::TextureFormat,
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: edge,
            height: edge,
            depth_or_array_layers: 6,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    });
    (texture, view)
}

/// Width of the Bruneton/Hillaire atmospheric transmittance LUT (`mu_s` axis).
pub const TRANSMITTANCE_LUT_WIDTH: u32 = 256;
/// Height of the Bruneton/Hillaire atmospheric transmittance LUT (altitude axis).
pub const TRANSMITTANCE_LUT_HEIGHT: u32 = 64;
/// Side length of the square Hillaire multi-scattering LUT (`32x32`).
pub const MULTISCATTER_LUT_SIZE: u32 = 32;

/// Horizontal resolution of the temporal aerial-perspective froxel volume.
pub const FROXEL_WIDTH: u32 = 160;
/// Vertical resolution of the temporal aerial-perspective froxel volume.
pub const FROXEL_HEIGHT: u32 = 90;
/// Depth slice count of the temporal aerial-perspective froxel volume.
pub const FROXEL_DEPTH: u32 = 64;

/// Face resolution of the startup-generated deterministic starfield cubemap.
pub const STARFIELD_FACE_SIZE: u32 = 1024;
/// Default deterministic seed for the procedural starfield cubemap.
pub const DEFAULT_STARFIELD_SEED: u32 = 0xC050_5101;

/// Edge length of the tileable 3D Perlin-Worley base cloud noise volume.
pub const CLOUD_BASE_NOISE_SIZE: u32 = 128;
/// Edge length of the tileable 3D high-frequency Worley detail cloud noise volume.
pub const CLOUD_DETAIL_NOISE_SIZE: u32 = 32;
/// Default edge length of the CPU-uploaded 2D weather cloud-water map.
pub const DEFAULT_WEATHER_MAP_SIZE: u32 = 128;

/// Standard sea-level atmospheric pressure in Pascals (1 atm).
pub const EARTH_SURFACE_PRESSURE_PA: f32 = 101_325.0;

/// Canonical Earth Rayleigh scattering coefficients at 1 atm (m⁻¹) from Spec 05.
pub const EARTH_RAYLEIGH_BETA_M1: [f32; 3] = [5.802e-6, 13.558e-6, 33.1e-6];

/// Canonical Earth Rayleigh scale height (m) used to preserve optical depth on
/// finite-radius Cosmos planets (`radius ~ 5 km`, `atmosphere_height ~ 8 km`).
const EARTH_REFERENCE_SCALE_HEIGHT_M: f32 = 8_000.0;

/// Atmospheric gas & aerosol composition driving Rayleigh, Mie, and trace-gas
/// absorption spectra.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AtmosphereComposition {
    /// N₂/O₂ + O₃: canonical Earth blue sky and red sunsets.
    EarthLike,
    /// CO₂ + suspended iron-oxide dust: warm ochre/salmon desert sky.
    Desert,
    /// Thin N₂/CH₄: crisp cyan-indigo frozen sky with red methane absorption.
    Frozen,
    /// Dense SO₂/CO₂ + volcanic ash: smoky orange-red volcanic sky.
    Volcanic,
    /// Ionized thin atmosphere with green-yellow trace absorption.
    Radiation,
    /// Vacuum / airless asteroid or deep space.
    Airless,
    /// Explicit per-channel Rayleigh, Mie, and absorption coefficients (at
    /// Earth reference scale height 8 km, 1 atm).
    Custom {
        /// RGB Rayleigh scattering coefficients (m⁻¹ at 1 atm, 8 km reference height).
        rayleigh_beta: [f32; 3],
        /// RGB Mie aerosol scattering coefficients (m⁻¹).
        mie_scattering: [f32; 3],
        /// Scalar Mie extinction coefficient (m⁻¹).
        mie_extinction: f32,
        /// Henyey-Greenstein forward scattering asymmetry `g` in `(-1, 1)`.
        mie_g: f32,
        /// RGB ozone or trace-gas absorption coefficients (m⁻¹).
        ozone_absorption: [f32; 3],
    },
}

/// CPU-side planetary atmosphere & cloud-shell specification derived from a
/// planet definition (`PlanetDef`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanetAtmosphereConfig {
    /// Planet centre in the shared `i64` voxel coordinate space (metres).
    pub planet_center_m: [i64; 3],
    /// Solid planetary radius in metres (e.g. `5000.0` for starter planet).
    pub planet_radius_m: f32,
    /// Whether the planet has an atmosphere (`false` for airless asteroids/space).
    pub has_atmosphere: bool,
    /// Atmosphere shell thickness above `planet_radius_m` in metres.
    pub atmosphere_height_m: f32,
    /// Surface atmospheric pressure in Pascals (`101_325.0` = 1 atm).
    pub surface_pressure_pa: f32,
    /// Gas & aerosol composition.
    pub composition: AtmosphereComposition,
    /// Mean surface albedo for multi-scattering ground bounce.
    pub ground_albedo: f32,
    /// Solar irradiance at top of atmosphere (RGB, linear HDR).
    pub solar_irradiance: [f32; 3],
    /// Geographic north in world coordinates for spherical weather sampling.
    pub spin_axis: [f32; 3],
    /// Radial acceleration at the surface (m/s²).
    pub surface_gravity_m_s2: f32,
    /// Authoritative wind velocity (m/s) from `cosmos-simulate`.
    pub wind_velocity_m_s: [f32; 3],
    /// Volumetric cloud shell lower altitude above surface (m).
    pub cloud_base_altitude_m: f32,
    /// Volumetric cloud shell upper altitude above surface (m).
    pub cloud_top_altitude_m: f32,
    /// Global cloud coverage offset (`-1.0..=1.0`, `0.0` = follow weather map).
    pub cloud_coverage_bias: f32,
    /// Global cloud optical density multiplier (`0.0` disables clouds, `1.0` default).
    pub cloud_density_scale: f32,
}

// Incident starlight before atmospheric extinction, in renderer radiance
// units. The starter atmosphere transmits approximately [10.8, 9.8, 8.2]
// at zenith. Planet colours come from the intervening gas and aerosols.
// Preserve the stellar spectrum of the Earth-like preset and normalize
// its power to the daylight calibration used by the light table.
const STELLAR_IRRADIANCE: [f32; 3] = [6.4 * 1.86, 6.1 * 1.86, 5.7 * 1.86];

impl Default for PlanetAtmosphereConfig {
    fn default() -> Self {
        Self::earth_like()
    }
}

impl PlanetAtmosphereConfig {
    /// Earth-like starter planet positioned so world origin `(0, 0, 0)` rests
    /// at sea level with radial up `+Y`.
    #[must_use]
    pub const fn earth_like() -> Self {
        Self {
            planet_center_m: [0, -5_000, 0],
            planet_radius_m: 5_000.0,
            has_atmosphere: true,
            atmosphere_height_m: 8_000.0,
            surface_pressure_pa: EARTH_SURFACE_PRESSURE_PA,
            composition: AtmosphereComposition::EarthLike,
            ground_albedo: 0.25,
            solar_irradiance: STELLAR_IRRADIANCE,
            spin_axis: [0.0, 0.0, 1.0],
            surface_gravity_m_s2: 9.806_65, // standard gravity for standalone test scenes
            wind_velocity_m_s: [4.5, 0.0, 2.0],
            cloud_base_altitude_m: 900.0,
            cloud_top_altitude_m: 2_200.0,
            cloud_coverage_bias: 0.0,
            cloud_density_scale: 1.0,
        }
    }

    /// Arid desert planet with dust-rich Mie scattering and warm ochre sky.
    #[must_use]
    pub const fn desert() -> Self {
        Self {
            planet_center_m: [0, -4_300, 0],
            planet_radius_m: 4_300.0,
            has_atmosphere: true,
            atmosphere_height_m: 6_900.0,
            surface_pressure_pa: 82_000.0,
            composition: AtmosphereComposition::Desert,
            ground_albedo: 0.35,
            solar_irradiance: STELLAR_IRRADIANCE,
            spin_axis: [0.0, 0.0, 1.0],
            surface_gravity_m_s2: 9.806_65, // standard gravity for standalone test scenes
            wind_velocity_m_s: [9.0, 0.0, 3.5],
            cloud_base_altitude_m: 1_200.0,
            cloud_top_altitude_m: 2_100.0,
            cloud_coverage_bias: -0.25,
            cloud_density_scale: 0.65,
        }
    }

    /// Frozen ice world with thin N₂/CH₄ atmosphere and cyan-indigo sky.
    #[must_use]
    pub const fn frozen() -> Self {
        Self {
            planet_center_m: [0, -4_700, 0],
            planet_radius_m: 4_700.0,
            has_atmosphere: true,
            atmosphere_height_m: 7_500.0,
            surface_pressure_pa: 68_000.0,
            composition: AtmosphereComposition::Frozen,
            ground_albedo: 0.55,
            solar_irradiance: STELLAR_IRRADIANCE,
            spin_axis: [0.0, 0.0, 1.0],
            surface_gravity_m_s2: 9.806_65, // standard gravity for standalone test scenes
            wind_velocity_m_s: [7.0, 0.0, -4.0],
            cloud_base_altitude_m: 700.0,
            cloud_top_altitude_m: 1_700.0,
            cloud_coverage_bias: 0.05,
            cloud_density_scale: 0.9,
        }
    }

    /// Volcanic world with dense SO₂/ash atmosphere and fiery amber-red sky.
    #[must_use]
    pub const fn volcanic() -> Self {
        Self {
            planet_center_m: [0, -4_500, 0],
            planet_radius_m: 4_500.0,
            has_atmosphere: true,
            atmosphere_height_m: 7_200.0,
            surface_pressure_pa: 185_000.0,
            composition: AtmosphereComposition::Volcanic,
            ground_albedo: 0.12,
            solar_irradiance: STELLAR_IRRADIANCE,
            spin_axis: [0.0, 0.0, 1.0],
            surface_gravity_m_s2: 9.806_65, // standard gravity for standalone test scenes
            wind_velocity_m_s: [11.0, 0.0, 6.0],
            cloud_base_altitude_m: 600.0,
            cloud_top_altitude_m: 2_400.0,
            cloud_coverage_bias: 0.15,
            cloud_density_scale: 1.25,
        }
    }

    /// Airless asteroid or deep space vacuum: zero atmospheric scattering,
    /// full unextinguished starfield cubemap and unreddened solar disc.
    #[must_use]
    pub const fn airless() -> Self {
        Self {
            planet_center_m: [0, -2_000, 0],
            planet_radius_m: 2_000.0,
            has_atmosphere: false,
            atmosphere_height_m: 0.0,
            surface_pressure_pa: 0.0,
            composition: AtmosphereComposition::Airless,
            ground_albedo: 0.15,
            solar_irradiance: STELLAR_IRRADIANCE,
            spin_axis: [0.0, 0.0, 1.0],
            surface_gravity_m_s2: 9.806_65, // standard gravity for standalone test scenes
            wind_velocity_m_s: [0.0, 0.0, 0.0],
            cloud_base_altitude_m: 0.0,
            cloud_top_altitude_m: 0.0,
            cloud_coverage_bias: -1.0,
            cloud_density_scale: 0.0,
        }
    }

    /// Construct from explicit `PlanetDef`-equivalent fields.
    #[must_use]
    pub fn from_planet_params(
        planet_center_m: [i64; 3],
        planet_radius_m: f32,
        has_atmosphere: bool,
        atmosphere_height_m: f32,
        surface_pressure_pa: f32,
        composition: AtmosphereComposition,
    ) -> Self {
        let mut cfg = match composition {
            AtmosphereComposition::EarthLike => Self::earth_like(),
            AtmosphereComposition::Desert => Self::desert(),
            AtmosphereComposition::Frozen => Self::frozen(),
            AtmosphereComposition::Volcanic => Self::volcanic(),
            AtmosphereComposition::Airless => Self::airless(),
            AtmosphereComposition::Radiation | AtmosphereComposition::Custom { .. } => {
                Self::earth_like()
            }
        };
        cfg.planet_center_m = planet_center_m;
        cfg.planet_radius_m = planet_radius_m.max(1.0);
        cfg.has_atmosphere =
            has_atmosphere && atmosphere_height_m > 0.0 && surface_pressure_pa > 0.0;
        cfg.atmosphere_height_m = if cfg.has_atmosphere {
            atmosphere_height_m.max(100.0)
        } else {
            0.0
        };
        cfg.surface_pressure_pa = if cfg.has_atmosphere {
            surface_pressure_pa.max(0.0)
        } else {
            0.0
        };
        cfg.composition = composition;
        cfg.cloud_base_altitude_m = cfg.atmosphere_height_m * 0.12;
        cfg.cloud_top_altitude_m = cfg.atmosphere_height_m * 0.28;
        if !cfg.has_atmosphere {
            cfg.cloud_density_scale = 0.0;
        }
        cfg
    }

    /// Pack into camera-relative GPU uniform layout matching `AtmosphereParams`
    /// in `assets/shaders/common/sky.wgsl`.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        reason = "packs per-composition optical constants and camera-relative planet offset into AtmosphereGpu"
    )]
    pub fn to_gpu(&self, camera_origin_m: [i32; 3], camera_offset_m: [f32; 3]) -> AtmosphereGpu {
        let rel_center = [
            (self.planet_center_m[0] - i64::from(camera_origin_m[0])) as f32 - camera_offset_m[0],
            (self.planet_center_m[1] - i64::from(camera_origin_m[1])) as f32 - camera_offset_m[1],
            (self.planet_center_m[2] - i64::from(camera_origin_m[2])) as f32 - camera_offset_m[2],
        ];
        let cam_dist = rel_center[0]
            .mul_add(
                rel_center[0],
                rel_center[1].mul_add(rel_center[1], rel_center[2] * rel_center[2]),
            )
            .sqrt();
        let bottom_r = self.planet_radius_m.max(1.0);
        let altitude = (cam_dist - bottom_r).max(0.0);

        let active = self.has_atmosphere
            && !matches!(self.composition, AtmosphereComposition::Airless)
            && self.atmosphere_height_m > 1.0
            && self.surface_pressure_pa > 1.0;

        if !active {
            return AtmosphereGpu {
                planet_center_radius: [rel_center[0], rel_center[1], rel_center[2], bottom_r],
                atmo_radii_scales: [bottom_r + 1.0, 1.0, 1.0, 0.76],
                rayleigh_scattering: [0.0, 0.0, 0.0, 0.0],
                mie_scattering_extinction: [0.0, 0.0, 0.0, 0.0],
                ozone_absorption_ground: [0.0, 0.0, 0.0, self.ground_albedo],
                solar_irradiance_alt: [
                    self.solar_irradiance[0],
                    self.solar_irradiance[1],
                    self.solar_irradiance[2],
                    altitude,
                ],
                wind_and_flags: [
                    self.wind_velocity_m_s[0],
                    self.wind_velocity_m_s[1],
                    self.wind_velocity_m_s[2],
                    0.0,
                ],
                cloud_shell: [0.0, 0.0, -1.0, 0.0],
                spin_gravity: self.spin_gravity(),
                cloud_drift: [0.0; 4],
                region_u: [0.0; 4],
                region_v: [0.0; 4],
            };
        }

        let atmo_h = self.atmosphere_height_m.max(100.0);
        let top_r = bottom_r + atmo_h;
        // Scale heights calibrated for Cosmos's 5 km planetary curvature so
        // horizon rays span multiple scale heights (producing rich red sunsets
        // while keeping exact Earth zenith vertical optical depth).
        let rayleigh_scale_h = (atmo_h * 0.075).max(50.0);
        let mie_scale_h = (atmo_h * 0.018).max(15.0);

        // Preserve realistic vertical optical depth (`beta * H_R`) across finite
        // planet atmosphere thicknesses, scaled linearly by surface pressure.
        let height_compression = EARTH_REFERENCE_SCALE_HEIGHT_M / rayleigh_scale_h;
        let pressure_ratio = (self.surface_pressure_pa / EARTH_SURFACE_PRESSURE_PA).clamp(0.0, 8.0);
        let coeff_scale = height_compression * pressure_ratio;

        let (base_rayleigh, base_mie, base_mie_ext, mie_g, base_ozone) = match self.composition {
            AtmosphereComposition::EarthLike => (
                EARTH_RAYLEIGH_BETA_M1,
                [3.996e-6, 3.996e-6, 3.996e-6],
                4.44e-6,
                0.80,
                [0.65e-6, 1.881e-6, 0.085e-6],
            ),
            AtmosphereComposition::Desert => (
                // Reddish-amber iron-oxide dust + CO2 scattering.
                [19.5e-6, 11.2e-6, 5.4e-6],
                [12.5e-6, 7.8e-6, 3.6e-6],
                16.0e-6,
                0.72,
                [0.4e-6, 2.2e-6, 6.5e-6],
            ),
            AtmosphereComposition::Frozen => (
                // Thin N2/CH4: crisp cyan-blue scattering + methane red absorption.
                [2.8e-6, 16.5e-6, 33.5e-6],
                [0.9e-6, 1.6e-6, 2.4e-6],
                2.6e-6,
                0.74,
                [5.5e-6, 0.8e-6, 0.1e-6],
            ),
            AtmosphereComposition::Volcanic => (
                // Heavy SO2/ash: strong blue/green extinction, deep red-orange glow.
                [24.0e-6, 9.5e-6, 2.8e-6],
                [18.0e-6, 9.0e-6, 3.5e-6],
                26.0e-6,
                0.85,
                [1.2e-6, 5.5e-6, 14.0e-6],
            ),
            AtmosphereComposition::Radiation => (
                [8.5e-6, 22.0e-6, 14.0e-6],
                [4.5e-6, 6.5e-6, 3.0e-6],
                7.2e-6,
                0.74,
                [3.0e-6, 0.5e-6, 5.0e-6],
            ),
            AtmosphereComposition::Airless => unreachable!("handled above"),
            AtmosphereComposition::Custom {
                rayleigh_beta,
                mie_scattering,
                mie_extinction,
                mie_g,
                ozone_absorption,
            } => (
                rayleigh_beta,
                mie_scattering,
                mie_extinction,
                mie_g,
                ozone_absorption,
            ),
        };

        AtmosphereGpu {
            planet_center_radius: [rel_center[0], rel_center[1], rel_center[2], bottom_r],
            atmo_radii_scales: [top_r, rayleigh_scale_h, mie_scale_h, mie_g],
            rayleigh_scattering: [
                base_rayleigh[0] * coeff_scale,
                base_rayleigh[1] * coeff_scale,
                base_rayleigh[2] * coeff_scale,
                1.0,
            ],
            mie_scattering_extinction: [
                base_mie[0] * coeff_scale,
                base_mie[1] * coeff_scale,
                base_mie[2] * coeff_scale,
                base_mie_ext * coeff_scale,
            ],
            ozone_absorption_ground: [
                base_ozone[0] * coeff_scale,
                base_ozone[1] * coeff_scale,
                base_ozone[2] * coeff_scale,
                self.ground_albedo.clamp(0.0, 1.0),
            ],
            solar_irradiance_alt: [
                self.solar_irradiance[0],
                self.solar_irradiance[1],
                self.solar_irradiance[2],
                altitude,
            ],
            wind_and_flags: [
                self.wind_velocity_m_s[0],
                self.wind_velocity_m_s[1],
                self.wind_velocity_m_s[2],
                1.0,
            ],
            spin_gravity: self.spin_gravity(),
            cloud_drift: [0.0; 4],
            region_u: [0.0; 4],
            region_v: [0.0; 4],
            cloud_shell: [
                self.cloud_base_altitude_m.max(0.0),
                self.cloud_top_altitude_m
                    .max(self.cloud_base_altitude_m + 1.0),
                self.cloud_coverage_bias,
                self.cloud_density_scale.max(0.0),
            ],
        }
    }

    const fn spin_gravity(&self) -> [f32; 4] {
        let [x, y, z] = self.spin_axis;
        [x, y, z, self.surface_gravity_m_s2]
    }

    /// True if LUTs need regeneration compared to another config (ignores
    /// camera-only or wind-only changes).
    #[must_use]
    pub fn lut_parameters_equal(&self, other: &Self) -> bool {
        self.has_atmosphere == other.has_atmosphere
            && self.planet_radius_m.to_bits() == other.planet_radius_m.to_bits()
            && self.atmosphere_height_m.to_bits() == other.atmosphere_height_m.to_bits()
            && self.surface_pressure_pa.to_bits() == other.surface_pressure_pa.to_bits()
            && self.composition == other.composition
            && self.ground_albedo.to_bits() == other.ground_albedo.to_bits()
    }
}

/// GPU uniform layout mirroring `AtmosphereParams` in `assets/shaders/common/sky.wgsl`
/// (twelve 16-byte WGSL vectors).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct AtmosphereGpu {
    /// `xyz` = camera-relative planet centre (m), `w` = solid planet radius (m).
    pub planet_center_radius: [f32; 4],
    /// `x` = atmosphere top radius (m), `y` = Rayleigh scale height (m),
    /// `z` = Mie scale height (m), `w` = Mie anisotropy `g`.
    pub atmo_radii_scales: [f32; 4],
    /// `rgb` = Rayleigh scattering coefficient (m⁻¹), `w` = density multiplier.
    pub rayleigh_scattering: [f32; 4],
    /// `rgb` = Mie scattering coefficient (m⁻¹), `w` = Mie extinction coefficient (m⁻¹).
    pub mie_scattering_extinction: [f32; 4],
    /// `rgb` = ozone / trace-gas absorption (m⁻¹), `w` = ground albedo.
    pub ozone_absorption_ground: [f32; 4],
    /// `rgb` = top-of-atmosphere solar irradiance, `w` = camera altitude (m).
    pub solar_irradiance_alt: [f32; 4],
    /// `xyz` = wind velocity (m/s), `w` = atmosphere active flag (`1.0` or `0.0`).
    pub wind_and_flags: [f32; 4],
    /// `x` = cloud base altitude (m), `y` = cloud top altitude (m),
    /// `z` = coverage bias, `w` = density multiplier.
    pub cloud_shell: [f32; 4],
    /// Unit spin axis and acceleration at mean radius (m/s²).
    pub spin_gravity: [f32; 4],
    /// Integrated wind displacement (xyz, m) and surface relief range (w, m).
    pub cloud_drift: [f32; 4],
    /// Regional column axis and ratio of mean radius to width.
    pub region_u: [f32; 4],
    /// Regional row axis and signed elevation range (m), zero when absent.
    pub region_v: [f32; 4],
}

impl AtmosphereGpu {
    // Spectral irradiance normal to the solar beam, before surface projection.
    // Use the same density profiles as the transmittance LUT. Only one ray is
    // needed per frame, so scene passes need neither a texture read nor a
    // separate atmospheric integration at each visible point.
    pub(crate) fn sunlight(&self, elevation: f32) -> [f32; 3] {
        const INTERVALS: u8 = 24;
        let [red, green, blue, altitude] = self.solar_irradiance_alt;
        let sun = [red, green, blue];
        let ground = self.planet_center_radius[3];
        let radius = ground + altitude;
        let [top, rayleigh_h, mie_h, _] = self.atmo_radii_scales;
        let horizon = -(ground / radius)
            .mul_add(-(ground / radius), 1.0)
            .max(0.0)
            .sqrt();
        // The solar disc takes two angular radii to clear the limb.
        let arc = crate::restir::SUN_ANGULAR_RADIUS_RAD;
        let visible = (0.5 + (elevation - horizon) / (2.0 * arc)).clamp(0.0, 1.0);
        if visible <= 0.0 {
            return [0.0; 3];
        }
        if self.rayleigh_scattering[3] == 0.0 {
            return sun.map(|channel| visible * channel);
        }

        let projected = radius * elevation;
        let disc = projected.mul_add(projected, (top - radius) * (top + radius));
        if disc <= 0.0 {
            return sun.map(|channel| visible * channel);
        }
        let half_chord = disc.sqrt();
        let start = (-projected - half_chord).max(0.0);
        let end = (-projected + half_chord).max(0.0);
        // Quadratic spacing resolves the thin aerosol layer near the ground.
        // Split a grazing chord at closest approach to sample both halves.
        let tangent = (-projected).clamp(start, end);
        let mut column = [0.0_f32; 3];
        for extent in [start - tangent, end - tangent] {
            if extent == 0.0 {
                continue;
            }
            let mut previous = tangent;
            for step in 1..=INTERVALS {
                let u = f32::from(step) / f32::from(INTERVALS);
                let edge = extent.mul_add(u * u, tangent);
                let ds = (edge - previous).abs();
                let distance = f32::midpoint(previous, edge);
                let r = distance
                    .mul_add(2.0f32.mul_add(projected, distance), radius * radius)
                    .max(0.0)
                    .sqrt();
                let height = (r - ground).max(0.0);
                let ozone = (1.0 - (height / (top - ground) - 0.4).abs() / 0.25).max(0.0);
                column[0] = ds.mul_add((-height / rayleigh_h).exp(), column[0]);
                column[1] = ds.mul_add((-height / mie_h).exp(), column[1]);
                column[2] = ds.mul_add(ozone, column[2]);
                previous = edge;
            }
        }
        std::array::from_fn(|i| {
            let optical_depth = self.rayleigh_scattering[i].mul_add(
                column[0],
                self.mie_scattering_extinction[3]
                    .mul_add(column[1], self.ozone_absorption_ground[i] * column[2]),
            );
            visible * sun[i] * (-optical_depth).exp()
        })
    }

    // Relative single-scattered sky energy for the analytical secondary-ray
    // dome. The full view still integrates the Bruneton LUTs. No atmosphere
    // means no diffuse sky illumination on a body in vacuum.
    pub(crate) fn sky_filter(&self) -> [f32; 3] {
        let [_, rayleigh_h, mie_h, _] = self.atmo_radii_scales;
        let altitude = self.solar_irradiance_alt[3];
        let rayleigh = rayleigh_h * (-altitude / rayleigh_h).exp();
        let mie = mie_h * (-altitude / mie_h).exp();
        std::array::from_fn(|i| {
            let tau = self.rayleigh_scattering[i]
                .mul_add(rayleigh, self.mie_scattering_extinction[i] * mie);
            let reference = EARTH_REFERENCE_SCALE_HEIGHT_M * EARTH_RAYLEIGH_BETA_M1[i];
            let energy = self.solar_irradiance_alt[i] / STELLAR_IRRADIANCE[i];
            energy * (-tau).exp_m1() / (-reference).exp_m1()
        })
    }
}

/// CPU weather field cell uploaded to the volumetric cloud pass.
/// Mirrors `cosmos-simulate` cloud-water snapshots without feeding GPU back to CPU.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct WeatherTexel {
    /// Cloud coverage `[0..=255]`.
    pub coverage: u8,
    /// Liquid-water-path density `[0..=255]`.
    pub water_density: u8,
    /// Cloud height / type (`0` stratus, `128` cumulus, `255` cumulonimbus).
    pub cloud_type: u8,
    /// Precipitation / storm darkening `[0..=255]`.
    pub precipitation: u8,
}

impl WeatherTexel {
    /// Cloud-free weather cell (`coverage = 0`, `water_density = 0`).
    #[must_use]
    pub const fn clear() -> Self {
        Self {
            coverage: 0,
            water_density: 0,
            cloud_type: 128,
            precipitation: 0,
        }
    }

    /// Cumulus weather cell with normalized `coverage` and `water_density` in `[0, 1]`.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "values are clamped to [0.0, 1.0] before scaling to u8 [0, 255]"
    )]
    pub const fn cumulus(coverage: f32, water_density: f32) -> Self {
        Self {
            coverage: (coverage.clamp(0.0, 1.0) * 255.0) as u8,
            water_density: (water_density.clamp(0.0, 1.0) * 255.0) as u8,
            cloud_type: 180,
            precipitation: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct StarfieldParamsGpu {
    face_size: u32,
    seed: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Owns all GPU resources for Bruneton LUTs, 160x90x64 temporal froxels,
/// deterministic 1024² starfield cubemap, 3D volumetric cloud noise, and the
/// CPU-driven 2D weather map.
#[derive(Debug)]
pub struct AtmosphereSystem {
    config: PlanetAtmosphereConfig,
    lut_dirty: bool,
    static_generated: bool,
    froxel_index: usize,
    starfield_seed: u32,

    params_buffer: wgpu::Buffer,
    transmittance_lut: wgpu::Texture,
    transmittance_view: wgpu::TextureView,
    multiscatter_lut: wgpu::Texture,
    multiscatter_view: wgpu::TextureView,

    froxels: [wgpu::Texture; 2],
    froxel_views: [wgpu::TextureView; 2],
    transmission_view: wgpu::TextureView,

    starfield_cube: wgpu::Texture,
    starfield_view: wgpu::TextureView,
    starfield_staging: wgpu::Buffer,
    starfield_params: wgpu::Buffer,

    _cloud_base_noise: wgpu::Texture,
    cloud_base_view: wgpu::TextureView,
    _cloud_detail_noise: wgpu::Texture,
    cloud_detail_view: wgpu::TextureView,

    surface_cube: wgpu::Texture,
    surface_view: wgpu::TextureView,
    climate_cube: wgpu::Texture,
    pub(crate) climate_view: wgpu::TextureView,
    relief_m: f32,
    region: wgpu::Texture,
    region_view: wgpu::TextureView,
    region_axes: [[f32; 4]; 2],
    weather_map: wgpu::Texture,
    weather_view: wgpu::TextureView,
    cloud_light_view: wgpu::TextureView,
    weather_size: (u32, u32),
    peak_cloud_coverage: f32,
    cloud_drift_m: [f32; 3],

    linear_clamp_sampler: wgpu::Sampler,
    linear_repeat_sampler: wgpu::Sampler,

    transmittance_pipeline: wgpu::ComputePipeline,
    transmittance_bgl: wgpu::BindGroupLayout,
    multiscatter_pipeline: wgpu::ComputePipeline,
    multiscatter_bgl: wgpu::BindGroupLayout,

    froxel_pipeline: wgpu::ComputePipeline,
    froxel_bgl: wgpu::BindGroupLayout,

    starfield_pipeline: wgpu::ComputePipeline,
    starfield_bgl: wgpu::BindGroupLayout,

    cloud_base_pipeline: wgpu::ComputePipeline,
    cloud_detail_pipeline: wgpu::ComputePipeline,
    cloud_noise_bgl: wgpu::BindGroupLayout,
}

impl AtmosphereSystem {
    /// Allocate Bruneton LUT textures, ping-pong temporal froxel volumes,
    /// deterministic starfield cubemap, 3D cloud noise volumes, and compute
    /// pipelines for planetary atmosphere and volumetric cloud rendering.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "explicit GPU texture, sampler, bind-group layout, and compute pipeline creation"
    )]
    pub fn new(device: &wgpu::Device) -> Self {
        let config = PlanetAtmosphereConfig::default();
        let initial_gpu = config.to_gpu([0, 0, 0], [0.5, 1.62, 0.5]);
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("atmosphere params"),
            contents: bytemuck::bytes_of(&initial_gpu),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let make_lut = |label: &str, w: u32, h: u32| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (transmittance_lut, transmittance_view) = make_lut(
            "atmosphere transmittance lut 256x64",
            TRANSMITTANCE_LUT_WIDTH,
            TRANSMITTANCE_LUT_HEIGHT,
        );
        let (multiscatter_lut, multiscatter_view) = make_lut(
            "atmosphere multiscatter lut 32x32",
            MULTISCATTER_LUT_SIZE,
            MULTISCATTER_LUT_SIZE,
        );

        let (_, cloud_light_view) = make_lut("cloud light", CLOUD_LIGHT_SIZE, CLOUD_LIGHT_SIZE);

        let make_froxel = |label: &str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: FROXEL_WIDTH,
                    height: FROXEL_HEIGHT,
                    depth_or_array_layers: FROXEL_DEPTH,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (froxel_even, froxel_even_view) = make_froxel("aerial froxels a 160x90x64");
        let (froxel_odd, froxel_odd_view) = make_froxel("aerial froxels b 160x90x64");
        let (_, transmission_view) = make_froxel("aerial RGB transmission");

        let starfield_cube = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("starfield cubemap 1024x1024x6 r11g11b10f"),
            size: wgpu::Extent3d {
                width: STARFIELD_FACE_SIZE,
                height: STARFIELD_FACE_SIZE,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg11b10Ufloat,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let starfield_view = starfield_cube.create_view(&wgpu::TextureViewDescriptor {
            label: Some("starfield cube view"),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let starfield_bytes =
            u64::from(STARFIELD_FACE_SIZE) * u64::from(STARFIELD_FACE_SIZE) * 6 * 4;
        let starfield_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("starfield gen staging"),
            size: starfield_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let starfield_seed = DEFAULT_STARFIELD_SEED;
        let starfield_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("starfield params"),
            contents: bytemuck::bytes_of(&StarfieldParamsGpu {
                face_size: STARFIELD_FACE_SIZE,
                seed: starfield_seed,
                _pad0: 0,
                _pad1: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let make_noise_3d = |label: &str, size: u32| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: size,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (cloud_base_noise, cloud_base_view) =
            make_noise_3d("cloud base noise 128^3", CLOUD_BASE_NOISE_SIZE);
        let (cloud_detail_noise, cloud_detail_view) =
            make_noise_3d("cloud detail noise 32^3", CLOUD_DETAIL_NOISE_SIZE);

        let (climate_cube, climate_view) = surface_cube(
            device,
            SURFACE_FACE_SIZE,
            wgpu::TextureFormat::R8Unorm,
            "grass senescence",
        );
        let (surface_cube, surface_view) = surface_cube(
            device,
            SURFACE_FACE_SIZE,
            wgpu::TextureFormat::Rgba8Unorm,
            "planet albedo and relief",
        );
        let edge = PlanetSurfaceRegion::EDGE;
        let (region, region_view) = region_texture(device, edge);
        let (weather_map, weather_view) = create_map_texture(
            device,
            "cloud weather map 2d",
            DEFAULT_WEATHER_MAP_SIZE,
            DEFAULT_WEATHER_MAP_SIZE,
            wgpu::TextureFormat::Rgba8Unorm,
        );

        let linear_clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atmo linear clamp sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let linear_repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atmo linear repeat sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let lut_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("atmosphere_lut.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(resolve_includes(
                sources::ATMOSPHERE_LUT_WGSL,
            ))),
        });
        let transmittance_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("atmosphere transmittance bgl"),
            entries: &[
                uniform_entry(0),
                storage_2d_entry(3, wgpu::TextureFormat::Rgba16Float),
                uniform_entry(5),
            ],
        });
        let transmittance_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("atmosphere transmittance pl"),
            bind_group_layouts: &[&transmittance_bgl],
            push_constant_ranges: &[],
        });
        let transmittance_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("atmosphere transmittance lut"),
                layout: Some(&transmittance_pl),
                module: &lut_shader,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let multiscatter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("atmosphere multiscatter bgl"),
            entries: &[
                uniform_entry(0),
                tex_2d_filterable_entry(1),
                sampler_entry(2),
                storage_2d_entry(4, wgpu::TextureFormat::Rgba16Float),
                uniform_entry(5),
            ],
        });
        let multiscatter_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("atmosphere multiscatter pl"),
            bind_group_layouts: &[&multiscatter_bgl],
            push_constant_ranges: &[],
        });
        let multiscatter_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("atmosphere multiscatter lut"),
                layout: Some(&multiscatter_pl),
                module: &lut_shader,
                entry_point: Some("multiscatter_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        let froxel_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("aerial_perspective.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(resolve_includes(
                sources::AERIAL_PERSPECTIVE_WGSL,
            ))),
        });
        let froxel_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aerial froxel bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                tex_2d_filterable_entry(2),
                tex_2d_filterable_entry(3),
                tex_3d_filterable_entry(4),
                sampler_entry(5),
                storage_3d_entry(6, wgpu::TextureFormat::Rgba16Float),
                storage_3d_entry(7, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let froxel_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aerial froxel pl"),
            bind_group_layouts: &[&froxel_bgl],
            push_constant_ranges: &[],
        });
        let froxel_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("aerial froxel"),
            layout: Some(&froxel_pl),
            module: &froxel_shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let starfield_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("starfield_gen.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(resolve_includes(
                sources::STARFIELD_GEN_WGSL,
            ))),
        });
        let starfield_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("starfield gen bgl"),
            entries: &[
                uniform_entry(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let starfield_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("starfield gen pl"),
            bind_group_layouts: &[&starfield_bgl],
            push_constant_ranges: &[],
        });
        let starfield_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("starfield gen"),
            layout: Some(&starfield_pl),
            module: &starfield_shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let cloud_noise_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cloud_noise_gen.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(resolve_includes(
                sources::CLOUD_NOISE_GEN_WGSL,
            ))),
        });
        let cloud_noise_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud noise gen bgl"),
            entries: &[
                storage_3d_entry(0, wgpu::TextureFormat::Rgba8Unorm),
                storage_3d_entry(1, wgpu::TextureFormat::Rgba8Unorm),
            ],
        });
        let cloud_noise_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cloud noise gen pl"),
            bind_group_layouts: &[&cloud_noise_bgl],
            push_constant_ranges: &[],
        });
        let cloud_base_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cloud base noise gen"),
                layout: Some(&cloud_noise_pl),
                module: &cloud_noise_shader,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let cloud_detail_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cloud detail noise gen"),
                layout: Some(&cloud_noise_pl),
                module: &cloud_noise_shader,
                entry_point: Some("detail_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        Self {
            config,
            lut_dirty: true,
            static_generated: false,
            froxel_index: 0,
            starfield_seed,
            params_buffer,
            transmittance_lut,
            transmittance_view,
            multiscatter_lut,
            multiscatter_view,
            froxels: [froxel_even, froxel_odd],
            froxel_views: [froxel_even_view, froxel_odd_view],
            transmission_view,
            starfield_cube,
            starfield_view,
            starfield_staging,
            starfield_params,
            _cloud_base_noise: cloud_base_noise,
            cloud_base_view,
            _cloud_detail_noise: cloud_detail_noise,
            cloud_detail_view,
            surface_cube,
            surface_view,
            climate_cube,
            climate_view,
            relief_m: 0.0,
            region,
            region_view,
            region_axes: [[0.0; 4]; 2],
            weather_map,
            weather_view,
            cloud_light_view,
            weather_size: (DEFAULT_WEATHER_MAP_SIZE, DEFAULT_WEATHER_MAP_SIZE),
            peak_cloud_coverage: 0.0,
            cloud_drift_m: [0.0; 3],
            linear_clamp_sampler,
            linear_repeat_sampler,
            transmittance_pipeline,
            transmittance_bgl,
            multiscatter_pipeline,
            multiscatter_bgl,
            froxel_pipeline,
            froxel_bgl,
            starfield_pipeline,
            starfield_bgl,
            cloud_base_pipeline,
            cloud_detail_pipeline,
            cloud_noise_bgl,
        }
    }

    /// Current planetary atmosphere configuration.
    #[must_use]
    pub const fn config(&self) -> PlanetAtmosphereConfig {
        self.config
    }

    /// Update the active planetary atmosphere configuration. Marks the
    /// transmittance and multi-scattering LUTs dirty if physical parameters changed.
    pub fn set_config(&mut self, config: PlanetAtmosphereConfig) {
        if self.config.planet_center_m != config.planet_center_m
            || self.config.planet_radius_m.to_bits() != config.planet_radius_m.to_bits()
        {
            self.relief_m = 0.0;
            self.region_axes = [[0.0; 4]; 2];
            self.cloud_drift_m = [0.0; 3];
        }
        if !self.config.lut_parameters_equal(&config) {
            self.lut_dirty = true;
        }
        self.config = config;
    }

    pub(crate) fn upload_surface(&mut self, queue: &wgpu::Queue, surface: &PlanetSurfaceMap) {
        self.relief_m = surface.relief_m;
        surface.upload(queue, &self.surface_cube, &self.climate_cube);
    }

    pub(crate) const fn has_surface_map(&self) -> bool {
        self.relief_m > 0.0
    }

    pub(crate) fn upload_region(&mut self, queue: &wgpu::Queue, region: &PlanetSurfaceRegion) {
        let [[ux, uy, uz], [vx, vy, vz]] = region.axes;
        self.region_axes = [
            [
                ux,
                uy,
                uz,
                self.config.planet_radius_m / PlanetSurfaceRegion::WIDTH_M,
            ],
            [vx, vy, vz, region.relief_m],
        ];
        queue.write_texture(
            self.region.as_image_copy(),
            bytemuck::cast_slice(&region.columns),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(PlanetSurfaceRegion::EDGE * 16),
                rows_per_image: None,
            },
            self.region.size(),
        );
    }

    pub(crate) const fn region_view(&self) -> &wgpu::TextureView {
        &self.region_view
    }

    pub(crate) const fn surface_view(&self) -> &wgpu::TextureView {
        &self.surface_view
    }

    /// Change the deterministic starfield catalogue seed and trigger regeneration
    /// on the next frame.
    pub fn set_starfield_seed(&mut self, queue: &wgpu::Queue, seed: u32) {
        if self.starfield_seed != seed {
            self.starfield_seed = seed;
            queue.write_buffer(
                &self.starfield_params,
                0,
                bytemuck::bytes_of(&StarfieldParamsGpu {
                    face_size: STARFIELD_FACE_SIZE,
                    seed,
                    _pad0: 0,
                    _pad1: 0,
                }),
            );
            self.static_generated = false;
        }
    }

    pub(crate) fn advect_clouds(&mut self, elapsed_s: f32) {
        for (drift, speed) in self
            .cloud_drift_m
            .iter_mut()
            .zip(self.config.wind_velocity_m_s)
        {
            *drift = speed.mul_add(elapsed_s, *drift);
        }
    }

    /// Upload a CPU-authoritative weather cloud-water field (from `cosmos-simulate`).
    ///
    /// # Panics
    ///
    /// Panics if `texels.len()` does not equal `width.max(1) * height.max(1)`.
    pub fn upload_weather_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        texels: &[WeatherTexel],
    ) {
        let width = width.max(1);
        let height = height.max(1);
        assert_eq!(
            texels.len(),
            (width * height) as usize,
            "weather map texel count must match width * height"
        );
        // Bilinear sampling cannot exceed the largest uploaded column.
        let peak = texels
            .iter()
            .map(|cell| cell.coverage)
            .max()
            .expect("nonempty weather map");
        self.peak_cloud_coverage = f32::from(peak) / f32::from(u8::MAX);
        if self.weather_size != (width, height) {
            let (tex, view) = create_map_texture(
                device,
                "cloud weather map 2d",
                width,
                height,
                wgpu::TextureFormat::Rgba8Unorm,
            );
            self.weather_map = tex;
            self.weather_view = view;
            self.weather_size = (width, height);
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.weather_map,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }

    pub(crate) const fn cloud_light_view(&self) -> &wgpu::TextureView {
        &self.cloud_light_view
    }

    pub(crate) fn has_clouds(&self) -> bool {
        self.config.cloud_density_scale > 0.0
            && self.peak_cloud_coverage + self.config.cloud_coverage_bias > 0.0
    }

    /// Update camera-relative atmosphere uniforms for the current frame.
    ///
    /// When `use_default_planet_frame` is true (the caller has not explicitly
    /// configured a `PlanetAtmosphereConfig`), cameras located near the
    /// starter planet shell (`radius ~ 5000 m` centered at `[0, 0, 0]` in
    /// `assets/planets.toml`) automatically anchor the planet center at
    /// `[0, 0, 0]`, while small synthetic scenes near the world origin keep
    /// sea level at `y = 0` (`center = [0, -5000, 0]`).
    #[expect(
        clippy::cast_precision_loss,
        reason = "distance check from world origin only determines starter-planet shell vs local scene"
    )]
    pub fn write_frame_params(
        &self,
        queue: &wgpu::Queue,
        camera_origin_m: [i32; 3],
        camera_offset_m: [f32; 3],
        use_default_planet_frame: bool,
    ) {
        let mut cfg = self.config;
        if use_default_planet_frame {
            let cx = camera_origin_m[0] as f32 + camera_offset_m[0];
            let cy = camera_origin_m[1] as f32 + camera_offset_m[1];
            let cz = camera_origin_m[2] as f32 + camera_offset_m[2];
            let dist_from_origin = cx.mul_add(cx, cy.mul_add(cy, cz * cz)).sqrt();
            if dist_from_origin > cfg.planet_radius_m * 0.5 {
                cfg.planet_center_m = [0, 0, 0];
            }
        }
        let mut gpu = cfg.to_gpu(camera_origin_m, camera_offset_m);
        if !self.has_clouds() {
            gpu.cloud_shell[3] = 0.0;
        }
        gpu.cloud_drift[..3].copy_from_slice(&self.cloud_drift_m);
        gpu.cloud_drift[3] = self.relief_m;
        [gpu.region_u, gpu.region_v] = self.region_axes;
        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&gpu));
    }

    /// Encode one-shot starfield & cloud-noise generation, on-demand Bruneton
    /// transmittance + multi-scattering LUT precomputation, and the temporal
    /// 160x90x64 froxel aerial-perspective update.
    pub fn encode_prepare(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        overlay_params: &wgpu::Buffer,
    ) {
        self.encode_prepare_cadenced(device, encoder, overlay_params, true);
    }

    /// Like [`Self::encode_prepare`], updating the 160x90x64 aerial-perspective
    /// froxel volume when `update_froxels` is true or LUTs were regenerated
    /// (Spec 05 reduced-frequency froxel cadence).
    pub fn encode_prepare_cadenced(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        overlay_params: &wgpu::Buffer,
        update_froxels: bool,
    ) {
        if !self.static_generated {
            self.encode_static_generators(device, encoder);
            self.static_generated = true;
        }
        let lut_rebuilt = self.lut_dirty;
        if self.lut_dirty {
            self.encode_lut_precompute(device, encoder, overlay_params);
            self.lut_dirty = false;
        }
        if update_froxels || lut_rebuilt {
            self.encode_froxel_update(device, encoder, overlay_params);
        }
    }

    fn encode_static_generators(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        // 1. Seeded 1024x1024x6 r11g11b10float starfield cubemap.
        let star_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("starfield gen bg"),
            layout: &self.starfield_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.starfield_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.starfield_staging.as_entire_binding(),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("starfield_gen"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.starfield_pipeline);
            cpass.set_bind_group(0, &star_bg, &[]);
            cpass.dispatch_workgroups(
                STARFIELD_FACE_SIZE.div_ceil(8),
                STARFIELD_FACE_SIZE.div_ceil(8),
                6,
            );
        }
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.starfield_staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(STARFIELD_FACE_SIZE * 4),
                    rows_per_image: Some(STARFIELD_FACE_SIZE),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.starfield_cube,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: STARFIELD_FACE_SIZE,
                height: STARFIELD_FACE_SIZE,
                depth_or_array_layers: 6,
            },
        );

        // 2. Tileable 128^3 base + 32^3 detail volumetric cloud noise.
        let noise_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloud noise gen bg"),
            layout: &self.cloud_noise_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.cloud_base_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.cloud_detail_view),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cloud_noise_base_gen"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.cloud_base_pipeline);
            cpass.set_bind_group(0, &noise_bg, &[]);
            let g = CLOUD_BASE_NOISE_SIZE.div_ceil(4);
            cpass.dispatch_workgroups(g, g, g);
        }
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cloud_noise_detail_gen"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.cloud_detail_pipeline);
            cpass.set_bind_group(0, &noise_bg, &[]);
            let g = CLOUD_DETAIL_NOISE_SIZE.div_ceil(4);
            cpass.dispatch_workgroups(g, g, g);
        }
    }

    fn encode_lut_precompute(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        overlay_params: &wgpu::Buffer,
    ) {
        // Pass 1: 256x64 transmittance LUT.
        let trans_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("atmosphere transmittance bg"),
            layout: &self.transmittance_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.transmittance_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: overlay_params.as_entire_binding(),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmosphere_transmittance_lut"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.transmittance_pipeline);
            cpass.set_bind_group(0, &trans_bg, &[]);
            cpass.dispatch_workgroups(
                TRANSMITTANCE_LUT_WIDTH.div_ceil(8),
                TRANSMITTANCE_LUT_HEIGHT.div_ceil(8),
                1,
            );
        }

        // Pass 2: 32x32 multi-scattering LUT reading the fresh transmittance LUT.
        let ms_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("atmosphere multiscatter bg"),
            layout: &self.multiscatter_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.transmittance_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.linear_clamp_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.multiscatter_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: overlay_params.as_entire_binding(),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmosphere_multiscatter_lut"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.multiscatter_pipeline);
            cpass.set_bind_group(0, &ms_bg, &[]);
            cpass.dispatch_workgroups(
                MULTISCATTER_LUT_SIZE.div_ceil(8),
                MULTISCATTER_LUT_SIZE.div_ceil(8),
                1,
            );
        }
    }

    fn encode_froxel_update(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        overlay_params: &wgpu::Buffer,
    ) {
        let prev_idx = self.froxel_index;
        let curr_idx = 1 - prev_idx;
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("aerial froxel bg"),
            layout: &self.froxel_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.transmittance_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.multiscatter_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.froxel_views[prev_idx]),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&self.linear_clamp_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&self.froxel_views[curr_idx]),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.transmission_view),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("aerial_perspective_froxels"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.froxel_pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(FROXEL_WIDTH.div_ceil(8), FROXEL_HEIGHT.div_ceil(8), 1);
        }
        self.froxel_index = curr_idx;
    }

    /// Returns `true` when the transmittance and multi-scattering LUTs have not
    /// yet been computed for the current [`PlanetAtmosphereConfig`].
    #[must_use]
    pub const fn is_lut_dirty(&self) -> bool {
        self.lut_dirty
    }

    /// GPU uniform buffer storing [`AtmosphereGpu`] for the active frame.
    #[must_use]
    pub const fn params_buffer(&self) -> &wgpu::Buffer {
        &self.params_buffer
    }

    /// 256×64 `Rgba16Float` Bruneton transmittance LUT texture.
    #[must_use]
    pub const fn transmittance_texture(&self) -> &wgpu::Texture {
        &self.transmittance_lut
    }

    /// Texture view for the 256×64 Bruneton transmittance LUT.
    #[must_use]
    pub const fn transmittance_view(&self) -> &wgpu::TextureView {
        &self.transmittance_view
    }

    /// 32×32 `Rgba16Float` Hillaire multi-scattering LUT texture.
    #[must_use]
    pub const fn multiscatter_texture(&self) -> &wgpu::Texture {
        &self.multiscatter_lut
    }

    /// Texture view for the 32×32 Hillaire multi-scattering LUT.
    #[must_use]
    pub const fn multiscatter_view(&self) -> &wgpu::TextureView {
        &self.multiscatter_view
    }

    pub(crate) const fn froxel_views(&self) -> &[wgpu::TextureView; 2] {
        &self.froxel_views
    }

    pub(crate) const fn transmission_view(&self) -> &wgpu::TextureView {
        &self.transmission_view
    }

    pub(crate) const fn froxel_index(&self) -> usize {
        self.froxel_index
    }

    /// Texture view for the current ping-pong 160×90×64 temporal froxel volume.
    #[must_use]
    pub const fn active_froxel_view(&self) -> &wgpu::TextureView {
        &self.froxel_views[self.froxel_index]
    }

    /// Texture for the current ping-pong 160×90×64 temporal froxel volume.
    #[must_use]
    pub const fn active_froxel_texture(&self) -> &wgpu::Texture {
        &self.froxels[self.froxel_index]
    }

    /// Cube texture view for the deterministic 1024² starfield cubemap.
    #[must_use]
    pub const fn starfield_view(&self) -> &wgpu::TextureView {
        &self.starfield_view
    }

    /// 3D texture view for the 128³ Perlin-Worley base cloud noise volume.
    #[must_use]
    pub const fn cloud_base_view(&self) -> &wgpu::TextureView {
        &self.cloud_base_view
    }

    /// 3D texture view for the 32³ Worley detail cloud noise volume.
    #[must_use]
    pub const fn cloud_detail_view(&self) -> &wgpu::TextureView {
        &self.cloud_detail_view
    }

    /// 2D texture view for the CPU-uploaded weather cloud-water map.
    #[must_use]
    pub const fn weather_view(&self) -> &wgpu::TextureView {
        &self.weather_view
    }

    /// Clamped bilinear/trilinear sampler for LUTs, froxels, and cubemaps.
    #[must_use]
    pub const fn linear_clamp_sampler(&self) -> &wgpu::Sampler {
        &self.linear_clamp_sampler
    }

    /// Repeating trilinear sampler for tileable 3D cloud noise and weather maps.
    #[must_use]
    pub const fn linear_repeat_sampler(&self) -> &wgpu::Sampler {
        &self.linear_repeat_sampler
    }
}

fn create_map_texture(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

const fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) const fn tex_2d_filterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

const fn tex_3d_filterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

pub(crate) const fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

const fn storage_2d_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

const fn storage_3d_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D3,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::{AtmosphereComposition, AtmosphereGpu, PlanetAtmosphereConfig, WeatherTexel};

    #[test]
    fn atmosphere_filters_the_direct_beam_and_the_indirect_sky() {
        let eye = [0, 0, 0];
        let atmosphere = PlanetAtmosphereConfig::earth_like();
        let air = atmosphere.to_gpu(eye, [0.0; 3]);
        let noon = air.sunlight(1.0);
        let low = air.sunlight(0.06);
        for i in 0..3 {
            assert!(low[i] < noon[i] && noon[i] < atmosphere.solar_irradiance[i]);
        }
        assert!(low[0] / low[2] > noon[0] / noon[2]);
        assert_eq!(air.sunlight(-0.1), [0.0; 3]);
        assert!(air.sky_filter().into_iter().all(|c| c > 0.0));
        let vacuum = PlanetAtmosphereConfig::airless();
        let space = vacuum.to_gpu(eye, [0.0; 3]);
        assert_eq!(space.sky_filter(), [0.0; 3]);
        assert_eq!(space.sunlight(0.05), vacuum.solar_irradiance);
        assert_eq!(space.sunlight(1.0), vacuum.solar_irradiance);
    }

    #[test]
    fn atmosphere_gpu_layout_is_ten_wgsl_vectors() {
        assert_eq!(std::mem::size_of::<AtmosphereGpu>(), 192);
        assert_eq!(std::mem::align_of::<AtmosphereGpu>(), 4);
    }

    #[test]
    fn planet_compositions_produce_distinct_scattering_spectra() {
        let earth = PlanetAtmosphereConfig::earth_like().to_gpu([0, 0, 0], [0.0; 3]);
        let desert = PlanetAtmosphereConfig::desert().to_gpu([0, 0, 0], [0.0; 3]);
        let frozen = PlanetAtmosphereConfig::frozen().to_gpu([0, 0, 0], [0.0; 3]);
        let volcanic = PlanetAtmosphereConfig::volcanic().to_gpu([0, 0, 0], [0.0; 3]);
        let airless = PlanetAtmosphereConfig::airless().to_gpu([0, 0, 0], [0.0; 3]);

        // Earth Rayleigh scatters blue much more strongly than red.
        assert!(earth.rayleigh_scattering[2] > earth.rayleigh_scattering[0] * 4.0);
        // Desert and Volcanic scatter red more strongly than blue.
        assert!(desert.rayleigh_scattering[0] > desert.rayleigh_scattering[2] * 2.0);
        assert!(volcanic.rayleigh_scattering[0] > volcanic.rayleigh_scattering[2] * 4.0);
        // Frozen has strong red methane absorption relative to blue.
        assert!(frozen.ozone_absorption_ground[0] > frozen.ozone_absorption_ground[2] * 10.0);
        // Airless has zero atmospheric scattering and flag 0.
        assert_eq!(airless.wind_and_flags[3], 0.0);
        assert_eq!(airless.rayleigh_scattering, [0.0; 4]);
        assert_ne!(earth.rayleigh_scattering, frozen.rayleigh_scattering);
    }

    #[test]
    fn lut_dirty_ignores_wind_and_camera_but_detects_planet_change() {
        let mut a = PlanetAtmosphereConfig::earth_like();
        let mut b = a;
        b.wind_velocity_m_s = [20.0, 0.0, -5.0];
        assert!(a.lut_parameters_equal(&b));

        a.composition = AtmosphereComposition::Desert;
        assert!(!a.lut_parameters_equal(&b));
    }

    #[test]
    fn weather_texel_is_rgba8_packed() {
        assert_eq!(std::mem::size_of::<WeatherTexel>(), 4);
        let c = WeatherTexel::cumulus(0.8, 0.6);
        assert!(c.coverage >= 200);
        assert!(c.water_density >= 150);
    }
}
