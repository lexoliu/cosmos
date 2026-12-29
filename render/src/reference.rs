//! Built-in `REFERENCE_MODE` compute path tracer, `AgX` lossless PNG export,
//! and linear-HDR golden comparison harness.
//!
//! Shares the real-time S64 traversal (`common/scene.wgsl`), material palette
//! (`common/material.wgsl`), Cook-Torrance GGX BRDF (`common/brdf.wgsl`),
//! camera basis (`common/camera.wgsl`), and sky/aerial perspective
//! (`common/sky.wgsl`). Bypasses temporal reprojection, half-resolution
//! GI/reflections, spatial denoising, DRS/upscaling, bloom, and eye adaptation
//! to produce unbiased pre-tonemap linear-HDR ground truth.

use std::borrow::Cow;
use std::path::{Path, PathBuf};

use bytemuck::{Pod, Zeroable, cast_slice};
use wgpu::util::DeviceExt as _;

use crate::dynamic_bodies::{DynamicBodyGpu, DynamicBvhNodeGpu};
use crate::impostor::PlanetImpostorGpu;
use crate::material_gpu::MaterialGpu;
use crate::present::{ComputePresenter, DEFAULT_CAMERA_FOV_DEGREES, Params, PresentedRgbFrame};
use crate::shader::resolved_reference_source;

/// Default bounce depth for unbiased multi-bounce reference transport (spec 05).
pub const DEFAULT_REFERENCE_MAX_BOUNCES: u32 = 8;

/// Default sample count for offline reference screenshots (spec 05).
pub const DEFAULT_REFERENCE_SPP: u32 = 256;

/// Default temporal warmup frame count before real-time linear-HDR capture (spec 10).
pub const DEFAULT_WARMUP_FRAMES: u32 = 32;

/// Configuration for the built-in `REFERENCE_MODE` compute path tracer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceConfig {
    /// Output width in pixels (rendered natively without DRS or upscaling).
    pub width: u32,
    /// Output height in pixels (rendered natively without DRS or upscaling).
    pub height: u32,
    /// Total samples per pixel accumulated into the linear-HDR buffer.
    pub spp: u32,
    /// Maximum indirect bounce depth (`0` = direct + emission only).
    pub max_bounces: u32,
    /// Maximum samples per pixel in a dispatch, subject to the total path budget.
    pub samples_per_dispatch: u32,
    /// Deterministic RNG seed.
    pub seed: u32,
    /// Apply aerial perspective extinction + in-scatter on primary hits to match
    /// the real-time `atmosphere.wgsl` output space.
    pub enable_aerial_perspective: bool,
    /// Linear exposure multiplier used when exporting an `AgX`-tonemapped PNG.
    pub exposure: f32,
}

impl Default for ReferenceConfig {
    fn default() -> Self {
        Self {
            width: 640,
            height: 360,
            spp: DEFAULT_REFERENCE_SPP,
            max_bounces: DEFAULT_REFERENCE_MAX_BOUNCES,
            samples_per_dispatch: 8,
            seed: 0,
            enable_aerial_perspective: true,
            exposure: 1.0,
        }
    }
}

impl ReferenceConfig {
    /// Override output resolution.
    #[must_use]
    pub const fn with_resolution(mut self, width: u32, height: u32) -> Self {
        self.width = width;
        self.height = height;
        self
    }

    /// Override total samples per pixel.
    #[must_use]
    pub const fn with_spp(mut self, spp: u32) -> Self {
        self.spp = spp;
        self
    }

    /// Override maximum indirect bounce depth.
    #[must_use]
    pub const fn with_max_bounces(mut self, max_bounces: u32) -> Self {
        self.max_bounces = max_bounces;
        self
    }
}

/// World-space right and forward vectors for a local yaw and pitch.
/// The frame is a unit quaternion in XYZW order.
#[must_use]
pub fn camera_axes(frame: [f32; 4], yaw: f32, pitch: f32) -> ([f32; 3], [f32; 3]) {
    use crate::dynamic_bodies::quat_rotate;
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    (
        quat_rotate(frame, [cy, 0.0, sy]),
        quat_rotate(frame, [sy * cp, sp, -cy * cp]),
    )
}

/// Camera and lighting parameters consumed by [`ReferenceRenderer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceCamera {
    /// Integer voxel origin of the camera.
    pub origin: [i32; 3],
    /// Sub-voxel eye offset from `origin`, in metres.
    pub offset: [f32; 3],
    /// Local camera frame in world coordinates, as an XYZW unit quaternion.
    pub frame: [f32; 4],
    /// Horizontal look yaw, in radians.
    pub yaw_radians: f32,
    /// Vertical look pitch, in radians.
    pub pitch_radians: f32,
    /// Vertical field of view, in degrees.
    pub fov_degrees: f32,
    /// Sun direction vector (normalised in shader).
    pub sun_direction: [f32; 3],
}

impl Default for ReferenceCamera {
    fn default() -> Self {
        Self {
            origin: [0, 0, 0],
            offset: [0.5, 1.62, 0.5],
            frame: [0.0, 0.0, 0.0, 1.0],
            yaw_radians: 0.0,
            pitch_radians: 0.0,
            fov_degrees: DEFAULT_CAMERA_FOV_DEGREES,
            sun_direction: [0.45, 0.80, 0.35],
        }
    }
}

/// Pre-tonemap linear-HDR `f32` RGB radiance image.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearHdrImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Row-major linear-HDR RGB radiance pixels (`width * height` entries).
    pub pixels: Vec<[f32; 3]>,
}

/// A path-traced frame and its display settings at capture time.
/// Only apply the exposure when exporting the image for display.
#[derive(Debug)]
pub struct ReferenceScreenshot {
    /// Scene-linear radiance before eye adaptation or display mapping.
    pub image: LinearHdrImage,
    /// Product of the export multiplier, manual exposure and pupil response.
    pub exposure: f32,
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "input is clamped to [0.0, 1.0] before multiplying by 255.0"
)]
fn unit_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "pixel counts fit cleanly in f64 mantissa and image metrics are f32"
)]
fn mean_f32(sum: f64, count: usize) -> f32 {
    (sum / count as f64) as f32
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "pixel counts fit cleanly in f64 mantissa and RMSE metrics are f32"
)]
fn rmse_f32(sq_sum: f64, count: usize) -> f32 {
    (sq_sum / count as f64).sqrt() as f32
}

impl LinearHdrImage {
    /// Construct a linear-HDR image, asserting buffer dimensions match.
    ///
    /// # Panics
    ///
    /// Panics if `pixels.len() != width * height`.
    #[must_use]
    pub fn new(width: u32, height: u32, pixels: Vec<[f32; 3]>) -> Self {
        assert_eq!(
            pixels.len(),
            (width as usize) * (height as usize),
            "LinearHdrImage pixel count mismatch"
        );
        Self {
            width,
            height,
            pixels,
        }
    }

    /// Read pixel `(x, y)` in row-major order.
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> [f32; 3] {
        self.pixels[(y as usize) * (self.width as usize) + (x as usize)]
    }

    /// True iff every channel of every pixel is finite and non-negative.
    #[must_use]
    pub fn all_finite(&self) -> bool {
        self.pixels
            .iter()
            .all(|px| px.iter().all(|c| c.is_finite() && *c >= 0.0))
    }

    /// Arithmetic mean Rec. 709 luminance across all pixels.
    #[must_use]
    pub fn mean_luminance(&self) -> f32 {
        if self.pixels.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.pixels.iter().map(|&px| f64::from(luminance(px))).sum();
        mean_f32(sum, self.pixels.len())
    }

    /// Maximum Rec. 709 luminance across all pixels.
    #[must_use]
    pub fn max_luminance(&self) -> f32 {
        self.pixels
            .iter()
            .map(|&px| luminance(px))
            .fold(0.0_f32, f32::max)
    }

    /// Apply `AgX` tone mapping (matching `assets/shaders/common/tonemap.wgsl`)
    /// at `exposure` and quantize to display-referred 8-bit RGB.
    #[must_use]
    pub fn to_agx_rgb8(&self, exposure: f32) -> PresentedRgbFrame {
        let mut rgb = Vec::with_capacity(self.pixels.len() * 3);
        let scale = exposure.max(0.0);
        for &px in &self.pixels {
            let exposed = [px[0] * scale, px[1] * scale, px[2] * scale];
            let ldr = agx_tonemap_rgb(exposed);
            rgb.push(unit_to_u8(ldr[0]));
            rgb.push(unit_to_u8(ldr[1]));
            rgb.push(unit_to_u8(ldr[2]));
        }
        PresentedRgbFrame {
            width: self.width,
            height: self.height,
            rgb,
        }
    }

    /// Encode this linear-HDR image as an `AgX`-tonemapped lossless 8-bit RGB PNG.
    #[must_use]
    pub fn encode_agx_png(&self, exposure: f32) -> Vec<u8> {
        let frame = self.to_agx_rgb8(exposure);
        encode_rgb8_png(frame.width, frame.height, &frame.rgb)
    }

    /// Write an `AgX`-tonemapped lossless PNG screenshot to `path`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if parent directories cannot be created or the PNG
    /// file cannot be written.
    pub fn write_agx_png(&self, path: impl AsRef<Path>, exposure: f32) -> std::io::Result<()> {
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, self.encode_agx_png(exposure))
    }
}

/// Rec. 709 linear luminance.
#[must_use]
pub fn luminance(rgb: [f32; 3]) -> f32 {
    0.2126_f32.mul_add(rgb[0], 0.7152_f32.mul_add(rgb[1], 0.0722 * rgb[2]))
}

/// CPU port of `agx_tonemap` in `assets/shaders/common/tonemap.wgsl`.
///
/// Transforms scene-referred linear radiance to display-referred `[0, 1]` RGB.
#[must_use]
pub fn agx_tonemap_rgb(color_in: [f32; 3]) -> [f32; 3] {
    const AGX_MIN_EV: f32 = -12.473_93;
    const AGX_MAX_EV: f32 = 4.026_069;

    fn agx_curve(x: f32) -> f32 {
        let x2 = x * x;
        let x4 = x2 * x2;
        15.5_f32.mul_add(
            x4 * x2,
            (-40.14_f32).mul_add(
                x4 * x,
                31.96_f32.mul_add(
                    x4,
                    (-6.868_f32).mul_add(
                        x2 * x,
                        0.4298_f32.mul_add(x2, 0.1191_f32.mul_add(x, -0.00232)),
                    ),
                ),
            ),
        )
    }

    // Column-major matrix product matching WGSL `AGX_INSET * color_in`.
    let inset = [
        0.842_479_06_f32.mul_add(
            color_in[0],
            0.078_433_6_f32.mul_add(color_in[1], 0.079_223_75 * color_in[2]),
        ),
        0.042_328_24_f32.mul_add(
            color_in[0],
            0.878_468_63_f32.mul_add(color_in[1], 0.079_166_13 * color_in[2]),
        ),
        0.042_375_65_f32.mul_add(
            color_in[0],
            0.078_433_6_f32.mul_add(color_in[1], 0.879_143 * color_in[2]),
        ),
    ];

    let mut curved = [0.0_f32; 3];
    for i in 0..3 {
        let log_v = inset[i].max(1e-10).log2().clamp(AGX_MIN_EV, AGX_MAX_EV);
        let norm = (log_v - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV);
        curved[i] = agx_curve(norm);
    }

    // Rows of the inverse of AGX_INSET, matching the column-major WGSL product.
    [
        1.196_879_f32
            .mul_add(
                curved[0],
                (-0.098_020_88_f32).mul_add(curved[1], -0.099_029_74 * curved[2]),
            )
            .clamp(0.0, 1.0),
        (-0.052_896_85_f32)
            .mul_add(
                curved[0],
                1.151_903_1_f32.mul_add(curved[1], -0.098_961_18 * curved[2]),
            )
            .clamp(0.0, 1.0),
        (-0.052_971_635_f32)
            .mul_add(
                curved[0],
                (-0.098_043_45_f32).mul_add(curved[1], 1.151_073_7 * curved[2]),
            )
            .clamp(0.0, 1.0),
    ]
}

fn png_crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn png_adler32(bytes: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut s1 = 1_u32;
    let mut s2 = 0_u32;
    for &byte in bytes {
        s1 = (s1 + u32::from(byte)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).expect("PNG chunk length overflowed u32");
    out.extend_from_slice(&len.to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let crc = png_crc32(&out[crc_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Encode raw 8-bit RGB pixels into a spec-compliant lossless PNG byte stream
/// using RFC 1950/1951 uncompressed zlib stored blocks.
///
/// # Panics
///
/// Panics if `rgb.len() != width * height * 3` or if the encoded chunk length
/// exceeds `u32::MAX`.
#[must_use]
pub fn encode_rgb8_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    const MAX_STORED_BLOCK: usize = 65_535;

    assert_eq!(
        rgb.len(),
        (width as usize) * (height as usize) * 3,
        "PNG RGB buffer size mismatch"
    );

    let row_bytes = (width as usize) * 3;
    let mut raw_scanlines = Vec::with_capacity((height as usize) * (1 + row_bytes));
    for y in 0..height as usize {
        raw_scanlines.push(0u8); // Filter type 0 (None)
        let start = y * row_bytes;
        raw_scanlines.extend_from_slice(&rgb[start..start + row_bytes]);
    }

    // Zlib stream: CMF=0x78 (deflate, 32K window), FLG=0x01 (check bits valid).
    let block_count = raw_scanlines.len().div_ceil(MAX_STORED_BLOCK).max(1);
    let mut zlib = Vec::with_capacity(2 + raw_scanlines.len() + block_count * 5 + 4);
    zlib.push(0x78);
    zlib.push(0x01);

    if raw_scanlines.is_empty() {
        zlib.push(0x01); // BFINAL=1, BTYPE=00 (stored)
        zlib.extend_from_slice(&0u16.to_le_bytes());
        zlib.extend_from_slice(&(!0u16).to_le_bytes());
    } else {
        let mut offset = 0;
        while offset < raw_scanlines.len() {
            let end = (offset + MAX_STORED_BLOCK).min(raw_scanlines.len());
            let is_final = end == raw_scanlines.len();
            let len = u16::try_from(end - offset).expect("stored block length fits u16");
            zlib.push(u8::from(is_final));
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&(!len).to_le_bytes());
            zlib.extend_from_slice(&raw_scanlines[offset..end]);
            offset = end;
        }
    }
    zlib.extend_from_slice(&png_adler32(&raw_scanlines).to_be_bytes());

    let mut png = Vec::with_capacity(64 + zlib.len());
    png.extend_from_slice(&PNG_SIGNATURE);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type: Truecolor RGB
    ihdr[10] = 0; // compression method
    ihdr[11] = 0; // filter method
    ihdr[12] = 0; // interlace method
    write_png_chunk(&mut png, *b"IHDR", &ihdr);
    write_png_chunk(&mut png, *b"IDAT", &zlib);
    write_png_chunk(&mut png, *b"IEND", &[]);
    png
}

/// Linear-HDR radiance error metrics comparing a real-time frame against the
/// path-traced reference ground truth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearHdrMetrics {
    /// Mean per-pixel relative L1 radiance difference `|rt - ref| / (|ref| + eps)`.
    pub relative_l1: f32,
    /// Root-mean-square error of `ln(1 + luminance)` across all pixels.
    pub log_luminance_rmse: f32,
    /// Relative root-mean-square error normalised by local reference luminance.
    pub relative_rmse: f32,
    /// 95th percentile of per-pixel relative L1 radiance error.
    pub p95_relative_error: f32,
    /// Maximum single-channel absolute difference.
    pub max_abs_diff: f32,
    /// Mean Rec. 709 luminance of the path-traced reference image.
    pub mean_reference_luminance: f32,
    /// Mean Rec. 709 luminance of the real-time image.
    pub mean_realtime_luminance: f32,
}

/// Tolerance bounds for [`SnapshotTest`] linear-HDR comparisons.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearHdrTolerance {
    /// Maximum permitted mean per-pixel relative L1 radiance error.
    pub max_relative_l1: f32,
    /// Maximum permitted log-luminance RMSE.
    pub max_log_luminance_rmse: f32,
    /// Maximum permitted 95th-percentile per-pixel relative L1 error.
    pub max_p95_relative_error: f32,
}

impl LinearHdrTolerance {
    /// Check whether every metric falls within tolerance.
    #[must_use]
    pub fn is_within(&self, metrics: &LinearHdrMetrics) -> bool {
        metrics.relative_l1.is_finite()
            && metrics.log_luminance_rmse.is_finite()
            && metrics.p95_relative_error.is_finite()
            && metrics.relative_l1 <= self.max_relative_l1
            && metrics.log_luminance_rmse <= self.max_log_luminance_rmse
            && metrics.p95_relative_error <= self.max_p95_relative_error
    }
}

/// Compute linear-HDR radiance error metrics between `reference` and `realtime`.
///
/// # Panics
///
/// Panics if `reference` and `realtime` have different dimensions.
#[must_use]
pub fn compare_linear_hdr(
    reference: &LinearHdrImage,
    realtime: &LinearHdrImage,
) -> LinearHdrMetrics {
    const REL_EPS: f32 = 0.1;

    assert_eq!(
        (reference.width, reference.height),
        (realtime.width, realtime.height),
        "linear-HDR comparison requires identical dimensions"
    );

    let count = reference.pixels.len();
    if count == 0 {
        return LinearHdrMetrics {
            relative_l1: 0.0,
            log_luminance_rmse: 0.0,
            relative_rmse: 0.0,
            p95_relative_error: 0.0,
            max_abs_diff: 0.0,
            mean_reference_luminance: 0.0,
            mean_realtime_luminance: 0.0,
        };
    }

    let mut rel_l1_sum = 0.0_f64;
    let mut log_lum_sq_sum = 0.0_f64;
    let mut rel_sq_sum = 0.0_f64;
    let mut max_abs_diff = 0.0_f32;
    let mut per_pixel_rel = Vec::with_capacity(count);

    for (&r, &t) in reference.pixels.iter().zip(realtime.pixels.iter()) {
        let dr = (t[0] - r[0]).abs();
        let dg = (t[1] - r[1]).abs();
        let db = (t[2] - r[2]).abs();
        max_abs_diff = max_abs_diff.max(dr).max(dg).max(db);

        let ref_sum = r[0].abs() + r[1].abs() + r[2].abs() + REL_EPS;
        let rel_l1 = (dr + dg + db) / ref_sum;
        rel_l1_sum += f64::from(rel_l1);
        per_pixel_rel.push(rel_l1);

        let lum_r = luminance(r).max(0.0);
        let lum_t = luminance(t).max(0.0);
        let d_log = lum_t.ln_1p() - lum_r.ln_1p();
        log_lum_sq_sum += f64::from(d_log * d_log);

        let denom = lum_r + REL_EPS;
        let mean_ch_sq = dr.mul_add(dr, dg.mul_add(dg, db * db)) / 3.0;
        rel_sq_sum += f64::from(mean_ch_sq / (denom * denom));
    }

    per_pixel_rel.sort_by(f32::total_cmp);
    let p95_idx = ((count - 1) * 95) / 100;

    LinearHdrMetrics {
        relative_l1: mean_f32(rel_l1_sum, count),
        log_luminance_rmse: rmse_f32(log_lum_sq_sum, count),
        relative_rmse: rmse_f32(rel_sq_sum, count),
        p95_relative_error: per_pixel_rel[p95_idx],
        max_abs_diff,
        mean_reference_luminance: reference.mean_luminance(),
        mean_realtime_luminance: realtime.mean_luminance(),
    }
}

/// Render a false-color diff heatmap PNG highlighting per-pixel linear-HDR error.
///
/// # Panics
///
/// Panics if `reference` and `realtime` have different dimensions.
#[must_use]
pub fn encode_diff_heatmap_png(reference: &LinearHdrImage, realtime: &LinearHdrImage) -> Vec<u8> {
    assert_eq!(
        (reference.width, reference.height),
        (realtime.width, realtime.height)
    );
    let mut rgb = Vec::with_capacity(reference.pixels.len() * 3);
    for (&r, &t) in reference.pixels.iter().zip(realtime.pixels.iter()) {
        let diff = (t[0] - r[0]).abs() + (t[1] - r[1]).abs() + (t[2] - r[2]).abs();
        let denom = r[0].abs() + r[1].abs() + r[2].abs() + 0.1;
        let err = (diff / denom).clamp(0.0, 1.0);
        let red = unit_to_u8(err);
        let green = unit_to_u8(((err - 0.5).abs().mul_add(-2.0, 1.0).max(0.0)) * (180.0 / 255.0));
        let blue = unit_to_u8((1.0 - err) * (64.0 / 255.0));
        rgb.extend_from_slice(&[red, green, blue]);
    }
    encode_rgb8_png(reference.width, reference.height, &rgb)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ReferenceParams {
    max_bounces: u32,
    sample_index: u32,
    samples_per_dispatch: u32,
    total_samples: u32,
    seed: u32,
    enable_aerial_perspective: u32,
    first_group: u32,
    groups_per_row: u32,
}

/// Borrowed atmospheric, weather and celestial textures bound to [`ReferenceRenderer`].
#[derive(Debug, Clone, Copy)]
pub struct ReferenceAtmosphereBuffers<'a> {
    /// Active [`crate::AtmosphereGpu`] uniform buffer (`@binding(5)`).
    pub params_buffer: &'a wgpu::Buffer,
    /// Precomputed 256×64 transmittance LUT view (`@binding(6)`).
    pub transmittance_view: &'a wgpu::TextureView,
    /// Precomputed 32×32 multi-scattering LUT view (`@binding(7)`).
    pub multiscatter_view: &'a wgpu::TextureView,
    /// Clamped bilinear sampler for the LUTs (`@binding(8)`).
    pub linear_sampler: &'a wgpu::Sampler,
    /// Distant planet albedo and relief in six WebGPU cube faces.
    pub surface_view: &'a wgpu::TextureView,
    /// Fraction of senescent grass at the same radial samples.
    pub climate_view: &'a wgpu::TextureView,
    /// Regional terrain, branch and leaf columns.
    pub region_view: &'a wgpu::TextureView,
    /// Seeded stellar radiance cube.
    pub stars: &'a wgpu::TextureView,
    /// Cloud water, type and precipitation from the simulation.
    pub weather: &'a wgpu::TextureView,
    /// Three-dimensional cloud shape and erosion volumes.
    pub cloud_base: &'a wgpu::TextureView,
    /// Fine-scale, tileable erosion noise.
    pub cloud_detail: &'a wgpu::TextureView,
    /// Periodic sampling for wind-advected cloud volumes.
    pub repeat_sampler: &'a wgpu::Sampler,
}

/// Borrowed GPU scene storage buffers traced by [`ReferenceRenderer::render_buffers`].
#[derive(Debug, Clone, Copy)]
pub struct ReferenceSceneBuffers<'a> {
    /// Packed S64 scene storage buffer (`@binding(1)`).
    pub scene_buffer: &'a wgpu::Buffer,
    /// Uploaded [`MaterialGpu`] palette storage buffer (`@binding(15)`).
    pub material_palette: &'a wgpu::Buffer,
    /// Optional distant [`PlanetImpostorGpu`] storage buffer (`@binding(4)`).
    pub planet_impostors: Option<&'a wgpu::Buffer>,
    /// Optional atmospheric and celestial resources (`@binding(5..=14, 19)`).
    pub atmosphere: Option<ReferenceAtmosphereBuffers<'a>>,
    /// Optional dynamic `VoxelBody` descriptor buffer (`@binding(16)`).
    pub dynamic_bodies: Option<&'a wgpu::Buffer>,
    /// Optional dynamic `VoxelBody` flat BVH buffer (`@binding(17)`).
    pub dynamic_bvh_nodes: Option<&'a wgpu::Buffer>,
    /// Optional dynamic `VoxelBody` S64 payload buffer (`@binding(18)`).
    pub dynamic_s64_words: Option<&'a wgpu::Buffer>,
}

/// Borrowed CPU-side scene slices uploaded and traced by
/// [`ReferenceRenderer::render_scene_words`].
#[derive(Debug, Clone, Copy)]
pub struct ReferenceSceneData<'a> {
    /// Hash-indexed packed S64 scene words.
    pub scene_words: &'a [u32],
    /// Material optical palette indexed by `MaterialId`.
    pub palette: &'a [MaterialGpu],
    /// Distant spherical planet impostors beyond the 4 km voxel horizon.
    pub impostors: &'a [PlanetImpostorGpu],
}

/// Built-in `REFERENCE_MODE` compute path tracer sharing the real-time scene,
/// S64 traversal, material palette, BRDF, and sky shaders.
#[derive(Debug)]
pub struct ReferenceRenderer {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    params_buffer: wgpu::Buffer,
    ref_params_buffer: wgpu::Buffer,
    empty_impostors: wgpu::Buffer,
    empty_atmo_params: wgpu::Buffer,
    empty_lut_view: wgpu::TextureView,
    empty_volume: wgpu::TextureView,
    empty_lut_sampler: wgpu::Sampler,
    empty_surface_view: wgpu::TextureView,
    empty_region_view: wgpu::TextureView,
    empty_dynamic_bodies: wgpu::Buffer,
    empty_dynamic_bvh: wgpu::Buffer,
    empty_dynamic_s64: wgpu::Buffer,
}

/// A reference frame is usable only when every pixel completed the requested paths.
#[derive(Debug, thiserror::Error)]
pub enum ReferenceError {
    /// The device did not complete the reference commands.
    #[error("reference submission failed ({0})")]
    Submission(#[from] wgpu::PollError),
    /// The device could not map the accumulation buffer.
    #[error("could not map reference radiance ({0})")]
    Mapping(#[from] wgpu::BufferAsyncError),
    /// The submission completed without delivering its mapping result.
    #[error("reference readback did not complete ({0})")]
    Readback(#[from] flume::TryRecvError),
    /// At least one pixel did not receive the requested samples.
    #[error("reference pixel {pixel} has {actual} of {expected} samples")]
    SampleCount {
        /// Row-major index of the first incomplete pixel.
        pixel: usize,
        /// Paths that reached the accumulation buffer.
        actual: u32,
        /// Paths requested per pixel.
        expected: u32,
    },
    /// A path produced invalid radiance.
    #[error("non-finite radiance at reference pixel {pixel}")]
    NonFinite {
        /// Row-major index of the first non-finite pixel.
        pixel: usize,
    },
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PixelSum {
    radiance: [f32; 3],
    samples: u32,
}

#[expect(
    clippy::cast_precision_loss,
    reason = "linear radiance is accumulated in f32"
)]
fn resolve_pixels(sums: &[PixelSum], expected: u32) -> Result<Vec<[f32; 3]>, ReferenceError> {
    let inv = 1.0 / expected as f32;
    sums.iter()
        .enumerate()
        .map(|(pixel, sum)| {
            if sum.samples != expected {
                return Err(ReferenceError::SampleCount {
                    pixel,
                    actual: sum.samples,
                    expected,
                });
            }
            if !sum.radiance.into_iter().all(f32::is_finite) {
                return Err(ReferenceError::NonFinite { pixel });
            }
            Ok(sum.radiance.map(|channel| channel * inv))
        })
        .collect()
}

fn readback_accum_buffer(
    device: &wgpu::Device,
    readback: &wgpu::Buffer,
    config: &ReferenceConfig,
    accum_bytes: usize,
) -> Result<ReferenceScreenshot, ReferenceError> {
    let slice = readback.slice(..);
    let (send, recv) = flume::bounded(1);
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = send.try_send(result);
    });
    device.poll(wgpu::PollType::Wait {
        submission_index: None,
        // Offline screenshots can have hundreds of paths per output pixel.
        timeout: Some(std::time::Duration::from_mins(25)),
    })?;
    recv.try_recv()??;
    let mapped = slice.get_mapped_range();
    let (sums, pupil) = mapped.split_at(accum_bytes);
    let pixels = resolve_pixels(cast_slice(sums), config.spp.max(1));
    let exposure = if pupil.is_empty() {
        config.exposure
    } else {
        config.exposure * bytemuck::pod_read_unaligned::<f32>(pupil)
    };
    drop(mapped);
    readback.unmap();
    Ok(ReferenceScreenshot {
        image: LinearHdrImage::new(config.width, config.height, pixels?),
        exposure,
    })
}

fn create_empty_atmosphere_fallbacks(
    device: &wgpu::Device,
) -> (
    wgpu::Buffer,
    wgpu::TextureView,
    wgpu::TextureView,
    wgpu::Sampler,
) {
    let empty_atmo_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("reference empty atmosphere params"),
        contents: bytemuck::bytes_of(&crate::atmosphere::AtmosphereGpu::zeroed()),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let descriptor = wgpu::TextureDescriptor {
        label: Some("reference empty atmosphere lut"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    };
    let empty_lut_view = device
        .create_texture(&descriptor)
        .create_view(&wgpu::TextureViewDescriptor::default());
    let empty_volume = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("reference cloud-free sky"),
            dimension: wgpu::TextureDimension::D3,
            ..descriptor
        })
        .create_view(&wgpu::TextureViewDescriptor::default());
    let empty_lut_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("reference empty atmosphere sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    (
        empty_atmo_params,
        empty_lut_view,
        empty_volume,
        empty_lut_sampler,
    )
}

fn reference_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("reference pathtrace bgl"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, true),
            uniform_entry(2),
            storage_entry(3, false),
            storage_entry(4, true),
            uniform_entry(5),
            tex_2d_filterable_entry(6),
            tex_2d_filterable_entry(7),
            filtering_sampler_entry(8),
            crate::present::texture_cube_entry(9),
            tex_2d_filterable_entry(10),
            crate::present::texture_cube_entry(11),
            crate::present::texture_3d_filterable_entry(12),
            crate::present::texture_3d_filterable_entry(13),
            filtering_sampler_entry(14),
            storage_entry(15, true),
            storage_entry(16, true),
            storage_entry(17, true),
            storage_entry(18, true),
            crate::present::texture_entry(19, wgpu::TextureSampleType::Uint),
            crate::present::texture_cube_entry(22),
        ],
    })
}

impl ReferenceRenderer {
    /// Compile the `REFERENCE_MODE` compute path-tracing pipeline on `device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let source = resolved_reference_source();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("reference_pathtrace.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
        });

        let bind_group_layout = reference_layout(device);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("reference pathtrace layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("reference pathtrace pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("REFERENCE_MODE", 1.0)],
                ..Default::default()
            },
            cache: None,
        });

        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reference params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let ref_params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reference pathtrace params"),
            size: std::mem::size_of::<ReferenceParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let empty_impostors = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reference empty planet impostors"),
            contents: bytemuck::bytes_of(&PlanetImpostorGpu::empty()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let (empty_atmo_params, empty_lut_view, empty_volume, empty_lut_sampler) =
            create_empty_atmosphere_fallbacks(device);
        let empty_dynamic_bodies = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reference empty dynamic bodies"),
            contents: bytemuck::bytes_of(&DynamicBodyGpu::empty()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let empty_dynamic_bvh = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reference empty dynamic bvh"),
            contents: bytemuck::bytes_of(&DynamicBvhNodeGpu::empty()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let empty_dynamic_s64 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reference empty dynamic s64"),
            contents: cast_slice(&[0u32; 4]),
            usage: wgpu::BufferUsages::STORAGE,
        });

        Self {
            pipeline,
            bind_group_layout,
            params_buffer,
            ref_params_buffer,
            empty_impostors,
            empty_atmo_params,
            empty_lut_view,
            empty_volume,
            empty_lut_sampler,
            empty_surface_view: crate::atmosphere::surface_cube(
                device,
                1,
                wgpu::TextureFormat::Rgba8Unorm,
                "empty reference sky",
            )
            .1,
            empty_region_view: crate::atmosphere::region_texture(device, 1).1,
            empty_dynamic_bodies,
            empty_dynamic_bvh,
            empty_dynamic_s64,
        }
    }

    /// Trace the GPU scene buffers directly and read back the pre-tonemap
    /// linear-HDR `f32` radiance image.
    ///
    /// # Panics
    ///
    /// Panics if either output dimension is zero.
    ///
    /// # Errors
    ///
    /// Returns a [`ReferenceError`] if readback fails or radiance is incomplete.
    pub fn render_buffers(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &ReferenceConfig,
        camera: &ReferenceCamera,
        buffers: ReferenceSceneBuffers<'_>,
    ) -> Result<LinearHdrImage, ReferenceError> {
        let params = Params::for_reference(config.width, config.height, camera, config.exposure);
        self.render_local(device, queue, config, &params, buffers, None)
            .map(|frame| frame.image)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "explicit bind-group entries for scene, dynamic bodies, impostors, and progressive dispatch loop"
    )]
    fn render_local(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &ReferenceConfig,
        params: &Params,
        buffers: ReferenceSceneBuffers<'_>,
        pupil: Option<&wgpu::Buffer>,
    ) -> Result<ReferenceScreenshot, ReferenceError> {
        // Each 8x8 workgroup traces 64 paths per sample. At 128K paths,
        // long diffuse chains in the ice habitat left incomplete tiles on
        // M2 Max. Keep half that load, filling the GPU with independent
        // pixels before running more than one path in a single invocation.
        const GROUPS_PER_SUBMISSION: u32 = 256 * 256 / (8 * 8);

        assert!(
            config.width > 0 && config.height > 0,
            "resolution must be positive"
        );
        let total_samples = config.spp.max(1);

        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(params));

        let pixel_count = (config.width as usize) * (config.height as usize);
        let accum_len = pixel_count * std::mem::size_of::<PixelSum>();
        let accum_bytes = accum_len as u64;
        // Screenshots append the first float of ExposureState to the same
        // transfer. Raw lighting comparisons need only the radiance sums.
        let pupil_bytes = pupil.map_or(0, |_| size_of::<f32>() as u64);

        let accum_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reference accum radiance"),
            size: accum_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reference radiance readback"),
            size: accum_bytes + pupil_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let impostors_buf = buffers.planet_impostors.unwrap_or(&self.empty_impostors);
        let sky = buffers.atmosphere.unwrap_or(ReferenceAtmosphereBuffers {
            params_buffer: &self.empty_atmo_params,
            transmittance_view: &self.empty_lut_view,
            multiscatter_view: &self.empty_lut_view,
            linear_sampler: &self.empty_lut_sampler,
            surface_view: &self.empty_surface_view,
            climate_view: &self.empty_surface_view,
            region_view: &self.empty_region_view,
            stars: &self.empty_surface_view,
            weather: &self.empty_lut_view,
            cloud_base: &self.empty_volume,
            cloud_detail: &self.empty_volume,
            repeat_sampler: &self.empty_lut_sampler,
        });
        let dyn_bodies_buf = buffers.dynamic_bodies.unwrap_or(&self.empty_dynamic_bodies);
        let dyn_bvh_buf = buffers.dynamic_bvh_nodes.unwrap_or(&self.empty_dynamic_bvh);
        let dyn_s64_buf = buffers.dynamic_s64_words.unwrap_or(&self.empty_dynamic_s64);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("reference pathtrace bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buffers.scene_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.ref_params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: accum_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: impostors_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: sky.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(sky.transmittance_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(sky.multiscatter_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::Sampler(sky.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(sky.stars),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(sky.weather),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(sky.surface_view),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(sky.cloud_base),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::TextureView(sky.cloud_detail),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::Sampler(sky.repeat_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: buffers.material_palette.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: dyn_bodies_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: dyn_bvh_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 18,
                    resource: dyn_s64_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 19,
                    resource: wgpu::BindingResource::TextureView(sky.region_view),
                },
                wgpu::BindGroupEntry {
                    binding: 22,
                    resource: wgpu::BindingResource::TextureView(sky.climate_view),
                },
            ],
        });

        let groups_per_row = config.width.div_ceil(8);
        let total_groups = groups_per_row * config.height.div_ceil(8);
        let batch_size = config
            .samples_per_dispatch
            .clamp(1, (GROUPS_PER_SUBMISSION / total_groups).max(1));

        let mut sample_index = 0u32;
        while sample_index < total_samples {
            let batch = batch_size.min(total_samples - sample_index);
            let mut first_group = 0;
            while first_group < total_groups {
                let count = GROUPS_PER_SUBMISSION.min(total_groups - first_group);
                let ref_params = ReferenceParams {
                    max_bounces: config.max_bounces,
                    sample_index,
                    samples_per_dispatch: batch,
                    total_samples,
                    seed: config.seed,
                    enable_aerial_perspective: u32::from(config.enable_aerial_perspective),
                    first_group,
                    groups_per_row,
                };
                queue.write_buffer(&self.ref_params_buffer, 0, bytemuck::bytes_of(&ref_params));

                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("reference pathtrace encoder"),
                });
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("reference pathtrace pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.pipeline);
                    cpass.set_bind_group(0, &bind_group, &[]);
                    cpass.dispatch_workgroups(count, 1, 1);
                }
                first_group += count;
                if sample_index + batch == total_samples && first_group == total_groups {
                    encoder.copy_buffer_to_buffer(&accum_buffer, 0, &readback, 0, accum_bytes);
                    if let Some(pupil) = pupil {
                        encoder.copy_buffer_to_buffer(
                            pupil,
                            0,
                            &readback,
                            accum_bytes,
                            pupil_bytes,
                        );
                    }
                }
                queue.submit(Some(encoder.finish()));
            }
            sample_index += batch;
        }

        readback_accum_buffer(device, &readback, config, accum_len)
    }

    /// Render the exact scene, camera, material palette, and planet impostors
    /// currently loaded in `presenter` through the path-traced reference mode.
    ///
    /// # Errors
    ///
    /// Returns a [`ReferenceError`] if readback fails or radiance is incomplete.
    pub fn render_presenter_scene(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        presenter: &ComputePresenter,
        config: &ReferenceConfig,
    ) -> Result<LinearHdrImage, ReferenceError> {
        self.render_presenter(device, queue, presenter, config, None)
            .map(|frame| frame.image)
    }

    pub(crate) fn render_presenter(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        presenter: &ComputePresenter,
        config: &ReferenceConfig,
        pupil: Option<&wgpu::Buffer>,
    ) -> Result<ReferenceScreenshot, ReferenceError> {
        let atmo = presenter.atmosphere_system();
        let atmosphere = (!atmo.is_lut_dirty()).then(|| ReferenceAtmosphereBuffers {
            params_buffer: atmo.params_buffer(),
            transmittance_view: atmo.transmittance_view(),
            multiscatter_view: atmo.multiscatter_view(),
            linear_sampler: atmo.linear_clamp_sampler(),
            surface_view: atmo.surface_view(),
            climate_view: &atmo.climate_view,
            region_view: atmo.region_view(),
            stars: atmo.starfield_view(),
            weather: atmo.weather_view(),
            cloud_base: atmo.cloud_base_view(),
            cloud_detail: atmo.cloud_detail_view(),
            repeat_sampler: atmo.linear_repeat_sampler(),
        });
        self.render_local(
            device,
            queue,
            config,
            &presenter.scene_params(config.width, config.height, config.exposure),
            ReferenceSceneBuffers {
                scene_buffer: presenter.scene_storage_buffer(),
                material_palette: presenter.material_palette_buffer(),
                planet_impostors: Some(presenter.planet_impostors_buffer()),
                atmosphere,
                dynamic_bodies: Some(presenter.dynamic_bodies().bodies_buffer()),
                dynamic_bvh_nodes: Some(presenter.dynamic_bodies().bvh_buffer()),
                dynamic_s64_words: Some(presenter.dynamic_bodies().s64_buffer()),
            },
            pupil,
        )
    }

    /// Convenience helper that uploads packed scene words, material palette, and
    /// optional planet impostors and traces a reference frame.
    ///
    /// # Panics
    ///
    /// Panics if `scene.palette` is empty or `config` dimensions are zero.
    ///
    /// # Errors
    ///
    /// Returns a [`ReferenceError`] if readback fails or radiance is incomplete.
    pub fn render_scene_words(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &ReferenceConfig,
        camera: &ReferenceCamera,
        scene: ReferenceSceneData<'_>,
    ) -> Result<LinearHdrImage, ReferenceError> {
        assert!(
            !scene.palette.is_empty(),
            "material palette must have at least the empty material"
        );
        let words: &[u32] = if scene.scene_words.is_empty() {
            &[0]
        } else {
            scene.scene_words
        };
        let scene_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reference scene words"),
            contents: cast_slice(words),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let palette_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reference material palette"),
            contents: cast_slice(scene.palette),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let impostors_buf = if scene.impostors.is_empty() {
            None
        } else {
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("reference planet impostors"),
                    contents: cast_slice(scene.impostors),
                    usage: wgpu::BufferUsages::STORAGE,
                }),
            )
        };
        self.render_buffers(
            device,
            queue,
            config,
            camera,
            ReferenceSceneBuffers {
                scene_buffer: &scene_buf,
                material_palette: &palette_buf,
                planet_impostors: impostors_buf.as_ref(),
                atmosphere: None,
                dynamic_bodies: None,
                dynamic_bvh_nodes: None,
                dynamic_s64_words: None,
            },
        )
    }
}

/// Result of a real-time vs path-traced reference linear-HDR comparison.
#[derive(Debug, Clone)]
pub enum SnapshotVerdict {
    /// Real-time linear-HDR radiance matched the path-traced reference within tolerance.
    Match {
        /// Computed linear-HDR radiance error metrics.
        metrics: LinearHdrMetrics,
        /// Ground-truth linear-HDR radiance rendered in `REFERENCE_MODE`.
        reference_hdr: LinearHdrImage,
        /// Pre-post-process linear-HDR radiance captured from the real-time graph.
        realtime_hdr: LinearHdrImage,
    },
    /// Real-time linear-HDR radiance exceeded the configured tolerance.
    Mismatch {
        /// Computed linear-HDR radiance error metrics.
        metrics: LinearHdrMetrics,
        /// Ground-truth linear-HDR radiance rendered in `REFERENCE_MODE`.
        reference_hdr: LinearHdrImage,
        /// Pre-post-process linear-HDR radiance captured from the real-time graph.
        realtime_hdr: LinearHdrImage,
        /// Path to the generated false-color PNG diff heatmap.
        diff_image_path: PathBuf,
    },
}

impl SnapshotVerdict {
    /// Returns the measured [`LinearHdrMetrics`].
    #[must_use]
    pub const fn metrics(&self) -> &LinearHdrMetrics {
        match self {
            Self::Match { metrics, .. } | Self::Mismatch { metrics, .. } => metrics,
        }
    }

    /// True if the verdict is [`Self::Match`].
    #[must_use]
    pub const fn is_match(&self) -> bool {
        matches!(self, Self::Match { .. })
    }
}

/// Linear-HDR visual regression test pairing the real-time compute graph with
/// the `REFERENCE_MODE` path tracer (spec 10).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnapshotTest {
    /// Stable test scene name used for golden/diff artifact filenames.
    pub name: &'static str,
    /// Presenter scene preset index (`1` = `FirstVoxel`, `2` = `LargeVoxel`).
    pub preset: u32,
    /// Target capture width in pixels.
    pub width: u32,
    /// Target capture height in pixels.
    pub height: u32,
    /// Temporal warmup frames run through the real-time graph prior to capture.
    pub warmup_frames: u32,
    /// Path-traced reference samples per pixel.
    pub reference_spp: u32,
    /// Path-traced maximum indirect bounce depth.
    pub max_bounces: u32,
    /// Radiance error tolerance thresholds.
    pub tolerance: LinearHdrTolerance,
    /// Exposure multiplier for lossless `AgX` PNG export.
    pub exposure: f32,
}

impl SnapshotTest {
    /// Warm up `presenter` for `self.warmup_frames` frames, capture its
    /// pre-post-process linear-HDR radiance buffer, trace the identical scene
    /// through `reference`, and evaluate linear-HDR radiance tolerances.
    ///
    /// When `UPDATE_GOLDEN=1` is set in the environment, also writes a lossless
    /// `AgX`-tonemapped PNG reference baseline under `tests/golden/{name}.png`.
    ///
    /// # Panics
    ///
    /// Panics when the reference frame cannot be read in full.
    #[must_use]
    pub fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        presenter: &mut ComputePresenter,
        reference: &ReferenceRenderer,
    ) -> SnapshotVerdict {
        for frame in 0..self.warmup_frames {
            presenter.set_frame_index(frame);
            // Preserve the per-frame uniform writes and history swaps. The
            // capture below waits for all earlier work on this queue.
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("reference warmup"),
            });
            presenter.encode_compute_only(device, queue, &mut encoder, self.preset);
            queue.submit([encoder.finish()]);
        }
        presenter.set_frame_index(self.warmup_frames);
        let realtime_hdr = presenter.render_to_linear_hdr(device, queue, self.preset);

        let ref_config = ReferenceConfig {
            width: realtime_hdr.width,
            height: realtime_hdr.height,
            spp: self.reference_spp,
            max_bounces: self.max_bounces,
            samples_per_dispatch: self.reference_spp.clamp(1, 8),
            seed: 0,
            enable_aerial_perspective: true,
            exposure: self.exposure,
        };
        let reference_hdr = reference
            .render_presenter_scene(device, queue, presenter, &ref_config)
            .expect("complete reference frame");

        if std::env::var("UPDATE_GOLDEN").is_ok_and(|v| v == "1") {
            let golden_path = PathBuf::from("tests/golden").join(format!("{}.png", self.name));
            let _ = reference_hdr.write_agx_png(&golden_path, self.exposure);
        }

        let metrics = compare_linear_hdr(&reference_hdr, &realtime_hdr);
        if self.tolerance.is_within(&metrics) {
            SnapshotVerdict::Match {
                metrics,
                reference_hdr,
                realtime_hdr,
            }
        } else {
            let diff_path = std::env::temp_dir().join(format!("cosmos_diff_{}.png", self.name));
            let _ = std::fs::write(
                &diff_path,
                encode_diff_heatmap_png(&reference_hdr, &realtime_hdr),
            );
            SnapshotVerdict::Mismatch {
                metrics,
                reference_hdr,
                realtime_hdr,
                diff_image_path: diff_path,
            }
        }
    }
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

const fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

const fn tex_2d_filterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

const fn filtering_sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        LinearHdrImage, LinearHdrTolerance, ReferenceConfig, agx_tonemap_rgb, compare_linear_hdr,
        encode_rgb8_png, luminance,
    };

    #[test]
    fn agx_preserves_the_neutral_axis_across_exposures() {
        for ev in -12..=4 {
            let [r, g, b] = agx_tonemap_rgb([2.0_f32.powi(ev); 3]);
            // Less than a single display code value even near the shoulder.
            assert!(r.max(g).max(b) - r.min(g).min(b) < 1.0 / 255.0);
        }
    }

    #[test]
    fn agx_tonemap_is_monotonic_and_bounded() {
        let dark = agx_tonemap_rgb([0.01, 0.01, 0.01]);
        let mid = agx_tonemap_rgb([0.5, 0.5, 0.5]);
        let bright = agx_tonemap_rgb([10.0, 10.0, 10.0]);
        for c in 0..3 {
            assert!((0.0..=1.0).contains(&dark[c]));
            assert!((0.0..=1.0).contains(&mid[c]));
            assert!((0.0..=1.0).contains(&bright[c]));
            assert!(dark[c] < mid[c] && mid[c] < bright[c]);
        }
    }

    #[test]
    fn lossless_png_encoder_emits_valid_signature_and_chunks() {
        let img = LinearHdrImage::new(4, 3, vec![[0.2, 0.4, 0.8]; 12]);
        let png = img.encode_agx_png(1.0);
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        // First chunk must be 13-byte IHDR with width=4, height=3, 8-bit RGB.
        assert_eq!(u32::from_be_bytes([png[8], png[9], png[10], png[11]]), 13);
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(u32::from_be_bytes([png[16], png[17], png[18], png[19]]), 4);
        assert_eq!(u32::from_be_bytes([png[20], png[21], png[22], png[23]]), 3);
        assert_eq!(png[24], 8);
        assert_eq!(png[25], 2);
        // Trailing chunk must be 0-byte IEND + CRC.
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
        assert_eq!(&png[png.len() - 12..png.len() - 8], &[0, 0, 0, 0]);
    }

    #[test]
    fn lossless_png_encoder_handles_multi_block_payloads() {
        // 300x100 RGB = 90,100 bytes (> 65,535 stored block limit).
        let rgb = vec![128u8; 300 * 100 * 3];
        let png = encode_rgb8_png(300, 100, &rgb);
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
    }

    #[test]
    fn a_missing_tile_is_distinct_from_a_black_surface() {
        use super::{PixelSum, ReferenceError, resolve_pixels};
        let black = PixelSum {
            radiance: [0.0; 3],
            samples: 8,
        };
        assert_eq!(
            resolve_pixels(&[black], 8).unwrap()[0].map(f32::to_bits),
            [0; 3]
        );
        for samples in [0, 4, 9] {
            let missing = PixelSum { samples, ..black };
            assert!(matches!(
                resolve_pixels(&[black, missing], 8),
                Err(ReferenceError::SampleCount { pixel: 1, expected: 8, actual }) if actual == samples
            ));
        }
        let invalid = PixelSum {
            radiance: [0.0, f32::NAN, 0.0],
            ..black
        };
        assert!(matches!(
            resolve_pixels(&[invalid], 8),
            Err(ReferenceError::NonFinite { pixel: 0 })
        ));
    }

    #[test]
    fn compare_linear_hdr_detects_exact_match_and_divergence() {
        let a = LinearHdrImage::new(2, 2, vec![[1.0, 0.5, 0.25]; 4]);
        let identical = compare_linear_hdr(&a, &a);
        assert!(identical.relative_l1 < 1e-6);
        assert!(identical.log_luminance_rmse < 1e-6);
        assert!(identical.p95_relative_error < 1e-6);

        let b = LinearHdrImage::new(2, 2, vec![[2.0, 1.0, 0.5]; 4]);
        let diff = compare_linear_hdr(&a, &b);
        assert!(diff.relative_l1 > 0.4);
        assert!(diff.log_luminance_rmse > 0.3);
        assert!((diff.mean_reference_luminance - luminance([1.0, 0.5, 0.25])).abs() < 1e-5);

        let tight = LinearHdrTolerance {
            max_relative_l1: 0.1,
            max_log_luminance_rmse: 0.1,
            max_p95_relative_error: 0.2,
        };
        assert!(tight.is_within(&identical));
        assert!(!tight.is_within(&diff));
    }

    #[test]
    fn reference_config_defaults_match_spec() {
        let cfg = ReferenceConfig::default();
        assert_eq!(cfg.spp, 256);
        assert_eq!(cfg.max_bounces, 8);
        assert!(cfg.enable_aerial_perspective);
    }
}
