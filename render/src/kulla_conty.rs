//! Deterministic Kulla-Conty (2017) multi-scattering energy-compensation LUT.
//!
//! Single-scattering GGX microfacet BRDFs lose substantial incident energy on
//! rough conductors (up to `1 - ln(2) ≈ 69%` at `roughness = 1.0`) because light
//! bouncing between microfacets is discarded. Kulla & Conty recover the missing
//! energy from two tiny precomputed tables:
//!
//! - `E(mu, roughness)` (`32×32`, `R16Float`): directional albedo of a unit-F0
//!   single-scattering GGX lobe at outgoing cosine `mu = N·V` and perceptual
//!   roughness `r` (`alpha = r²`).
//! - `E_avg(roughness)` (`32×1`, `R16Float`): hemisphere-averaged directional
//!   albedo `2 ∫₀¹ E(mu, r) · mu dmu`.
//!
//! Both tables are computed deterministically at startup using Hammersley QMC
//! with Heitz (2018) GGX VNDF importance sampling (no binary blobs committed to
//! git) and uploaded to `wgpu::TextureFormat::R16Float` GPU textures on the
//! first encoded frame.

#![expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::suboptimal_flops,
    reason = "deterministic 32x32 QMC LUT integration and IEEE-754 binary16 bit packing use bounded indices and mirror WGSL f32 formulas"
)]

use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

/// Resolution of the Kulla-Conty directional-albedo LUT (`32×32` `R16Float`).
pub const KULLA_CONTY_LUT_SIZE: u32 = 32;

/// Number of Hammersley quasi-Monte Carlo samples per `(mu, roughness)` texel.
pub const KULLA_CONTY_SAMPLES: u32 = 1024;

/// CPU-side Kulla-Conty energy-compensation lookup tables.
#[derive(Debug, Clone, PartialEq)]
pub struct KullaContyLutData {
    /// Row-major `E(mu, roughness)` values indexed by `iy * 32 + ix`, where
    /// `ix` spans `mu = (ix + 0.5) / 32` and `iy` spans `roughness = (iy + 0.5) / 32`.
    pub e_mu: Vec<f32>,
    /// Hemisphere-averaged directional albedo `E_avg(roughness)` for each row `iy`.
    pub e_avg: Vec<f32>,
    /// IEEE-754 binary16 encoded `E(mu, roughness)` texels for `R16Float` upload.
    pub e_mu_f16: Vec<u16>,
    /// IEEE-754 binary16 encoded `E_avg(roughness)` texels for `R16Float` upload.
    pub e_avg_f16: Vec<u16>,
}

impl KullaContyLutData {
    /// Return the process-wide cached deterministic Kulla-Conty LUT data.
    #[must_use]
    pub fn shared() -> Arc<Self> {
        static CACHE: OnceLock<Arc<KullaContyLutData>> = OnceLock::new();
        Arc::clone(CACHE.get_or_init(|| Arc::new(Self::generate())))
    }

    /// Deterministically integrate `E(mu, roughness)` and `E_avg(roughness)`.
    #[must_use]
    pub fn generate() -> Self {
        let size = KULLA_CONTY_LUT_SIZE as usize;
        let rows: Vec<(Vec<f32>, f32)> = (0..size)
            .into_par_iter()
            .map(|iy| {
                let roughness = ((iy as f32 + 0.5) / KULLA_CONTY_LUT_SIZE as f32).clamp(0.03, 1.0);
                let alpha = (roughness * roughness).max(1e-4);
                let mut row = Vec::with_capacity(size);
                let mut weighted_sum = 0.0f64;
                let mut weight_total = 0.0f64;

                for ix in 0..size {
                    let mu = ((ix as f32 + 0.5) / KULLA_CONTY_LUT_SIZE as f32).clamp(1e-4, 1.0);
                    let e = integrate_directional_albedo(mu, alpha, KULLA_CONTY_SAMPLES);
                    row.push(e);
                    weighted_sum += f64::from(e) * f64::from(mu);
                    weight_total += f64::from(mu);
                }

                // Exact midpoint quadrature of `2 ∫₀¹ E(mu, r) mu dmu`:
                // since `∑ (ix + 0.5)/N * (1/N) == 0.5`, dividing by `weight_total`
                // equals `2 * (1/N) * ∑ E(mu, r) * mu`.
                let e_avg = (weighted_sum / weight_total).clamp(0.001, 1.0) as f32;
                (row, e_avg)
            })
            .collect();

        let mut e_mu = Vec::with_capacity(size * size);
        let mut e_avg = Vec::with_capacity(size);
        for (row, avg) in rows {
            e_mu.extend_from_slice(&row);
            e_avg.push(avg);
        }

        let e_mu_f16 = e_mu.iter().copied().map(f32_to_f16).collect();
        let e_avg_f16 = e_avg.iter().copied().map(f32_to_f16).collect();

        Self {
            e_mu,
            e_avg,
            e_mu_f16,
            e_avg_f16,
        }
    }

    /// All-ones identity LUT (`E = 1.0`, `E_avg = 1.0`), which zeroes the
    /// `(1 - E)` multi-scattering term for single-scattering A/B comparisons.
    #[must_use]
    pub fn identity() -> Self {
        let size = KULLA_CONTY_LUT_SIZE as usize;
        let one_f16 = f32_to_f16(1.0);
        Self {
            e_mu: vec![1.0; size * size],
            e_avg: vec![1.0; size],
            e_mu_f16: vec![one_f16; size * size],
            e_avg_f16: vec![one_f16; size],
        }
    }

    /// Bilinearly sample `E(mu, roughness)` on the CPU, mirroring WGSL lookup.
    #[must_use]
    pub fn sample_e(&self, mu: f32, roughness: f32) -> f32 {
        let n = KULLA_CONTY_LUT_SIZE as usize;
        let fx = (mu.clamp(0.0, 1.0) * n as f32 - 0.5).clamp(0.0, (n - 1) as f32);
        let fy = (roughness.clamp(0.0, 1.0) * n as f32 - 0.5).clamp(0.0, (n - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(n - 1);
        let y1 = (y0 + 1).min(n - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let e00 = self.e_mu[y0 * n + x0];
        let e10 = self.e_mu[y0 * n + x1];
        let e01 = self.e_mu[y1 * n + x0];
        let e11 = self.e_mu[y1 * n + x1];
        let top = e00 + (e10 - e00) * tx;
        let bot = e01 + (e11 - e01) * tx;
        top + (bot - top) * ty
    }

    /// Linearly sample `E_avg(roughness)` on the CPU, mirroring WGSL lookup.
    #[must_use]
    pub fn sample_e_avg(&self, roughness: f32) -> f32 {
        let n = KULLA_CONTY_LUT_SIZE as usize;
        let fy = (roughness.clamp(0.0, 1.0) * n as f32 - 0.5).clamp(0.0, (n - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(n - 1);
        let ty = fy - y0 as f32;
        let a = self.e_avg[y0];
        let b = self.e_avg[y1];
        a + (b - a) * ty
    }
}

/// GPU-resident `32×32` `R16Float` `E(mu, roughness)` and `32×1` `R16Float`
/// `E_avg(roughness)` textures with deferred first-frame DMA upload.
#[derive(Debug)]
pub struct KullaContyLut {
    e_texture: wgpu::Texture,
    e_view: wgpu::TextureView,
    e_avg_texture: wgpu::Texture,
    e_avg_view: wgpu::TextureView,
    e_staging: Option<wgpu::Buffer>,
    e_avg_staging: Option<wgpu::Buffer>,
    bytes_per_row: u32,
}

impl KullaContyLut {
    /// Allocate GPU `R16Float` textures and stage the deterministic Kulla-Conty
    /// tables for first-frame upload.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let data = KullaContyLutData::shared();
        Self::from_data(device, &data, "kulla_conty")
    }

    /// Allocate GPU `R16Float` textures populated with the all-ones identity LUT
    /// (disables multi-scattering compensation for furnace A/B tests).
    #[must_use]
    pub fn identity(device: &wgpu::Device) -> Self {
        let data = KullaContyLutData::identity();
        Self::from_data(device, &data, "kulla_conty_identity")
    }

    fn from_data(device: &wgpu::Device, data: &KullaContyLutData, label_prefix: &str) -> Self {
        let size = KULLA_CONTY_LUT_SIZE;
        let raw_row_bytes = size * 2; // R16Float = 2 bytes per texel
        let bytes_per_row = align_to(raw_row_bytes, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);

        let e_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("{label_prefix} E(mu, roughness) 32x32 r16float")),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let e_view = e_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let e_avg_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("{label_prefix} E_avg(roughness) 32x1 r16float")),
            size: wgpu::Extent3d {
                width: size,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let e_avg_view = e_avg_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let e_staging = create_r16f_staging_buffer(
            device,
            &format!("{label_prefix} E staging"),
            &data.e_mu_f16,
            size,
            size,
            bytes_per_row,
        );
        let e_avg_staging = create_r16f_staging_buffer(
            device,
            &format!("{label_prefix} E_avg staging"),
            &data.e_avg_f16,
            size,
            1,
            bytes_per_row,
        );

        Self {
            e_texture,
            e_view,
            e_avg_texture,
            e_avg_view,
            e_staging: Some(e_staging),
            e_avg_staging: Some(e_avg_staging),
            bytes_per_row,
        }
    }

    /// Encode the one-time DMA upload of both `R16Float` LUT textures on the
    /// first command encoder that uses them. Subsequent calls are no-ops.
    pub fn encode_upload_if_pending(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let size = KULLA_CONTY_LUT_SIZE;
        if let Some(staging) = self.e_staging.take() {
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(self.bytes_per_row),
                        rows_per_image: Some(size),
                    },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.e_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
            );
        }
        if let Some(staging) = self.e_avg_staging.take() {
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(self.bytes_per_row),
                        rows_per_image: Some(1),
                    },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.e_avg_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: size,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// View of the `32×32` `R16Float` `E(mu, roughness)` texture.
    #[must_use]
    pub const fn e_view(&self) -> &wgpu::TextureView {
        &self.e_view
    }

    /// View of the `32×1` `R16Float` `E_avg(roughness)` texture.
    #[must_use]
    pub const fn e_avg_view(&self) -> &wgpu::TextureView {
        &self.e_avg_view
    }

    /// Underlying `32×32` `R16Float` `E(mu, roughness)` texture (for readback tests).
    #[must_use]
    pub const fn e_texture(&self) -> &wgpu::Texture {
        &self.e_texture
    }

    /// Underlying `32×1` `R16Float` `E_avg(roughness)` texture (for readback tests).
    #[must_use]
    pub const fn e_avg_texture(&self) -> &wgpu::Texture {
        &self.e_avg_texture
    }
}

fn create_r16f_staging_buffer(
    device: &wgpu::Device,
    label: &str,
    texels: &[u16],
    width: u32,
    height: u32,
    bytes_per_row: u32,
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: u64::from(bytes_per_row) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    {
        let mut mapped = buffer.slice(..).get_mapped_range_mut();
        mapped.fill(0);
        let w = width as usize;
        let bpr = bytes_per_row as usize;
        for y in 0..height as usize {
            let src_row = &texels[y * w..(y + 1) * w];
            let dst_row = &mut mapped[y * bpr..y * bpr + w * 2];
            dst_row.copy_from_slice(bytemuck::cast_slice(src_row));
        }
    }
    buffer.unmap();
    buffer
}

const fn align_to(value: u32, alignment: u32) -> u32 {
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value + (alignment - rem)
    }
}

/// Integrate single-scattering GGX directional albedo `E(mu, alpha)` using
/// Heitz (2018) GGX VNDF importance sampling and height-correlated Smith `G2/G1`.
fn integrate_directional_albedo(mu: f32, alpha: f32, sample_count: u32) -> f32 {
    let sin_theta = (1.0 - mu * mu).max(0.0).sqrt();
    let v = [sin_theta, 0.0, mu];
    let lambda_v = ggx_lambda(v[2], alpha);

    let mut sum = 0.0f64;
    for i in 0..sample_count {
        let u1 = (i as f32 + 0.5) / sample_count as f32;
        let u2 = radical_inverse_vdc(i);
        let h = sample_ggx_vndf_local(v, alpha, u1, u2);
        let v_dot_h = dot3(v, h);
        // Reflection direction `L = reflect(-V, H) = 2 (V·H) H - V`.
        let l_z = 2.0 * v_dot_h * h[2] - v[2];
        if l_z > 0.0 {
            let lambda_l = ggx_lambda(l_z, alpha);
            // Height-correlated Smith ratio `G2(V, L) / G1(V)`.
            let weight = (1.0 + lambda_v) / (1.0 + lambda_v + lambda_l);
            sum += f64::from(weight);
        }
    }
    (sum / f64::from(sample_count)).clamp(0.001, 1.0) as f32
}

/// Van der Corput radical inverse in base 2.
fn radical_inverse_vdc(mut bits: u32) -> f32 {
    bits = bits.reverse_bits();
    (f64::from(bits) * 2.328_306_436_538_696_3e-10) as f32
}

/// Smith GGX masking-shadowing `Lambda(cos_theta, alpha)`.
fn ggx_lambda(cos_theta: f32, alpha: f32) -> f32 {
    let c = cos_theta.clamp(1e-5, 1.0);
    let cos2 = c * c;
    let tan2 = (1.0 - cos2) / cos2;
    0.5 * ((1.0 + alpha * alpha * tan2).sqrt() - 1.0)
}

/// Heitz (2018) "Sampling the GGX Distribution of Visible Normals" in local
/// tangent space (`N = (0, 0, 1)`).
fn sample_ggx_vndf_local(v: [f32; 3], alpha: f32, u1: f32, u2: f32) -> [f32; 3] {
    let vh = normalize3([alpha * v[0], alpha * v[1], v[2]]);
    let lensq = vh[0] * vh[0] + vh[1] * vh[1];
    let t1 = if lensq > 1e-7 {
        let inv = lensq.sqrt().recip();
        [-vh[1] * inv, vh[0] * inv, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let t2 = cross3(vh, t1);

    let r = u1.clamp(0.0, 0.999_999).sqrt();
    let phi = std::f32::consts::TAU * u2;
    let p1 = r * phi.cos();
    let p2_raw = r * phi.sin();
    let s = 1.0_f32.midpoint(vh[2]);
    let p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * p2_raw;

    let nz = (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
    let nh = [
        p1 * t1[0] + p2 * t2[0] + nz * vh[0],
        p1 * t1[1] + p2 * t2[1] + nz * vh[1],
        p1 * t1[2] + p2 * t2[2] + nz * vh[2],
    ];
    normalize3([alpha * nh[0], alpha * nh[1], nh[2].max(0.0)])
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = dot3(v, v).sqrt().max(1e-8);
    [v[0] / len, v[1] / len, v[2] / len]
}

/// Convert an `f32` to IEEE-754 binary16 (`u16`) with round-to-nearest-even.
#[must_use]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1F {
        // Overflow to Inf
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        // Subnormal binary16
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let half_mant = full_mant >> shift;
        let rem = full_mant & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let round = u32::from(rem > halfway || (rem == halfway && (half_mant & 1) != 0));
        return sign | ((half_mant + round) as u16);
    }

    let half_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    let round = u32::from(rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0));
    let rounded = ((half_exp as u32) << 10) + half_mant + round;
    sign | (rounded as u16)
}

#[cfg(test)]
mod tests {
    use super::{KULLA_CONTY_LUT_SIZE, KullaContyLutData, f32_to_f16};

    fn decode_f16(bits: u16) -> f32 {
        let sign = u32::from((bits >> 15) & 1) << 31;
        let exp = u32::from((bits >> 10) & 0x1F);
        let frac = u32::from(bits & 0x03FF);
        let f32_bits = if exp == 0 {
            if frac == 0 {
                sign
            } else {
                let shift = frac.leading_zeros() - 21;
                let norm_exp = 127 - 14 - shift;
                let norm_frac = (frac << shift) & 0x03FF;
                sign | (norm_exp << 23) | (norm_frac << 13)
            }
        } else if exp == 0x1F {
            sign | (0xFF << 23) | (frac << 13)
        } else {
            let norm_exp = exp + (127 - 15);
            sign | (norm_exp << 23) | (frac << 13)
        };
        f32::from_bits(f32_bits)
    }

    #[test]
    fn lut_generation_is_bit_for_bit_deterministic() {
        let a = KullaContyLutData::generate();
        let b = KullaContyLutData::generate();
        assert_eq!(a.e_mu_f16, b.e_mu_f16);
        assert_eq!(a.e_avg_f16, b.e_avg_f16);
        assert_eq!(
            a.e_mu.len(),
            (KULLA_CONTY_LUT_SIZE * KULLA_CONTY_LUT_SIZE) as usize
        );
        assert_eq!(a.e_avg.len(), KULLA_CONTY_LUT_SIZE as usize);
    }

    #[test]
    fn f32_to_f16_round_trips_unit_interval_accurately() {
        for i in 0..=1000 {
            let x = i as f32 / 1000.0;
            let decoded = decode_f16(f32_to_f16(x));
            assert!(
                (decoded - x).abs() < 1e-3,
                "f16 roundtrip error too large for {x}: got {decoded}"
            );
        }
        assert_eq!(decode_f16(f32_to_f16(0.0)), 0.0);
        assert_eq!(decode_f16(f32_to_f16(1.0)), 1.0);
    }

    #[test]
    fn smooth_limit_preserves_full_energy_and_rough_limit_loses_energy() {
        let lut = KullaContyLutData::shared();

        // Smooth surface (roughness ~ 0.03): single-scattering GGX preserves ~100% energy.
        let smooth_normal = lut.sample_e(0.95, 0.03);
        assert!(
            smooth_normal > 0.99,
            "smooth GGX directional albedo should be ~1.0, got {smooth_normal}"
        );
        let smooth_avg = lut.sample_e_avg(0.03);
        assert!(
            smooth_avg > 0.98,
            "smooth GGX E_avg should be ~1.0, got {smooth_avg}"
        );

        // Rough limit (roughness = 1.0, alpha = 1.0): exact analytical normal-incidence
        // height-correlated Smith GGX albedo is `E(1, 1) = integral_0^1 c/(1+c) dc = 1 - ln(2) ≈ 0.3069`.
        let exact_rough_normal = 1.0 - 2.0_f32.ln();
        let rough_normal = super::integrate_directional_albedo(1.0, 1.0, 4096);
        assert!(
            (rough_normal - exact_rough_normal).abs() < 0.01,
            "E(mu=1, alpha=1) must match exact analytical 1 - ln(2) ({exact_rough_normal}), got {rough_normal}"
        );

        let rough_mid = lut.sample_e(0.95, 0.7);
        let rough_max = lut.sample_e(0.95, 1.0);
        let rough_avg = lut.sample_e_avg(1.0);
        assert!(
            rough_mid < smooth_normal && rough_max < rough_mid,
            "directional albedo must drop substantially as roughness increases: smooth={smooth_normal}, r0.7={rough_mid}, r1.0={rough_max}"
        );
        assert!(
            (0.30..0.48).contains(&rough_avg),
            "rough E_avg(1.0) expected in 0.30..0.48 for height-correlated GGX, got {rough_avg}"
        );
    }

    #[test]
    fn kulla_conty_white_furnace_integrates_to_unity() {
        let lut = KullaContyLutData::shared();
        let n = KULLA_CONTY_LUT_SIZE as usize;

        // Verify exact white-furnace conservation across every roughness row:
        // integral_{H+} (f_ss + f_ms) * mu_i d_omega_i == E(mu_o) + (1 - E(mu_o)) == 1.0.
        for &roughness in &[0.1, 0.35, 0.65, 0.95] {
            let e_avg = lut.sample_e_avg(roughness);
            for &mu_o in &[0.15, 0.5, 0.9] {
                let e_o = lut.sample_e(mu_o, roughness);
                // Numerically integrate `f_ms(mu_o, mu_i) * mu_i` over the hemisphere:
                // `2 * pi * integral_0^1 [(1 - E_o)(1 - E_i) / (pi * (1 - E_avg))] * mu_i d_mu_i`.
                let mut ms_integral = 0.0f32;
                let denom = (1.0 - e_avg).max(1e-5);
                for ix in 0..n {
                    let mu_i = (ix as f32 + 0.5) / n as f32;
                    let e_i = lut.sample_e(mu_i, roughness);
                    ms_integral += 2.0 * ((1.0 - e_o) * (1.0 - e_i) / denom) * mu_i / n as f32;
                }
                let total_furnace = e_o + ms_integral;
                assert!(
                    (total_furnace - 1.0).abs() < 0.015,
                    "furnace conservation failed at r={roughness}, mu={mu_o}: E_ss={e_o}, E_ms={ms_integral}, total={total_furnace}"
                );
            }
        }
    }
}
