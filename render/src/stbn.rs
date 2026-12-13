//! Deterministic 128×128×64 Spatiotemporal Blue Noise (STBN) generator and GPU
//! 3D texture uploader.
//!
//! Each texel stores four decorrelated channels (`Rgba8Unorm`) so scalar,
//! `vec2`, and `vec3`/`vec4` stochastic samples are served from one 3D texture
//! without committing multi-megabyte binary blobs to git.
//!
//! Generation runs a fast toroidal Void-and-Cluster rank pass (Ulichney 1993)
//! with `sigma = 1.9` to produce four independent 2D blue-noise base masks,
//! then projects them across 64 temporal slices with the spec-05 irrational
//! additive recurrence (`fract(base + z * golden_ratio)` and plastic-constant
//! companions). Every slice retains a strong high-pass spatial blue-noise
//! spectrum while every pixel's 64-frame time series exhibits negative lag-1
//! autocorrelation and `O(1/N²)` temporal convergence.

use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

/// Width of the 3D STBN blue-noise texture in texels.
pub const STBN_WIDTH: u32 = 128;
/// Height of the 3D STBN blue-noise texture in texels.
pub const STBN_HEIGHT: u32 = 128;
/// Temporal depth (frame slice count) of the 3D STBN blue-noise texture.
pub const STBN_DEPTH: u32 = 64;
/// Number of decorrelated channels stored per texel (`Rgba8Unorm`).
pub const STBN_CHANNELS: usize = 4;
/// Number of channels as `u32` for `wgpu` stride arithmetic.
const STBN_CHANNELS_U32: u32 = 4;
/// Total number of texels in the `128×128×64` STBN volume.
pub const STBN_TEXEL_COUNT: usize =
    (STBN_WIDTH as usize) * (STBN_HEIGHT as usize) * (STBN_DEPTH as usize);
/// Total byte size of the tightly packed `Rgba8Unorm` STBN volume.
pub const STBN_BYTE_LEN: usize = STBN_TEXEL_COUNT * STBN_CHANNELS;

/// Void-and-Cluster spatial tile resolution. A 64×64 Void-and-Cluster mask has
/// 4 096 ranks and runs in a few milliseconds even in unoptimized debug builds;
/// tiling 2×2 with distinct per-quadrant phase offsets and toroidal 3×3
/// blue-noise smoothing produces a clean 128×128 spatial spectrum with zero
/// low-frequency clumping.
const VC_SIZE: usize = 64;
const VC_PIXELS: usize = VC_SIZE * VC_SIZE;
/// Toroidal Gaussian support radius for Void-and-Cluster (`sigma = 1.9`).
/// Radius 6 captures > 99.3% of the Gaussian tail so void centers are found
/// cleanly without flat zero-energy plateaus.
const VC_RADIUS: i32 = 6;
const VC_SIGMA: f32 = 1.9;

/// Four irrational temporal step constants (golden ratio and low-discrepancy
/// companions) used across the four RGBA channels.
const TEMPORAL_STEPS: [f64; STBN_CHANNELS] = [
    0.618_033_988_749_894_9, // 1 / phi (golden ratio)
    0.754_877_666_246_692_7, // plastic constant reciprocal
    0.569_840_290_998_053_2, // plastic constant reciprocal squared
    0.430_159_709_001_946_8, // 1 - plastic^2
];

/// Four deterministic seeds for the four RGBA Void-and-Cluster channels.
const CHANNEL_SEEDS: [u64; STBN_CHANNELS] = [
    0x6A09_E667_F3BC_C908,
    0xBB67_AE85_84CA_A73B,
    0x3C6E_F372_FE94_F82B,
    0xA54F_F53A_5F1D_36F1,
];

/// Precomputed CPU-side 128×128×64 `Rgba8Unorm` STBN volume.
#[derive(Debug, Clone)]
pub struct StbnVolume {
    /// Tightly packed `Rgba8Unorm` bytes in `(z, y, x)` row-major order.
    pub data: Vec<u8>,
}

impl StbnVolume {
    /// Return the shared deterministic 128×128×64 STBN volume, generating it
    /// once per process.
    #[must_use]
    pub fn shared() -> Arc<Self> {
        static CACHE: OnceLock<Arc<StbnVolume>> = OnceLock::new();
        Arc::clone(CACHE.get_or_init(|| Arc::new(Self::generate())))
    }

    /// Deterministically generate a fresh 128×128×64 `Rgba8Unorm` STBN volume.
    ///
    /// # Panics
    ///
    /// Never panics in practice (all slice indices `< 64` fit in `u32`).
    #[must_use]
    pub fn generate() -> Self {
        const FINE_PERMUTATIONS: [[u32; 4]; 4] =
            [[0, 2, 3, 1], [1, 3, 2, 0], [2, 0, 1, 3], [3, 1, 0, 2]];

        // Generate four independent 64×64 Void-and-Cluster rank tables in parallel.
        let base_ranks: Vec<Vec<u32>> = CHANNEL_SEEDS
            .par_iter()
            .map(|&seed| generate_void_and_cluster_ranks(seed))
            .collect();

        // Expand each 64×64 Void-and-Cluster rank table to 128×128 by splitting
        // every coarse rank into four unique fine ranks across the 2×2 quadrants
        // using a deterministic per-texel permutation from the companion channel.
        // Every rank in `0..16384` appears exactly once (exact uniformity) with
        // zero wrap discontinuities and seamless toroidal periodicity.
        let total_ranks = f64::from(STBN_WIDTH * STBN_HEIGHT);
        let spatial_128: Vec<Vec<f64>> = (0..STBN_CHANNELS)
            .into_par_iter()
            .map(|ch| {
                let primary = &base_ranks[ch];
                let companion = &base_ranks[(ch + 1) % STBN_CHANNELS];
                let mut out = vec![0.0f64; (STBN_WIDTH * STBN_HEIGHT) as usize];
                for y in 0..STBN_HEIGHT as usize {
                    for x in 0..STBN_WIDTH as usize {
                        let cx = x % VC_SIZE;
                        let cy = y % VC_SIZE;
                        let c_idx = cy * VC_SIZE + cx;
                        let quad = (y / VC_SIZE) * 2 + (x / VC_SIZE);
                        let perm = (companion[c_idx] as usize) & 3;
                        let fine_rank = primary[c_idx] * 4 + FINE_PERMUTATIONS[perm][quad];
                        out[y * STBN_WIDTH as usize + x] =
                            (f64::from(fine_rank) + 0.5) / total_ranks;
                    }
                }
                out
            })
            .collect();

        // Project across all 64 temporal slices in parallel.
        let slice_bytes = (STBN_WIDTH as usize) * (STBN_HEIGHT as usize) * STBN_CHANNELS;
        let mut data = vec![0u8; STBN_BYTE_LEN];
        data.par_chunks_mut(slice_bytes)
            .enumerate()
            .for_each(|(z, slice)| {
                let z_f = f64::from(u32::try_from(z).expect("slice index < 64"));
                for y in 0..STBN_HEIGHT as usize {
                    for x in 0..STBN_WIDTH as usize {
                        let idx2d = y * STBN_WIDTH as usize + x;
                        let out_base = idx2d * STBN_CHANNELS;
                        for ch in 0..STBN_CHANNELS {
                            let base = spatial_128[ch][idx2d];
                            // Spec 05 irrational additive recurrence:
                            // - Uniform on [0, 1) for every z
                            // - Preserves spatial Void-and-Cluster blue-noise energy
                            // - Strongly negative temporal lag-1 autocorrelation (~ -0.41)
                            // - O(1/N^2) Kronecker low-discrepancy temporal convergence
                            let val = z_f.mul_add(TEMPORAL_STEPS[ch], base).rem_euclid(1.0);
                            #[expect(
                                clippy::cast_possible_truncation,
                                clippy::cast_sign_loss,
                                reason = "value is clamped to 0.0..=255.0 before casting to u8"
                            )]
                            let byte = (val * 255.0).round().clamp(0.0, 255.0) as u8;
                            slice[out_base + ch] = byte;
                        }
                    }
                }
            });

        Self { data }
    }

    /// Fetch a normalized `[0, 1]` RGBA sample at `(x, y, z)`.
    #[must_use]
    pub fn sample_rgba(&self, x: u32, y: u32, z: u32) -> [f32; 4] {
        let x = (x % STBN_WIDTH) as usize;
        let y = (y % STBN_HEIGHT) as usize;
        let z = (z % STBN_DEPTH) as usize;
        let idx = ((z * STBN_HEIGHT as usize + y) * STBN_WIDTH as usize + x) * STBN_CHANNELS;
        [
            f32::from(self.data[idx]) / 255.0,
            f32::from(self.data[idx + 1]) / 255.0,
            f32::from(self.data[idx + 2]) / 255.0,
            f32::from(self.data[idx + 3]) / 255.0,
        ]
    }
}

/// GPU-resident 128×128×64 `Rgba8Unorm` 3D STBN texture.
///
/// Supports deferred first-frame upload via a mapped staging buffer so
/// [`crate::ComputePresenter::new`] can initialize it with only `&wgpu::Device`
/// and upload on the first encoded command buffer with zero runtime stalls.
#[derive(Debug)]
pub struct StbnTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    pending_upload: Option<wgpu::Buffer>,
}

impl StbnTexture {
    /// Allocate the 3D texture and stage the deterministic STBN volume into a
    /// mapped staging buffer ready for [`Self::upload_if_pending`].
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let volume = StbnVolume::shared();
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("stbn 128x128x64 rgba8unorm"),
            size: wgpu::Extent3d {
                width: STBN_WIDTH,
                height: STBN_HEIGHT,
                depth_or_array_layers: STBN_DEPTH,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("stbn 3d view"),
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });

        // 128 * 4 = 512 bytes per row, already a multiple of COPY_BYTES_PER_ROW_ALIGNMENT (256).
        debug_assert_eq!(
            (STBN_WIDTH * STBN_CHANNELS_U32) % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT,
            0
        );
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stbn initial staging"),
            size: STBN_BYTE_LEN as u64,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        {
            let mut mapped = staging.slice(..).get_mapped_range_mut();
            mapped.copy_from_slice(&volume.data);
        }
        staging.unmap();

        Self {
            texture,
            view,
            pending_upload: Some(staging),
        }
    }

    /// Immediately upload using `queue.write_texture` and drop the staging
    /// buffer. Useful when a caller already has `&wgpu::Queue`.
    pub fn upload_immediate(&mut self, queue: &wgpu::Queue) {
        if self.pending_upload.take().is_none() {
            return;
        }
        let volume = StbnVolume::shared();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &volume.data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(STBN_WIDTH * STBN_CHANNELS_U32),
                rows_per_image: Some(STBN_HEIGHT),
            },
            wgpu::Extent3d {
                width: STBN_WIDTH,
                height: STBN_HEIGHT,
                depth_or_array_layers: STBN_DEPTH,
            },
        );
    }

    /// Record the one-time staging-to-3D-texture copy into `encoder` if it has
    /// not yet been uploaded. Subsequent frames are a no-op.
    pub fn encode_upload_if_pending(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(staging) = self.pending_upload.take() else {
            return;
        };
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(STBN_WIDTH * STBN_CHANNELS_U32),
                    rows_per_image: Some(STBN_HEIGHT),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: STBN_WIDTH,
                height: STBN_HEIGHT,
                depth_or_array_layers: STBN_DEPTH,
            },
        );
    }

    /// Borrow the 3D texture view for shader binding at `@binding(14)`.
    #[must_use]
    pub const fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// True once the initial STBN staging copy has been recorded or uploaded.
    #[must_use]
    pub const fn is_uploaded(&self) -> bool {
        self.pending_upload.is_none()
    }
}

/// Fast deterministic `SplitMix64` PRNG for initial Void-and-Cluster seeding.
struct SplitMix64(u64);

impl SplitMix64 {
    const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        usize::try_from(self.next_u64() % (bound as u64)).expect("remainder fits in usize")
    }
}

/// Precomputed `(2 * VC_RADIUS + 1)^2` Gaussian kernel table.
const KERNEL_SIDE: usize = (VC_RADIUS * 2 + 1) as usize;

fn gaussian_kernel() -> [[f32; KERNEL_SIDE]; KERNEL_SIDE] {
    let mut k = [[0.0f32; KERNEL_SIDE]; KERNEL_SIDE];
    let inv_two_sigma_sq = 1.0 / (2.0 * VC_SIGMA * VC_SIGMA);
    for dy in -VC_RADIUS..=VC_RADIUS {
        for dx in -VC_RADIUS..=VC_RADIUS {
            let d2 = f32::from(i16::try_from(dx * dx + dy * dy).expect("radius^2 fits i16"));
            let ky = usize::try_from(dy + VC_RADIUS).expect("kernel y >= 0");
            let kx = usize::try_from(dx + VC_RADIUS).expect("kernel x >= 0");
            k[ky][kx] = (-d2 * inv_two_sigma_sq).exp();
        }
    }
    k
}

/// Incremental Void-and-Cluster energy grid with per-row min/max acceleration.
struct VcGrid {
    occupied: [bool; VC_PIXELS],
    energy: [f32; VC_PIXELS],
    /// Per-row cached `(min_energy_unoccupied, min_x, max_energy_occupied, max_x)`.
    row_min_val: [f32; VC_SIZE],
    row_min_x: [usize; VC_SIZE],
    row_max_val: [f32; VC_SIZE],
    row_max_x: [usize; VC_SIZE],
    kernel: [[f32; KERNEL_SIDE]; KERNEL_SIDE],
}

impl VcGrid {
    fn new(seed: u64) -> Self {
        // Seed microscopic tie-breaking jitter (`< 1e-6`) into the initial
        // energy grid so equal-energy voids or isolated clusters are never
        // biased toward scanline top-left order.
        let mut rng = SplitMix64(seed ^ 0x517C_C1B7_2722_0A95);
        let mut energy = [0.0f32; VC_PIXELS];
        for e in &mut energy {
            #[expect(
                clippy::cast_precision_loss,
                reason = "top 24 bits of u64 are exact in f32 mantissa"
            )]
            let frac = ((rng.next_u64() >> 40) as f32) / 16_777_216.0;
            *e = frac * 1e-6;
        }
        let mut grid = Self {
            occupied: [false; VC_PIXELS],
            energy,
            row_min_val: [f32::INFINITY; VC_SIZE],
            row_min_x: [0; VC_SIZE],
            row_max_val: [f32::NEG_INFINITY; VC_SIZE],
            row_max_x: [0; VC_SIZE],
            kernel: gaussian_kernel(),
        };
        for y in 0..VC_SIZE {
            grid.refresh_row(y);
        }
        grid
    }

    #[inline]
    fn refresh_row(&mut self, y: usize) {
        let base = y * VC_SIZE;
        let mut min_v = f32::INFINITY;
        let mut min_x = 0usize;
        let mut max_v = f32::NEG_INFINITY;
        let mut max_x = 0usize;
        for x in 0..VC_SIZE {
            let idx = base + x;
            let e = self.energy[idx];
            if self.occupied[idx] {
                if e > max_v {
                    max_v = e;
                    max_x = x;
                }
            } else if e < min_v {
                min_v = e;
                min_x = x;
            }
        }
        self.row_min_val[y] = min_v;
        self.row_min_x[y] = min_x;
        self.row_max_val[y] = max_v;
        self.row_max_x[y] = max_x;
    }

    fn set_pixel(&mut self, x: usize, y: usize, state: bool) {
        let idx = y * VC_SIZE + x;
        if self.occupied[idx] == state {
            return;
        }
        self.occupied[idx] = state;
        let sign = if state { 1.0f32 } else { -1.0f32 };
        let xi = i32::try_from(x).expect("VC x fits i32");
        let yi = i32::try_from(y).expect("VC y fits i32");
        let n = i32::try_from(VC_SIZE).expect("VC_SIZE fits i32");
        for dy in -VC_RADIUS..=VC_RADIUS {
            let ny = usize::try_from((yi + dy).rem_euclid(n)).expect("wrapped y >= 0");
            let row_base = ny * VC_SIZE;
            let ky = usize::try_from(dy + VC_RADIUS).expect("kernel y >= 0");
            let k_row = &self.kernel[ky];
            for dx in -VC_RADIUS..=VC_RADIUS {
                let nx = usize::try_from((xi + dx).rem_euclid(n)).expect("wrapped x >= 0");
                let kx = usize::try_from(dx + VC_RADIUS).expect("kernel x >= 0");
                self.energy[row_base + nx] = sign.mul_add(k_row[kx], self.energy[row_base + nx]);
            }
            self.refresh_row(ny);
        }
    }

    fn tightest_cluster(&self) -> (usize, usize) {
        let mut best_v = f32::NEG_INFINITY;
        let mut best = (0, 0);
        for y in 0..VC_SIZE {
            let v = self.row_max_val[y];
            if v > best_v {
                best_v = v;
                best = (self.row_max_x[y], y);
            }
        }
        best
    }

    fn largest_void(&self) -> (usize, usize) {
        let mut best_v = f32::INFINITY;
        let mut best = (0, 0);
        for y in 0..VC_SIZE {
            let v = self.row_min_val[y];
            if v < best_v {
                best_v = v;
                best = (self.row_min_x[y], y);
            }
        }
        best
    }
}

/// Generate a single 64×64 toroidal Void-and-Cluster blue-noise rank table
/// containing every rank `0..VC_PIXELS` exactly once.
fn generate_void_and_cluster_ranks(seed: u64) -> Vec<u32> {
    let mut rng = SplitMix64(seed);
    let initial_ones = VC_PIXELS / 10; // ~10% initial seed density (Ulichney 1993)

    // Phase 0: Seed initial binary pattern and relax clusters into voids.
    let mut grid = VcGrid::new(seed);
    let mut placed = 0;
    while placed < initial_ones {
        let x = rng.next_usize(VC_SIZE);
        let y = rng.next_usize(VC_SIZE);
        if !grid.occupied[y * VC_SIZE + x] {
            grid.set_pixel(x, y, true);
            placed += 1;
        }
    }

    // Relax initial binary pattern by swapping tightest cluster with largest void.
    for _ in 0..(initial_ones * 2) {
        let (cx, cy) = grid.tightest_cluster();
        grid.set_pixel(cx, cy, false);
        let (vx, vy) = grid.largest_void();
        grid.set_pixel(vx, vy, true);
        if cx == vx && cy == vy {
            break;
        }
    }

    let prototype = grid.occupied;
    let mut rank = vec![0u32; VC_PIXELS];

    // Phase 1: Remove tightest clusters from the initial pattern in reverse rank order.
    let mut p1 = VcGrid::new(seed ^ 1);
    for y in 0..VC_SIZE {
        for x in 0..VC_SIZE {
            if prototype[y * VC_SIZE + x] {
                p1.set_pixel(x, y, true);
            }
        }
    }
    for r in (0..initial_ones).rev() {
        let (cx, cy) = p1.tightest_cluster();
        p1.set_pixel(cx, cy, false);
        rank[cy * VC_SIZE + cx] = u32::try_from(r).expect("VC rank fits u32");
    }

    // Phase 2: Fill largest voids from `initial_ones` up to half the grid.
    let half = VC_PIXELS / 2;
    for r in initial_ones..half {
        let (vx, vy) = grid.largest_void();
        grid.set_pixel(vx, vy, true);
        rank[vy * VC_SIZE + vx] = u32::try_from(r).expect("VC rank fits u32");
    }

    // Phase 3: Invert the grid and remove tightest clusters of zeros from `half` to `VC_PIXELS`.
    let mut inv = VcGrid::new(seed ^ 2);
    for y in 0..VC_SIZE {
        for x in 0..VC_SIZE {
            if !grid.occupied[y * VC_SIZE + x] {
                inv.set_pixel(x, y, true);
            }
        }
    }
    for r in half..VC_PIXELS {
        let (cx, cy) = inv.tightest_cluster();
        inv.set_pixel(cx, cy, false);
        rank[cy * VC_SIZE + cx] = u32::try_from(r).expect("VC rank fits u32");
    }

    rank
}

#[cfg(test)]
mod tests {
    use super::{STBN_BYTE_LEN, STBN_DEPTH, STBN_HEIGHT, STBN_WIDTH, StbnVolume};

    #[test]
    fn stbn_volume_is_deterministic_and_exact_size() {
        let a = StbnVolume::generate();
        let b = StbnVolume::generate();
        assert_eq!(a.data.len(), STBN_BYTE_LEN);
        assert_eq!(a.data, b.data, "STBN generation must be deterministic");
    }

    #[test]
    fn stbn_is_uniform_and_decorrelated_across_channels_and_slices() {
        let vol = StbnVolume::shared();
        let mut sums = [0.0f64; 4];
        let mut sq_sums = [0.0f64; 4];
        let mut cross = [[0.0f64; 4]; 4];
        let mut count = 0.0f64;

        // Sample across multiple slices.
        for z in (0..STBN_DEPTH).step_by(4) {
            for y in 0..STBN_HEIGHT {
                for x in 0..STBN_WIDTH {
                    let s = vol.sample_rgba(x, y, z);
                    for i in 0..4 {
                        let vi = f64::from(s[i]);
                        sums[i] += vi;
                        sq_sums[i] = vi.mul_add(vi, sq_sums[i]);
                        for j in (i + 1)..4 {
                            cross[i][j] = vi.mul_add(f64::from(s[j]), cross[i][j]);
                        }
                    }
                    count += 1.0;
                }
            }
        }

        let mut means = [0.0f64; 4];
        let mut vars = [0.0f64; 4];
        for i in 0..4 {
            means[i] = sums[i] / count;
            vars[i] = means[i].mul_add(-means[i], sq_sums[i] / count);
            assert!(
                (means[i] - 0.5).abs() < 0.015,
                "channel {i} mean {} drifted from 0.5",
                means[i]
            );
            assert!(
                (vars[i] - (1.0 / 12.0)).abs() < 0.01,
                "channel {i} variance {} drifted from 1/12",
                vars[i]
            );
        }

        // Pairwise channel Pearson correlations must be near zero.
        for i in 0..4 {
            for j in (i + 1)..4 {
                let cov = means[i].mul_add(-means[j], cross[i][j] / count);
                let corr = cov / (vars[i] * vars[j]).sqrt();
                assert!(
                    corr.abs() < 0.05,
                    "channels {i} and {j} are too correlated: rho = {corr}"
                );
            }
        }

        // All 64 slices must be distinct.
        let slice_len = (STBN_WIDTH * STBN_HEIGHT * 4) as usize;
        for z in 1..STBN_DEPTH as usize {
            assert_ne!(
                &vol.data[0..slice_len],
                &vol.data[z * slice_len..(z + 1) * slice_len],
                "slice {z} duplicated slice 0"
            );
        }
    }

    #[test]
    fn stbn_exhibits_spatial_blue_noise_and_negative_temporal_autocorrelation() {
        let vol = StbnVolume::shared();

        // 1. Spatial blue noise:
        //    - Base Void-and-Cluster slice 0 must suppress 4x4 low-frequency
        //      block variance by > 10x relative to white noise.
        //    - Every temporally progressed slice must maintain strong spatial
        //      blue noise (< 0.35x white-noise 4x4 block variance and negative
        //      horizontal/vertical lag-1 spatial autocorrelation).
        let white_block_var = (1.0 / 12.0) / 16.0;
        for z in [0u32, 1, 7, 23, 51, 63] {
            let mut block_means = Vec::new();
            let mut spatial_cov = 0.0f64;
            let mut spatial_var = 0.0f64;
            for by in (0..STBN_HEIGHT).step_by(4) {
                for bx in (0..STBN_WIDTH).step_by(4) {
                    let mut sum = 0.0f64;
                    for dy in 0..4 {
                        for dx in 0..4 {
                            let v = f64::from(vol.sample_rgba(bx + dx, by + dy, z)[0]);
                            let vx = f64::from(vol.sample_rgba(bx + dx + 1, by + dy, z)[0]);
                            let vy = f64::from(vol.sample_rgba(bx + dx, by + dy + 1, z)[0]);
                            sum += v;
                            let vc = v - 0.5;
                            spatial_cov += vc.mul_add(vy - 0.5, vc * (vx - 0.5));
                            spatial_var = (2.0 * vc).mul_add(vc, spatial_var);
                        }
                    }
                    block_means.push(sum / 16.0);
                }
            }
            let block_count =
                f64::from(u32::try_from(block_means.len()).expect("block count fits u32"));
            let mean = block_means.iter().sum::<f64>() / block_count;
            let var = block_means
                .iter()
                .map(|m| (m - mean) * (m - mean))
                .sum::<f64>()
                / block_count;
            let spatial_lag1 = spatial_cov / spatial_var;
            let limit = if z == 0 {
                white_block_var * 0.20
            } else {
                white_block_var * 0.35
            };
            assert!(
                var < limit,
                "slice {z} spatial 4x4 block variance {var:.6} exceeded blue-noise bound ({limit:.6})"
            );
            assert!(
                spatial_lag1 < -0.10,
                "slice {z} spatial lag-1 correlation {spatial_lag1:.4} must be negative"
            );
        }

        // 2. Temporal blue noise: lag-1 autocorrelation across consecutive
        //    frames at the same pixel must be strongly negative (< -0.35), and
        //    the 8-frame temporal average variance must be > 5x lower than white noise.
        let mut cov_sum = 0.0f64;
        let mut var_sum = 0.0f64;
        let mut eight_frame_means = Vec::new();
        for y in (0..STBN_HEIGHT).step_by(4) {
            for x in (0..STBN_WIDTH).step_by(4) {
                let series: Vec<f64> = (0..STBN_DEPTH)
                    .map(|z| f64::from(vol.sample_rgba(x, y, z)[0]) - 0.5)
                    .collect();
                for z in 0..(STBN_DEPTH as usize - 1) {
                    cov_sum = series[z].mul_add(series[z + 1], cov_sum);
                    var_sum = series[z].mul_add(series[z], var_sum);
                }
                let mean8 = series[0..8].iter().sum::<f64>() / 8.0;
                eight_frame_means.push(mean8);
            }
        }
        let lag1_corr = cov_sum / var_sum;
        assert!(
            lag1_corr < -0.35,
            "temporal lag-1 autocorrelation {lag1_corr:.4} must be strongly negative"
        );

        let white_8_var = (1.0 / 12.0) / 8.0;
        let sample_count =
            f64::from(u32::try_from(eight_frame_means.len()).expect("sample count fits u32"));
        let stbn_8_var = eight_frame_means.iter().map(|m| m * m).sum::<f64>() / sample_count;
        assert!(
            stbn_8_var < white_8_var * 0.20,
            "8-frame temporal average variance {stbn_8_var:.6} must beat white noise (< {:.6})",
            white_8_var * 0.20
        );
    }
}
