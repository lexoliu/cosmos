//! Compute-only render graph, zero-allocation DRS texture pool, STBN sampling,
//! temporal-spatial denoising, `ComputeTAAU`, and headless frame readback.

#[cfg(all(target_os = "macos", feature = "metalfx"))]
#[allow(unsafe_code)]
mod metalfx;

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable, cast_slice};
use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord};
use cosmos_core::voxel::MaterialId;
use wgpu::util::DeviceExt as _;

use crate::arena::{ArenaError, ArenaFlushStats, GpuSceneArena};
use crate::atmosphere::{AtmosphereSystem, PlanetAtmosphereConfig, WeatherTexel};
use crate::drs::{
    BodyMotionRegion, DrsFrameControl, FrameTimestampSpan, GpuFrameTimer, halton_jitter,
    sharpen_for_scale,
};
use crate::dynamic_bodies::{
    DynamicBodyError, DynamicBodyFlushStats, DynamicBodyTransform, GpuDynamicBodyManager,
};
use crate::impostor::PlanetImpostorGpu;
use crate::kulla_conty::KullaContyLut;
use crate::material_gpu::MaterialGpu;
use crate::particles::{ParticleEmitterRequest, ParticleSystem};
use crate::platform::UpscalerBackend;
use crate::probe::{InteractionProbe, ProbeReadback};
use crate::reference::{LinearHdrImage, ReferenceCamera, ReferenceConfig, ReferenceRenderer};
use crate::restir::{
    DEFAULT_DI_INITIAL_CANDIDATES, DEFAULT_DI_MAX_TEMPORAL_M, DEFAULT_GI_MAX_TEMPORAL_M,
    DiReservoirGpu, GiReservoirGpu, GpuLightTable, RestirParams,
};
use crate::s64::S64;
use crate::shader::{resolve_includes, sources};
use crate::stbn::StbnTexture;
use crate::upscale::{ComputeTAAU, TemporalUpscaleInputs, TemporalUpscaler};
use crate::{DynamicResolutionController, GpuContext, QualityTier, RenderScale};

/// Minimum allowed vertical camera field of view in degrees.
pub const MIN_CAMERA_FOV_DEGREES: f32 = 60.0;
/// Maximum allowed vertical camera field of view in degrees.
pub const MAX_CAMERA_FOV_DEGREES: f32 = 120.0;
/// Default vertical camera field of view in degrees (~108.9 deg).
pub const DEFAULT_CAMERA_FOV_DEGREES: f32 = (2.0_f32 * 0.95).to_degrees();

const IN_GAME_PRESET: u32 = 1;
const LARGE_VOXEL_PRESET: u32 = 2;

const fn is_scene_preset(preset: u32) -> bool {
    preset == IN_GAME_PRESET || preset == LARGE_VOXEL_PRESET
}

/// Iterations the a-trous filter is allocated for. The highest tier's count --
/// buffers are made once at this size so a quality change is a uniform write
/// rather than an allocation.
const MAX_DENOISE_PASSES: u32 = QualityTier::HIGH.denoise_passes;
/// Maximum bloom pyramid depth allocated once in the fixed DRS texture pool
/// (`4` used on Standard, `6` on High per Spec 05).
const MAX_BLOOM_MIPS: usize = 6;
const DEFAULT_WATER_MATERIAL_ID: u32 = 5;
const DEFAULT_DELTA_TIME_S: f32 = 1.0 / 60.0;
const EXPOSURE_HISTOGRAM_BINS: usize = 64;

/// Mirrors `Params` in `assets/shaders/common/types.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct Params {
    width: u32,
    height: u32,
    preset: u32,
    frame_index: u32,
    exposure: f32,
    shadow_taps: u32,
    denoise_passes: u32,
    motion_stride_words: u32,
    camera_x: i32,
    camera_y: i32,
    camera_z: i32,
    history_valid: u32,
    /// Sub-voxel eye offset from the voxel above. Kept separate from the
    /// integer part so precision does not decay with distance from the origin.
    camera_frac_x: f32,
    camera_frac_y: f32,
    camera_frac_z: f32,
    reflection_bounces: u32,
    camera_yaw: f32,
    camera_pitch: f32,
    camera_fov_degrees: f32,
    delta_time_s: f32,
    sun_dir_x: f32,
    sun_dir_y: f32,
    sun_dir_z: f32,
    time_s: f32,
    jitter_x: f32,
    jitter_y: f32,
    prev_jitter_x: f32,
    prev_jitter_y: f32,
    prev_camera_x: i32,
    prev_camera_y: i32,
    prev_camera_z: i32,
    prev_width: u32,
    prev_camera_frac_x: f32,
    prev_camera_frac_y: f32,
    prev_camera_frac_z: f32,
    prev_height: u32,
    prev_camera_yaw: f32,
    prev_camera_pitch: f32,
    prev_camera_fov_degrees: f32,
    cloud_steps: u32,
    water_material_id: u32,
    wind_x: f32,
    wind_z: f32,
    wind_strength: f32,
    target_voxel_x: i32,
    target_voxel_y: i32,
    target_voxel_z: i32,
    target_voxel_active: u32,
    pub(crate) local_up: [f32; 3],
    wind_y: f32,
}

impl Params {
    pub(crate) const fn for_reference(
        width: u32,
        height: u32,
        camera: &ReferenceCamera,
        exposure: f32,
    ) -> Self {
        Self {
            width,
            height,
            preset: IN_GAME_PRESET,
            frame_index: 0,
            exposure,
            shadow_taps: 1,
            denoise_passes: 0,
            motion_stride_words: 0,
            camera_x: camera.origin[0],
            camera_y: camera.origin[1],
            camera_z: camera.origin[2],
            history_valid: 0,
            camera_frac_x: camera.offset[0],
            camera_frac_y: camera.offset[1],
            camera_frac_z: camera.offset[2],
            reflection_bounces: QualityTier::HIGH.reflection_bounces,
            camera_yaw: camera.yaw_radians,
            camera_pitch: camera.pitch_radians,
            camera_fov_degrees: camera.fov_degrees,
            delta_time_s: DEFAULT_DELTA_TIME_S,
            sun_dir_x: camera.sun_direction[0],
            sun_dir_y: camera.sun_direction[1],
            sun_dir_z: camera.sun_direction[2],
            time_s: 0.0,
            jitter_x: 0.0,
            jitter_y: 0.0,
            prev_jitter_x: 0.0,
            prev_jitter_y: 0.0,
            prev_camera_x: camera.origin[0],
            prev_camera_y: camera.origin[1],
            prev_camera_z: camera.origin[2],
            prev_width: width,
            prev_camera_frac_x: camera.offset[0],
            prev_camera_frac_y: camera.offset[1],
            prev_camera_frac_z: camera.offset[2],
            prev_height: height,
            prev_camera_yaw: camera.yaw_radians,
            prev_camera_pitch: camera.pitch_radians,
            prev_camera_fov_degrees: camera.fov_degrees,
            cloud_steps: QualityTier::HIGH.cloud_steps,
            water_material_id: DEFAULT_WATER_MATERIAL_ID,
            wind_x: 0.0,
            wind_z: 0.0,
            wind_strength: 0.0,
            target_voxel_x: 0,
            target_voxel_y: 0,
            target_voxel_z: 0,
            // Bit 0 = selection outline (off in reference), bit 1 = allow dynamic bodies.
            target_voxel_active: 2,
            local_up: [0.0, 1.0, 0.0],
            wind_y: 0.0,
        }
    }
}

/// Mirrors `DenoiseParams` in `assets/shaders/denoise.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DenoiseParams {
    stride: i32,
    /// `0` = temporal reprojection + disocclusion clamp, `1` = à-trous spatial.
    mode: u32,
    _pad0: u32,
    _pad1: u32,
}

impl DenoiseParams {
    const fn temporal() -> Self {
        Self {
            stride: 0,
            mode: 0,
            _pad0: 0,
            _pad1: 0,
        }
    }

    /// Spatial à-trous stride for iteration `pass` (`1, 2, 4, 8, 16`).
    const fn for_pass(pass: u32) -> Self {
        Self {
            stride: 1 << pass,
            mode: 1,
            _pad0: 0,
            _pad1: 0,
        }
    }
}

/// Mirrors `BloomMipParams` in `bloom_downsample.wgsl` and `bloom_upsample.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BloomMipParams {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct UpscaleParams {
    render_width: u32,
    render_height: u32,
    output_width: u32,
    output_height: u32,
    output_bytes_per_row: u32,
    _padding: [u32; 3],
}

/// Tightly packed 8-bit sRGB RGB frame read back from an 8-bit presenter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresentedRgbFrame {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Interleaved RGB bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
}

/// Raw surface-format output buffer read back from the present upscale pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresentedSurfaceBytes {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Bytes per pixel (4 for 8-bit sRGB, 8 for `Rgba16Float`).
    pub bytes_per_pixel: u32,
    /// Padded row stride in bytes aligned to `COPY_BYTES_PER_ROW_ALIGNMENT`.
    pub bytes_per_row: u32,
    /// Raw surface bytes (`bytes_per_row * height`).
    pub bytes: Vec<u8>,
}

/// Linear scRGB HDR frame decoded from an `Rgba16Float` surface readback.
#[derive(Debug, Clone, PartialEq)]
pub struct PresentedHdrFrame {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Decoded linear scRGB RGBA float pixels (`width * height`).
    pub rgba: Vec<[f32; 4]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FormatKind {
    Bgra8Srgb,
    Rgba8Srgb,
    Rgba16Float,
}

impl FormatKind {
    fn from_surface_format(format: wgpu::TextureFormat) -> Self {
        match format {
            wgpu::TextureFormat::Rgba16Float => Self::Rgba16Float,
            wgpu::TextureFormat::Bgra8UnormSrgb => Self::Bgra8Srgb,
            wgpu::TextureFormat::Rgba8UnormSrgb => Self::Rgba8Srgb,
            other => panic!("unsupported surface format for compute presenter: {other:?}"),
        }
    }

    const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Bgra8Srgb | Self::Rgba8Srgb => 4,
            Self::Rgba16Float => 8,
        }
    }

    const fn render_texture_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Bgra8Srgb | Self::Rgba8Srgb => wgpu::TextureFormat::Rgba8Unorm,
            Self::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
        }
    }
}

/// Per-pass GPU timestamp recorder used only by [`ComputePresenter::profile_pass_timings`].
struct PassTimestampRecorder {
    query_set: wgpu::QuerySet,
    labels: Vec<String>,
}

impl PassTimestampRecorder {
    const MAX_PASSES: u32 = 64;

    fn new(device: &wgpu::Device) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("cosmos pass profiler queries"),
            ty: wgpu::QueryType::Timestamp,
            count: Self::MAX_PASSES * 2,
        });
        Self {
            query_set,
            labels: Vec::with_capacity(Self::MAX_PASSES as usize),
        }
    }

    fn next_writes(&mut self, label: &str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let pass_idx = u32::try_from(self.labels.len()).ok()?;
        if pass_idx >= Self::MAX_PASSES {
            return None;
        }
        self.labels.push(label.to_owned());
        let base = pass_idx * 2;
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: Some(base + 1),
        })
    }

    fn finish_and_read(
        self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: wgpu::CommandEncoder,
    ) -> Vec<(String, f32)> {
        let count = u32::try_from(self.labels.len()).unwrap_or(0) * 2;
        if count == 0 {
            return Vec::new();
        }
        let bytes = u64::from(count) * 8;
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cosmos pass profiler resolve"),
            size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cosmos pass profiler readback"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.resolve_query_set(&self.query_set, 0..count, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, bytes);
        queue.submit(Some(encoder.finish()));

        let (tx, rx) = flume::bounded(1);
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll pass profiler");
        rx.recv()
            .expect("pass profiler channel")
            .expect("pass profiler map");

        let period_ns = f64::from(queue.get_timestamp_period());
        let view = readback.slice(..).get_mapped_range();
        let ticks: &[u64] = bytemuck::cast_slice(&view);
        let mut out = Vec::with_capacity(self.labels.len());
        for (i, label) in self.labels.into_iter().enumerate() {
            let dt = ticks[i * 2 + 1].saturating_sub(ticks[i * 2]);
            #[expect(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            let ms = ((dt as f64 * period_ns) / 1_000_000.0) as f32;
            out.push((label, ms));
        }
        drop(view);
        readback.unmap();
        out
    }
}

/// Active DRS sub-viewport dimensions derived from `(render_width, render_height)`.
#[derive(Debug, Clone, Copy)]
struct ActiveSubExtents {
    full: (u32, u32),
    half: (u32, u32),
    quarter: (u32, u32),
    bloom_mips: [(u32, u32); MAX_BLOOM_MIPS],
}

impl ActiveSubExtents {
    fn from_render(render_width: u32, render_height: u32) -> Self {
        let w = render_width.max(1);
        let h = render_height.max(1);
        let half = ((w / 2).max(1), (h / 2).max(1));
        let mut bloom_mips = [(1, 1); MAX_BLOOM_MIPS];
        bloom_mips[0] = half;
        for i in 1..MAX_BLOOM_MIPS {
            bloom_mips[i] = (
                (bloom_mips[i - 1].0 / 2).max(1),
                (bloom_mips[i - 1].1 / 2).max(1),
            );
        }
        Self {
            full: (w, h),
            half,
            quarter: bloom_mips[1],
            bloom_mips,
        }
    }
}

/// Fixed render-graph texture pool pre-allocated once at maximum dimensions.
///
/// DRS adjustments up to native resolution dispatch over active sub-viewports
/// inside these textures without destroying or reallocating any GPU texture.
#[derive(Debug)]
struct GraphTextures {
    allocated_width: u32,
    allocated_height: u32,
    /// Ping-pong current/previous `position_depth` (`rgba32float`).
    pos_depth_views: [wgpu::TextureView; 2],
    /// Ping-pong current/previous `normal_material` (`rgba32uint`).
    normal_material_views: [wgpu::TextureView; 2],
    /// Packed `rg16float` (`pack2x16float`) motion vector staging buffer copied
    /// via DMA into `motion` each frame so `raymarch.wgsl` stays core WGSL.
    motion_pack: wgpu::Buffer,
    motion_bytes_per_row: u32,
    /// Genuine `Rg16Float` screen-space motion vector attachment.
    motion: wgpu::Texture,
    motion_view: wgpu::TextureView,
    shadow_mask_view: wgpu::TextureView,
    di_out: wgpu::Texture,
    di_out_view: wgpu::TextureView,
    /// Ping-pong per-32x32-tile active emissive mask (`r32uint` texture) cleared
    /// before `restir_di_temporal`, read from previous frame by `restir_di_temporal`,
    /// and checked from current frame by `restir_di_spatial`.
    di_active_tiles: [wgpu::Texture; 2],
    di_active_tiles_views: [wgpu::TextureView; 2],
    di_active_tiles_zero: wgpu::Buffer,
    di_active_tiles_bytes_per_row: u32,
    di_active_tiles_dims: (u32, u32),
    di_reservoirs: [wgpu::Buffer; 2],
    di_reservoirs_temp: wgpu::Buffer,
    gi_reservoirs: [wgpu::Buffer; 2],
    gi_reservoirs_temp: wgpu::Buffer,
    hdr_a_view: wgpu::TextureView,
    hdr_b_view: wgpu::TextureView,
    hdr_c_view: wgpu::TextureView,
    bloom_down_views: [wgpu::TextureView; MAX_BLOOM_MIPS],
    bloom_up_views: [wgpu::TextureView; MAX_BLOOM_MIPS - 1],
    gi_view: wgpu::TextureView,
    /// Ping-pong temporally accumulated GI (`rgba16float`, alpha = sample count).
    gi_history_views: [wgpu::TextureView; 2],
    /// Spatially denoised GI read by `shade.wgsl`.
    gi_denoised_view: wgpu::TextureView,
    reflect_view: wgpu::TextureView,
    /// Ping-pong temporally accumulated reflections (`rgba16float`).
    reflect_history_views: [wgpu::TextureView; 2],
    /// Spatially denoised reflections read by `shade.wgsl`.
    reflect_denoised_view: wgpu::TextureView,
    /// Ping-pong packed half-resolution `(normal.xyz, depth)` (`rgba16float`) shared
    /// by `gi_temporal`, `gi_spatial`, `denoise`, and `shade` (4x less G-buffer bandwidth).
    half_nd_views: [wgpu::TextureView; 2],
    /// Cached procedural `(albedo * 0.5, roughness)` (`rgba8unorm`) written by
    /// `restir_di_spatial` so `shade.wgsl` skips duplicate procedural evaluation.
    surface_cache_view: wgpu::TextureView,
    /// Half-resolution subsurface scattering radiance (`rgba16float`) read by `shade.wgsl`.
    sss_view: wgpu::TextureView,
    vol_view: wgpu::TextureView,
    _pos_depth: [wgpu::Texture; 2],
    _normal_material: [wgpu::Texture; 2],
    _half_nd: [wgpu::Texture; 2],
    _surface_cache: wgpu::Texture,
    _shadow_mask: wgpu::Texture,
    hdr_a: wgpu::Texture,
    hdr_b: wgpu::Texture,
    hdr_c: wgpu::Texture,
    _bloom_down: [wgpu::Texture; MAX_BLOOM_MIPS],
    bloom_up: [wgpu::Texture; MAX_BLOOM_MIPS - 1],
    gi: wgpu::Texture,
    _gi_history: [wgpu::Texture; 2],
    gi_denoised: wgpu::Texture,
    reflect: wgpu::Texture,
    _reflect_history: [wgpu::Texture; 2],
    reflect_denoised: wgpu::Texture,
    sss: wgpu::Texture,
    vol: wgpu::Texture,
}

impl GraphTextures {
    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "explicit fixed-pool ping-pong texture declarations mirror the compute graph"
    )]
    fn new(device: &wgpu::Device, max_width: u32, max_height: u32) -> Self {
        let width = max_width.max(1);
        let height = max_height.max(1);
        let storage_sampled = wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;
        let make = |label: &str, format: wgpu::TextureFormat, w: u32, h: u32| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w.max(1),
                    height: h.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: storage_sampled,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (pd_a, pd_a_view) = make(
            "graph pos_depth a",
            wgpu::TextureFormat::Rgba32Float,
            width,
            height,
        );
        let (pd_b, pd_b_view) = make(
            "graph pos_depth b",
            wgpu::TextureFormat::Rgba32Float,
            width,
            height,
        );
        let (nm_a, nm_a_view) = make(
            "graph normal_material a",
            wgpu::TextureFormat::Rgba32Uint,
            width,
            height,
        );
        let (nm_b, nm_b_view) = make(
            "graph normal_material b",
            wgpu::TextureFormat::Rgba32Uint,
            width,
            height,
        );

        let motion_bytes_per_row = align_to(width * 4, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let motion_pack = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("graph motion pack"),
            size: u64::from(motion_bytes_per_row) * u64::from(height),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let motion = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("graph motion rg16float"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let motion_view = motion.create_view(&wgpu::TextureViewDescriptor::default());

        let (shadow_mask, shadow_mask_view) = make(
            "graph shadow_mask",
            wgpu::TextureFormat::Rgba16Float,
            width,
            height,
        );
        let (di_out, di_out_view) = make(
            "graph restir di_out",
            wgpu::TextureFormat::Rgba16Float,
            width,
            height,
        );
        let di_tiles_w = width.div_ceil(32).max(1);
        let di_tiles_h = height.div_ceil(32).max(1);
        let (di_active_tiles_a, di_active_tiles_a_view) = make(
            "graph restir_di active tiles a",
            wgpu::TextureFormat::R32Uint,
            di_tiles_w,
            di_tiles_h,
        );
        let (di_active_tiles_b, di_active_tiles_b_view) = make(
            "graph restir_di active tiles b",
            wgpu::TextureFormat::R32Uint,
            di_tiles_w,
            di_tiles_h,
        );
        let di_active_tiles_bytes_per_row =
            align_to(di_tiles_w * 4, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let di_active_tiles_zero = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("graph restir_di active tiles zero"),
            size: u64::from(di_active_tiles_bytes_per_row) * u64::from(di_tiles_h),
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let di_res_bytes = (u64::from(width) * u64::from(height)).max(1)
            * std::mem::size_of::<DiReservoirGpu>() as u64;
        let make_res_buf = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let di_reservoirs = [
            make_res_buf("graph di reservoirs a", di_res_bytes),
            make_res_buf("graph di reservoirs b", di_res_bytes),
        ];
        let di_reservoirs_temp = make_res_buf("graph di reservoirs temp", di_res_bytes);
        let (hdr_a, hdr_a_view) = make(
            "graph hdr_a",
            wgpu::TextureFormat::Rgba16Float,
            width,
            height,
        );
        let (hdr_b, hdr_b_view) = make(
            "graph hdr_b",
            wgpu::TextureFormat::Rgba16Float,
            width,
            height,
        );
        let (hdr_c, hdr_c_view) = make(
            "graph hdr_c",
            wgpu::TextureFormat::Rgba16Float,
            width,
            height,
        );
        let mip0_w = (width / 2).max(1);
        let mip0_h = (height / 2).max(1);
        let gi_res_bytes = (u64::from(mip0_w) * u64::from(mip0_h)).max(1)
            * std::mem::size_of::<GiReservoirGpu>() as u64;
        let gi_reservoirs = [
            make_res_buf("graph gi reservoirs a", gi_res_bytes),
            make_res_buf("graph gi reservoirs b", gi_res_bytes),
        ];
        let gi_reservoirs_temp = make_res_buf("graph gi reservoirs temp", gi_res_bytes);
        let mut mip_dims = [(1u32, 1u32); MAX_BLOOM_MIPS];
        mip_dims[0] = (mip0_w, mip0_h);
        for i in 1..MAX_BLOOM_MIPS {
            mip_dims[i] = (
                (mip_dims[i - 1].0 / 2).max(1),
                (mip_dims[i - 1].1 / 2).max(1),
            );
        }
        let bloom_down_pairs: [(wgpu::Texture, wgpu::TextureView); MAX_BLOOM_MIPS] =
            std::array::from_fn(|i| {
                make(
                    &format!("graph bloom_mip{i}"),
                    wgpu::TextureFormat::Rgba16Float,
                    mip_dims[i].0,
                    mip_dims[i].1,
                )
            });
        let bloom_up_pairs: [(wgpu::Texture, wgpu::TextureView); MAX_BLOOM_MIPS - 1] =
            std::array::from_fn(|i| {
                make(
                    &format!("graph bloom_up{i}"),
                    wgpu::TextureFormat::Rgba16Float,
                    mip_dims[i].0,
                    mip_dims[i].1,
                )
            });
        let mut down_iter = bloom_down_pairs.into_iter();
        let mut bloom_down_tex = Vec::with_capacity(MAX_BLOOM_MIPS);
        let mut bloom_down_views_vec = Vec::with_capacity(MAX_BLOOM_MIPS);
        for (tex, view) in &mut down_iter {
            bloom_down_tex.push(tex);
            bloom_down_views_vec.push(view);
        }
        let bloom_down: [wgpu::Texture; MAX_BLOOM_MIPS] =
            bloom_down_tex.try_into().expect("bloom down textures len");
        let bloom_down_views: [wgpu::TextureView; MAX_BLOOM_MIPS] = bloom_down_views_vec
            .try_into()
            .expect("bloom down views len");

        let mut up_iter = bloom_up_pairs.into_iter();
        let mut bloom_up_tex = Vec::with_capacity(MAX_BLOOM_MIPS - 1);
        let mut bloom_up_views_vec = Vec::with_capacity(MAX_BLOOM_MIPS - 1);
        for (tex, view) in &mut up_iter {
            bloom_up_tex.push(tex);
            bloom_up_views_vec.push(view);
        }
        let bloom_up: [wgpu::Texture; MAX_BLOOM_MIPS - 1] =
            bloom_up_tex.try_into().expect("bloom up textures len");
        let bloom_up_views: [wgpu::TextureView; MAX_BLOOM_MIPS - 1] =
            bloom_up_views_vec.try_into().expect("bloom up views len");
        let (gi, gi_view) = make("graph gi", wgpu::TextureFormat::Rgba16Float, mip0_w, mip0_h);
        let (gi_hist_a, gi_hist_a_view) = make(
            "graph gi history a",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (gi_hist_b, gi_hist_b_view) = make(
            "graph gi history b",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (gi_denoised, gi_denoised_view) = make(
            "graph gi denoised",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (reflect_tex, reflect_view) = make(
            "graph reflect",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (reflect_hist_a, reflect_hist_a_view) = make(
            "graph reflect history a",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (reflect_hist_b, reflect_hist_b_view) = make(
            "graph reflect history b",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (reflect_denoised, reflect_denoised_view) = make(
            "graph reflect denoised",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (half_nd_a, half_nd_a_view) = make(
            "graph half normal depth a",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (half_nd_b, half_nd_b_view) = make(
            "graph half normal depth b",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (surface_cache, surface_cache_view) = make(
            "graph surface cache",
            wgpu::TextureFormat::Rg32Uint,
            width,
            height,
        );
        let (sss, sss_view) = make(
            "graph sss",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (vol, vol_view) = make(
            "graph volumetric",
            wgpu::TextureFormat::Rgba16Float,
            (mip0_w / 2).max(1),
            (mip0_h / 2).max(1),
        );
        Self {
            allocated_width: width,
            allocated_height: height,
            pos_depth_views: [pd_a_view, pd_b_view],
            normal_material_views: [nm_a_view, nm_b_view],
            motion_pack,
            motion_bytes_per_row,
            motion,
            motion_view,
            shadow_mask_view,
            di_out,
            di_out_view,
            di_active_tiles: [di_active_tiles_a, di_active_tiles_b],
            di_active_tiles_views: [di_active_tiles_a_view, di_active_tiles_b_view],
            di_active_tiles_zero,
            di_active_tiles_bytes_per_row,
            di_active_tiles_dims: (di_tiles_w, di_tiles_h),
            di_reservoirs,
            di_reservoirs_temp,
            gi_reservoirs,
            gi_reservoirs_temp,
            hdr_a_view,
            hdr_b_view,
            hdr_c_view,
            bloom_down_views,
            bloom_up_views,
            gi_view,
            gi_history_views: [gi_hist_a_view, gi_hist_b_view],
            gi_denoised_view,
            reflect_view,
            reflect_history_views: [reflect_hist_a_view, reflect_hist_b_view],
            reflect_denoised_view,
            half_nd_views: [half_nd_a_view, half_nd_b_view],
            surface_cache_view,
            sss_view,
            vol_view,
            _pos_depth: [pd_a, pd_b],
            _normal_material: [nm_a, nm_b],
            _half_nd: [half_nd_a, half_nd_b],
            _surface_cache: surface_cache,
            _shadow_mask: shadow_mask,
            hdr_a,
            hdr_b,
            hdr_c,
            _bloom_down: bloom_down,
            bloom_up,
            gi,
            _gi_history: [gi_hist_a, gi_hist_b],
            gi_denoised,
            reflect: reflect_tex,
            _reflect_history: [reflect_hist_a, reflect_hist_b],
            reflect_denoised,
            sss,
            vol,
        }
    }
}

#[derive(Debug)]
struct GraphPipelines {
    raymarch: wgpu::ComputePipeline,
    raymarch_layout: wgpu::BindGroupLayout,
    shadow: wgpu::ComputePipeline,
    shadow_1tap: wgpu::ComputePipeline,
    shadow_layout: wgpu::BindGroupLayout,
    restir_di_temporal: wgpu::ComputePipeline,
    restir_di_temporal_layout: wgpu::BindGroupLayout,
    restir_di_spatial: wgpu::ComputePipeline,
    restir_di_spatial_layout: wgpu::BindGroupLayout,
    shade: wgpu::ComputePipeline,
    shade_layout: wgpu::BindGroupLayout,
    gi_temporal: wgpu::ComputePipeline,
    gi_temporal_checker: wgpu::ComputePipeline,
    gi_temporal_reproject: wgpu::ComputePipeline,
    gi_temporal_layout: wgpu::BindGroupLayout,
    gi_spatial: wgpu::ComputePipeline,
    gi_spatial_layout: wgpu::BindGroupLayout,
    denoise_temporal: wgpu::ComputePipeline,
    denoise_spatial: wgpu::ComputePipeline,
    denoise_layout: wgpu::BindGroupLayout,
    reflect: wgpu::ComputePipeline,
    reflect_layout: wgpu::BindGroupLayout,
    sss: wgpu::ComputePipeline,
    sss_layout: wgpu::BindGroupLayout,
    water: wgpu::ComputePipeline,
    water_layout: wgpu::BindGroupLayout,
    volumetric: wgpu::ComputePipeline,
    volumetric_layout: wgpu::BindGroupLayout,
    atmosphere: wgpu::ComputePipeline,
    atmosphere_layout: wgpu::BindGroupLayout,
    clouds: wgpu::ComputePipeline,
    clouds_layout: wgpu::BindGroupLayout,
    bloom_extract: wgpu::ComputePipeline,
    bloom_extract_layout: wgpu::BindGroupLayout,
    bloom_downsample: wgpu::ComputePipeline,
    bloom_downsample_layout: wgpu::BindGroupLayout,
    bloom_upsample: wgpu::ComputePipeline,
    bloom_upsample_layout: wgpu::BindGroupLayout,
    exposure_histogram: wgpu::ComputePipeline,
    exposure_histogram_layout: wgpu::BindGroupLayout,
    exposure: wgpu::ComputePipeline,
    exposure_layout: wgpu::BindGroupLayout,
    composite: wgpu::ComputePipeline,
    composite_layout: wgpu::BindGroupLayout,
}

impl GraphPipelines {
    #[expect(
        clippy::too_many_lines,
        reason = "explicit bind-group layouts mirror WGSL shader bindings"
    )]
    fn new(device: &wgpu::Device, format_kind: FormatKind) -> Self {
        let raymarch_shader = make_shader(device, "raymarch.wgsl", sources::RAYMARCH_WGSL);
        let shadow_shader = make_shader(device, "shadow.wgsl", sources::SHADOW_WGSL);
        let restir_di_shader = make_shader(device, "restir_di.wgsl", sources::RESTIR_DI_WGSL);
        let shade_shader = make_shader(device, "shade.wgsl", sources::SHADE_WGSL);
        let gi_shader = make_shader(device, "gi.wgsl", sources::GI_WGSL);
        let denoise_shader = make_shader(device, "denoise.wgsl", sources::DENOISE_WGSL);
        let reflect_shader = make_shader(device, "reflect.wgsl", sources::REFLECT_WGSL);
        let sss_shader = make_shader(device, "sss.wgsl", sources::SSS_WGSL);
        let water_shader = make_shader(device, "water.wgsl", sources::WATER_WGSL);
        let volumetric_shader = make_shader(device, "volumetric.wgsl", sources::VOLUMETRIC_WGSL);
        let atmosphere_shader = make_shader(device, "atmosphere.wgsl", sources::ATMOSPHERE_WGSL);
        let clouds_shader = make_shader(device, "clouds.wgsl", sources::CLOUDS_WGSL);
        let bloom_extract_shader = make_shader(device, "bloom.wgsl", sources::BLOOM_WGSL);
        let bloom_downsample_shader = make_shader(
            device,
            "bloom_downsample.wgsl",
            sources::BLOOM_DOWNSAMPLE_WGSL,
        );
        let bloom_upsample_shader =
            make_shader(device, "bloom_upsample.wgsl", sources::BLOOM_UPSAMPLE_WGSL);
        let exposure_shader = make_shader(device, "exposure.wgsl", sources::EXPOSURE_WGSL);
        let (composite_label, composite_src) = match format_kind {
            FormatKind::Bgra8Srgb | FormatKind::Rgba8Srgb => {
                ("composite.wgsl", sources::COMPOSITE_WGSL)
            }
            FormatKind::Rgba16Float => ("composite_rgba16f.wgsl", sources::COMPOSITE_RGBA16F_WGSL),
        };
        let composite_shader = make_shader(device, composite_label, composite_src);

        let raymarch_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph raymarch bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                storage_buffer_entry(2, false),
                storage_texture_entry(3, wgpu::TextureFormat::Rgba32Float),
                storage_texture_entry(4, wgpu::TextureFormat::Rgba32Uint),
                storage_buffer_entry(5, false),
                storage_buffer_entry(6, true),
                storage_buffer_entry(15, true),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
            ],
        });
        let raymarch = make_pipeline(device, "graph raymarch", &raymarch_layout, &raymarch_shader);

        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph shadow bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                storage_texture_entry(3, wgpu::TextureFormat::Rgba16Float),
                texture_entry(4, wgpu::TextureSampleType::Uint),
                texture_3d_entry(14),
                storage_buffer_entry(15, true),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
            ],
        });
        let shadow = make_pipeline(device, "graph shadow", &shadow_layout, &shadow_shader);
        let shadow_1tap = make_pipeline_entry(
            device,
            "graph shadow_1tap",
            &shadow_layout,
            &shadow_shader,
            "main_1tap",
        );

        let restir_di_temporal_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("graph restir_di temporal bgl"),
                entries: &[
                    uniform_buffer_entry(0),
                    storage_buffer_entry(1, true),
                    texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(3, wgpu::TextureSampleType::Uint),
                    texture_entry(4, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(5, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(6, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(7, wgpu::TextureSampleType::Uint),
                    uniform_buffer_entry(8),
                    storage_buffer_entry(9, true),
                    storage_buffer_entry(10, false),
                    storage_texture_entry(12, wgpu::TextureFormat::R32Uint),
                    storage_buffer_entry(13, true),
                    texture_3d_entry(14),
                    storage_buffer_entry(15, true),
                    storage_buffer_entry(16, true),
                    storage_buffer_entry(17, true),
                    storage_buffer_entry(18, true),
                    texture_entry(20, wgpu::TextureSampleType::Uint),
                ],
            });
        let restir_di_temporal = make_pipeline_entry(
            device,
            "graph restir_di_temporal",
            &restir_di_temporal_layout,
            &restir_di_shader,
            "main_temporal",
        );

        let restir_di_spatial_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("graph restir_di spatial bgl"),
                entries: &[
                    uniform_buffer_entry(0),
                    storage_buffer_entry(1, true),
                    texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(3, wgpu::TextureSampleType::Uint),
                    texture_entry(4, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(5, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(6, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(7, wgpu::TextureSampleType::Uint),
                    uniform_buffer_entry(8),
                    storage_buffer_entry(9, true),
                    storage_buffer_entry(10, false),
                    storage_texture_entry(11, wgpu::TextureFormat::Rgba16Float),
                    storage_buffer_entry(13, true),
                    texture_3d_entry(14),
                    storage_buffer_entry(15, true),
                    storage_buffer_entry(16, true),
                    storage_buffer_entry(17, true),
                    storage_buffer_entry(18, true),
                    storage_texture_entry(19, wgpu::TextureFormat::Rg32Uint),
                    texture_entry(20, wgpu::TextureSampleType::Uint),
                ],
            });
        let restir_di_spatial = make_pipeline_entry(
            device,
            "graph restir_di_spatial",
            &restir_di_spatial_layout,
            &restir_di_shader,
            "main_spatial",
        );

        let denoise_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph denoise bgl"),
            entries: &[
                uniform_buffer_entry(0),
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Uint),
                storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float),
                uniform_buffer_entry(5),
                texture_entry(6, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(7, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(8, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(9, wgpu::TextureSampleType::Uint),
                texture_entry(10, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(11, wgpu::TextureSampleType::Float { filterable: false }),
            ],
        });
        let denoise_temporal = make_pipeline_entry(
            device,
            "graph denoise_temporal",
            &denoise_layout,
            &denoise_shader,
            "main_temporal",
        );
        let denoise_spatial = make_pipeline_entry(
            device,
            "graph denoise_spatial",
            &denoise_layout,
            &denoise_shader,
            "main_spatial",
        );

        let shade_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph shade bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Uint),
                texture_entry(4, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(5, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(6, wgpu::TextureSampleType::Float { filterable: false }),
                storage_texture_entry(7, wgpu::TextureFormat::Rgba16Float),
                texture_entry(8, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(9, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(10, wgpu::TextureSampleType::Uint),
                storage_buffer_entry(15, true),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
            ],
        });
        let shade = make_pipeline(device, "graph shade", &shade_layout, &shade_shader);

        let gi_temporal_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("graph gi temporal bgl"),
                entries: &[
                    uniform_buffer_entry(0),
                    storage_buffer_entry(1, true),
                    texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(3, wgpu::TextureSampleType::Uint),
                    storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float),
                    texture_entry(5, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(6, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(7, wgpu::TextureSampleType::Uint),
                    uniform_buffer_entry(8),
                    storage_buffer_entry(9, true),
                    storage_buffer_entry(10, false),
                    storage_texture_entry(11, wgpu::TextureFormat::Rgba16Float),
                    texture_entry(12, wgpu::TextureSampleType::Float { filterable: false }),
                    storage_buffer_entry(13, true),
                    texture_3d_entry(14),
                    storage_buffer_entry(15, true),
                    storage_buffer_entry(16, true),
                    storage_buffer_entry(17, true),
                    storage_buffer_entry(18, true),
                ],
            });
        let gi_temporal = make_pipeline_entry(
            device,
            "graph gi_temporal",
            &gi_temporal_layout,
            &gi_shader,
            "main_temporal",
        );
        let gi_temporal_checker = make_pipeline_entry(
            device,
            "graph gi_temporal_checker",
            &gi_temporal_layout,
            &gi_shader,
            "main_temporal_checker",
        );
        let gi_temporal_reproject = make_pipeline_entry(
            device,
            "graph gi_temporal_reproject",
            &gi_temporal_layout,
            &gi_shader,
            "main_temporal_reproject",
        );

        let gi_spatial_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph gi spatial bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Uint),
                storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float),
                texture_entry(5, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(6, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(7, wgpu::TextureSampleType::Uint),
                uniform_buffer_entry(8),
                storage_buffer_entry(9, true),
                storage_buffer_entry(10, false),
                texture_entry(12, wgpu::TextureSampleType::Float { filterable: false }),
                storage_buffer_entry(13, true),
                texture_3d_entry(14),
                storage_buffer_entry(15, true),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
            ],
        });
        let gi_spatial = make_pipeline_entry(
            device,
            "graph gi_spatial",
            &gi_spatial_layout,
            &gi_shader,
            "main_spatial",
        );

        let reflect_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph reflect bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Uint),
                storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float),
                texture_entry(5, wgpu::TextureSampleType::Uint),
                texture_3d_entry(14),
                storage_buffer_entry(15, true),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
                texture_entry(19, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(20, wgpu::TextureSampleType::Float { filterable: false }),
            ],
        });
        let reflect = make_pipeline(device, "graph reflect", &reflect_layout, &reflect_shader);

        let sss_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph sss bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Uint),
                storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float),
                texture_entry(5, wgpu::TextureSampleType::Float { filterable: false }),
                storage_buffer_entry(15, true),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
            ],
        });
        let sss = make_pipeline(device, "graph sss", &sss_layout, &sss_shader);

        let water_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph water bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Uint),
                texture_entry(4, wgpu::TextureSampleType::Float { filterable: false }),
                storage_texture_entry(5, wgpu::TextureFormat::Rgba16Float),
                uniform_buffer_entry(6),
                texture_entry(7, wgpu::TextureSampleType::Float { filterable: true }),
                sampler_entry(8),
                storage_buffer_entry(15, true),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
            ],
        });
        let water = make_pipeline(device, "graph water", &water_layout, &water_shader);
        let volumetric_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph volumetric bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                storage_texture_entry(3, wgpu::TextureFormat::Rgba16Float),
                uniform_buffer_entry(4),
                texture_entry(5, wgpu::TextureSampleType::Float { filterable: true }),
                sampler_entry(6),
                texture_3d_entry(14),
                storage_buffer_entry(15, true),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
            ],
        });
        let volumetric = make_pipeline(
            device,
            "graph volumetric",
            &volumetric_layout,
            &volumetric_shader,
        );

        let atmosphere_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph atmosphere bgl"),
            entries: &[
                uniform_buffer_entry(0),
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                storage_texture_entry(3, wgpu::TextureFormat::Rgba16Float),
                storage_buffer_entry(4, true),
                uniform_buffer_entry(5),
                texture_entry(6, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(7, wgpu::TextureSampleType::Float { filterable: true }),
                texture_3d_filterable_entry(8),
                texture_cube_entry(9),
                sampler_entry(10),
            ],
        });
        let atmosphere = make_pipeline(
            device,
            "graph atmosphere",
            &atmosphere_layout,
            &atmosphere_shader,
        );

        let clouds_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph clouds bgl"),
            entries: &[
                uniform_buffer_entry(0),
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                storage_texture_entry(3, wgpu::TextureFormat::Rgba16Float),
                uniform_buffer_entry(4),
                texture_entry(5, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(6, wgpu::TextureSampleType::Float { filterable: true }),
                texture_3d_filterable_entry(7),
                texture_3d_filterable_entry(8),
                sampler_entry(9),
                sampler_entry(10),
                texture_3d_entry(14),
            ],
        });
        let clouds = make_pipeline(device, "graph clouds", &clouds_layout, &clouds_shader);

        let bloom_extract_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("graph bloom_extract bgl"),
                entries: &[
                    uniform_buffer_entry(0),
                    texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                    storage_texture_entry(2, wgpu::TextureFormat::Rgba16Float),
                    storage_buffer_entry(3, true),
                ],
            });
        let bloom_extract = make_pipeline(
            device,
            "graph bloom_extract",
            &bloom_extract_layout,
            &bloom_extract_shader,
        );

        let bloom_downsample_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("graph bloom_downsample bgl"),
                entries: &[
                    texture_entry(0, wgpu::TextureSampleType::Float { filterable: false }),
                    storage_texture_entry(1, wgpu::TextureFormat::Rgba16Float),
                    uniform_buffer_entry(2),
                ],
            });
        let bloom_downsample = make_pipeline(
            device,
            "graph bloom_downsample",
            &bloom_downsample_layout,
            &bloom_downsample_shader,
        );

        let bloom_upsample_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("graph bloom_upsample bgl"),
                entries: &[
                    texture_entry(0, wgpu::TextureSampleType::Float { filterable: true }),
                    texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                    storage_texture_entry(2, wgpu::TextureFormat::Rgba16Float),
                    uniform_buffer_entry(3),
                    sampler_entry(4),
                ],
            });
        let bloom_upsample = make_pipeline(
            device,
            "graph bloom_upsample",
            &bloom_upsample_layout,
            &bloom_upsample_shader,
        );

        let exposure_histogram_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("graph exposure histogram bgl"),
                entries: &[
                    uniform_buffer_entry(0),
                    texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                    storage_buffer_entry(3, false),
                ],
            });
        let exposure_histogram = make_pipeline_entry(
            device,
            "graph exposure histogram",
            &exposure_histogram_layout,
            &exposure_shader,
            "histogram_main",
        );

        let exposure_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph exposure bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(2, false),
                storage_buffer_entry(3, false),
            ],
        });
        let exposure = make_pipeline(device, "graph exposure", &exposure_layout, &exposure_shader);

        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph composite bgl"),
            entries: &[
                uniform_buffer_entry(0),
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(3, wgpu::TextureSampleType::Float { filterable: true }),
                storage_buffer_entry(4, true),
                storage_texture_entry(5, format_kind.render_texture_format()),
                texture_entry(6, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(7, wgpu::TextureSampleType::Uint),
                sampler_entry(8),
            ],
        });
        let composite = make_pipeline(
            device,
            "graph composite",
            &composite_layout,
            &composite_shader,
        );

        Self {
            raymarch,
            raymarch_layout,
            shadow,
            shadow_1tap,
            shadow_layout,
            restir_di_temporal,
            restir_di_temporal_layout,
            restir_di_spatial,
            restir_di_spatial_layout,
            shade,
            shade_layout,
            gi_temporal,
            gi_temporal_checker,
            gi_temporal_reproject,
            gi_temporal_layout,
            gi_spatial,
            gi_spatial_layout,
            denoise_temporal,
            denoise_spatial,
            denoise_layout,
            reflect,
            reflect_layout,
            sss,
            sss_layout,
            water,
            water_layout,
            volumetric,
            volumetric_layout,
            atmosphere,
            atmosphere_layout,
            clouds,
            clouds_layout,
            bloom_extract,
            bloom_extract_layout,
            bloom_downsample,
            bloom_downsample_layout,
            bloom_upsample,
            bloom_upsample_layout,
            exposure_histogram,
            exposure_histogram_layout,
            exposure,
            exposure_layout,
            composite,
            composite_layout,
        }
    }
}

/// Build a shader module from an embedded source, expanding its includes.
fn make_shader(device: &wgpu::Device, label: &str, src: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Owned(resolve_includes(src))),
    })
}

fn make_pipeline(
    device: &wgpu::Device,
    label: &str,
    bg_layout: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
) -> wgpu::ComputePipeline {
    make_pipeline_entry(device, label, bg_layout, shader, "main")
}

fn make_pipeline_entry(
    device: &wgpu::Device,
    label: &str,
    bg_layout: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[bg_layout],
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

const fn uniform_buffer_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

const fn storage_buffer_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

const fn storage_texture_entry(
    binding: u32,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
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

const fn texture_entry(
    binding: u32,
    sample_type: wgpu::TextureSampleType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

const fn texture_3d_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

const fn texture_3d_filterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

const fn texture_cube_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::Cube,
            multisampled: false,
        },
        count: None,
    }
}

const fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

/// Compute-only 3D scene presenter with zero-allocation DRS, STBN blue noise,
/// temporal-spatial denoising, `ComputeTAAU`, and GPU timestamp timing.
#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "presenter tracks distinct frame-state flags (history, TAAU, reset, external arena mutation)"
)]
pub struct ComputePresenter {
    format_kind: FormatKind,

    overlay_pipeline: wgpu::ComputePipeline,
    overlay_bind_group_layout: wgpu::BindGroupLayout,
    overlay_params: wgpu::Buffer,
    denoise_temporal_params: wgpu::Buffer,
    denoise_strides: Vec<wgpu::Buffer>,
    /// Pre-allocated `ReSTIR` DI pass uniforms `[mode_0_temporal, mode_1_spatial]`.
    restir_di_params: [wgpu::Buffer; 2],
    /// Pre-allocated `ReSTIR` GI pass uniforms `[mode_0_temporal, mode_1_spatial]`.
    restir_gi_params: [wgpu::Buffer; 2],
    /// Pre-allocated bloom mip sub-viewport parameter uniforms:
    /// downsample `0->1 .. 4->5` and upsample `5->4 .. 1->0`.
    bloom_down_params: [wgpu::Buffer; MAX_BLOOM_MIPS - 1],
    bloom_up_params: [wgpu::Buffer; MAX_BLOOM_MIPS - 1],

    graph_pipelines: GraphPipelines,
    graph_textures: GraphTextures,
    atmosphere: AtmosphereSystem,
    particles: ParticleSystem,
    stbn: StbnTexture,
    kulla_conty: KullaContyLut,
    upscaler: Box<dyn TemporalUpscaler>,
    gpu_timer: GpuFrameTimer,

    upscale_pipeline: wgpu::ComputePipeline,
    upscale_bind_group_layout: wgpu::BindGroupLayout,
    upscale_params: wgpu::Buffer,

    scene_arena: GpuSceneArena,
    scene_arena_mutated_externally: bool,
    legacy_scene_words: Option<wgpu::Buffer>,
    dynamic_bodies: GpuDynamicBodyManager,
    cached_legacy_scene_words: Option<Vec<u32>>,
    light_table: GpuLightTable,
    cached_palette: Vec<MaterialGpu>,
    planet_impostors: wgpu::Buffer,
    body_motions: wgpu::Buffer,
    material_palette: wgpu::Buffer,
    probe: wgpu::Buffer,
    probe_readback: ProbeReadback,
    exposure_state: wgpu::Buffer,
    exposure_histogram: wgpu::Buffer,
    render_target: wgpu::Texture,
    render_target_view: wgpu::TextureView,
    /// Packed surface-format output buffer copied onto the swapchain texture.
    pub out: wgpu::Buffer,
    output_bytes_per_row: u32,
    output_width: u32,
    output_height: u32,
    render_width: u32,
    render_height: u32,
    prev_render_width: u32,
    prev_render_height: u32,
    render_scale: RenderScale,
    quality: QualityTier,
    preset: u32,
    frame_index: u32,
    camera_origin: [i32; 3],
    camera_offset: [f32; 3],
    camera_angles: [f32; 2],
    camera_fov_degrees: f32,
    prev_camera_origin: [i32; 3],
    prev_camera_offset: [f32; 3],
    prev_camera_angles: [f32; 2],
    prev_camera_fov_degrees: f32,
    prev_jitter: [f32; 2],
    history_index: usize,
    history_valid: bool,
    temporal_upscaling_enabled: bool,
    sharpen_strength: f32,
    sampling_budget_scale: f32,
    pending_history_reset: bool,
    graph_texture_allocations: u64,
    sun_dir: [f32; 3],
    exposure: f32,
    delta_time_s: f32,
    time_s: f32,
    water_material_id: u32,
    target_voxel: Option<[i32; 3]>,
    atmosphere_configured_explicitly: bool,
    last_final_hdr_is_b: bool,
    last_bloom_extents: Option<(u32, u32)>,
}

const fn align_to(value: u32, alignment: u32) -> u32 {
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value + (alignment - rem)
    }
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "surface extents fit in 24-bit f32 mantissa and render scale is positive"
)]
fn scaled_dimension(dimension: u32, render_scale: RenderScale) -> u32 {
    let pixels = dimension as f32 * render_scale.get();
    // Never round below a threefold reconstruction backend’s input limit.
    if render_scale.get() < RenderScale::MIN {
        pixels.ceil() as u32
    } else {
        (pixels.round() as u32).max(1)
    }
}

fn create_output_buffer(
    device: &wgpu::Device,
    format_kind: FormatKind,
    width: u32,
    height: u32,
) -> (wgpu::Buffer, u32) {
    let bytes_per_row = align_to(
        width * format_kind.bytes_per_pixel(),
        wgpu::COPY_BYTES_PER_ROW_ALIGNMENT,
    );
    let out_size = u64::from(bytes_per_row) * u64::from(height);
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("present out"),
        size: out_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    (out, bytes_per_row)
}

fn create_render_target(
    device: &wgpu::Device,
    format_kind: FormatKind,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let render_target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("present render target"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: format_kind.render_texture_format(),
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let render_target_view = render_target.create_view(&wgpu::TextureViewDescriptor::default());
    (render_target, render_target_view)
}

impl ComputePresenter {
    /// Allocate pipelines, pre-allocated max-resolution graph textures, STBN
    /// 3D blue noise, `ComputeTAAU`, and optional GPU timestamp queries.
    ///
    /// # Panics
    ///
    /// Panics if `format` is not one of `Bgra8UnormSrgb`, `Rgba8UnormSrgb`, or
    /// `Rgba16Float`.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        Self::with_upscaler(device, format, width, height, UpscalerBackend::ComputeTAAU)
    }

    /// Prefer the requested temporal backend when available on this device.
    /// See [`Self::upscaler_backend`] for the effective selection.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs all fixed-pool GPU buffers, pipelines, and presenter state once at startup"
    )]
    pub fn with_upscaler(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        preferred: UpscalerBackend,
    ) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let format_kind = FormatKind::from_surface_format(format);
        let render_scale = RenderScale::full();
        let render_width = scaled_dimension(width, render_scale);
        let render_height = scaled_dimension(height, render_scale);

        let (overlay_label, overlay_src) = match format_kind {
            FormatKind::Bgra8Srgb | FormatKind::Rgba8Srgb => {
                ("present_bgra8.wgsl", sources::PRESENT_BGRA8_WGSL)
            }
            FormatKind::Rgba16Float => ("present_rgba16f.wgsl", sources::PRESENT_RGBA16F_WGSL),
        };
        let overlay_shader = make_shader(device, overlay_label, overlay_src);
        let overlay_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("overlay bgl"),
                entries: &[
                    storage_texture_entry(0, format_kind.render_texture_format()),
                    uniform_buffer_entry(1),
                ],
            });
        let overlay_pipeline = make_pipeline(
            device,
            "overlay pipeline",
            &overlay_bind_group_layout,
            &overlay_shader,
        );

        let graph_pipelines = GraphPipelines::new(device, format_kind);
        let graph_textures = GraphTextures::new(device, width, height);
        let atmosphere = AtmosphereSystem::new(device);
        let particles = ParticleSystem::new(device, width, height);
        let stbn = StbnTexture::new(device);
        let kulla_conty = KullaContyLut::new(device);

        let gpu_timer = GpuFrameTimer::new(device);

        let (upscale_shader_label, upscale_shader_src) = match format_kind {
            FormatKind::Bgra8Srgb => (
                "present_upscale_bgra8.wgsl",
                sources::PRESENT_UPSCALE_BGRA8_WGSL,
            ),
            FormatKind::Rgba8Srgb => (
                "present_upscale_rgba8.wgsl",
                sources::PRESENT_UPSCALE_RGBA8_WGSL,
            ),
            FormatKind::Rgba16Float => (
                "present_upscale_rgba16f.wgsl",
                sources::PRESENT_UPSCALE_RGBA16F_WGSL,
            ),
        };
        let upscale_shader = make_shader(device, upscale_shader_label, upscale_shader_src);

        let upscale_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("present upscale bgl"),
                entries: &[
                    texture_entry(0, wgpu::TextureSampleType::Float { filterable: false }),
                    uniform_buffer_entry(1),
                    storage_buffer_entry(2, false),
                ],
            });
        let upscale_pipeline = make_pipeline(
            device,
            "present upscale pipeline",
            &upscale_bind_group_layout,
            &upscale_shader,
        );

        let (out, output_bytes_per_row) = create_output_buffer(device, format_kind, width, height);
        let (render_target, render_target_view) =
            create_render_target(device, format_kind, width, height);

        let overlay_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let upscaler: Box<dyn TemporalUpscaler> = {
            let portable =
                || Box::new(ComputeTAAU::new(device, width, height)) as Box<dyn TemporalUpscaler>;
            match preferred {
                #[cfg(all(target_os = "macos", feature = "metalfx"))]
                UpscalerBackend::MetalFx => metalfx::MetalFx::new(
                    device,
                    width,
                    height,
                    matches!(format_kind, FormatKind::Rgba16Float),
                    &overlay_params,
                )
                .map_or_else(portable, |native| {
                    Box::new(native) as Box<dyn TemporalUpscaler>
                }),
                _ => portable(),
            }
        };
        let denoise_temporal_params =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("graph denoise temporal"),
                contents: bytemuck::bytes_of(&DenoiseParams::temporal()),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let denoise_strides = (0..MAX_DENOISE_PASSES)
            .map(|pass| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("graph denoise stride"),
                    contents: bytemuck::bytes_of(&DenoiseParams::for_pass(pass)),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            })
            .collect::<Vec<_>>();

        let di_params_buffers = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("graph restir_di params {i}")),
                size: std::mem::size_of::<RestirParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let gi_params_buffers = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("graph restir_gi params {i}")),
                size: std::mem::size_of::<RestirParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let bloom_down_params = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("graph bloom down params {i}")),
                size: std::mem::size_of::<BloomMipParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let bloom_up_params = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("graph bloom up params {i}")),
                size: std::mem::size_of::<BloomMipParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let upscale_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present upscale params"),
            size: std::mem::size_of::<UpscaleParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let scene_arena = GpuSceneArena::new(device);
        let legacy_scene_words = None;
        let dynamic_bodies = GpuDynamicBodyManager::new(device);
        let light_table = GpuLightTable::new(device, 128);
        let cached_palette = vec![MaterialGpu::empty()];
        let planet_impostors = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("present planet impostors"),
            contents: bytemuck::bytes_of(&PlanetImpostorGpu::empty()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let body_motions = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("present body motions"),
            contents: bytemuck::bytes_of(&BodyMotionRegion::empty()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let material_palette = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present material palette"),
            size: std::mem::size_of::<MaterialGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let probe_size = std::mem::size_of::<InteractionProbe>() as u64;
        let probe = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present interaction probe"),
            size: probe_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let probe_readback = ProbeReadback::new(device);

        let exposure_state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("graph exposure state"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        {
            let mut view = exposure_state.slice(..).get_mapped_range_mut();
            let initial_lum: f32 = 0.18;
            let initial: [f32; 4] = [1.0, initial_lum.log2(), initial_lum, 0.0];
            view.copy_from_slice(bytemuck::cast_slice(&initial));
        }
        exposure_state.unmap();

        let exposure_histogram = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("graph exposure histogram 64 bins"),
            size: (EXPOSURE_HISTOGRAM_BINS * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let default_origin = [0, 0, 0];
        let default_offset = [0.5, 1.62, 0.5];
        let default_angles = [0.0, 0.0];

        let presenter = Self {
            format_kind,
            overlay_pipeline,
            overlay_bind_group_layout,
            overlay_params,
            denoise_temporal_params,
            denoise_strides,
            restir_di_params: di_params_buffers,
            restir_gi_params: gi_params_buffers,
            bloom_down_params,
            bloom_up_params,
            graph_pipelines,
            graph_textures,
            atmosphere,
            particles,
            stbn,
            kulla_conty,
            upscaler,
            gpu_timer,
            upscale_pipeline,
            upscale_bind_group_layout,
            upscale_params,
            scene_arena,
            scene_arena_mutated_externally: false,
            legacy_scene_words,
            dynamic_bodies,
            cached_legacy_scene_words: None,
            light_table,
            cached_palette,
            planet_impostors,
            body_motions,
            material_palette,
            probe,
            probe_readback,
            exposure_state,
            exposure_histogram,
            render_target,
            render_target_view,
            out,
            output_bytes_per_row,
            output_width: width,
            output_height: height,
            render_width,
            render_height,
            prev_render_width: render_width,
            prev_render_height: render_height,
            render_scale,
            quality: QualityTier::default(),
            preset: 0,
            frame_index: 0,
            camera_origin: default_origin,
            camera_offset: default_offset,
            camera_angles: default_angles,
            camera_fov_degrees: DEFAULT_CAMERA_FOV_DEGREES,
            prev_camera_origin: default_origin,
            prev_camera_offset: default_offset,
            prev_camera_angles: default_angles,
            prev_camera_fov_degrees: DEFAULT_CAMERA_FOV_DEGREES,
            prev_jitter: [0.0, 0.0],
            history_index: 0,
            history_valid: false,
            temporal_upscaling_enabled: true,
            sharpen_strength: sharpen_for_scale(render_scale),
            sampling_budget_scale: 1.0,
            pending_history_reset: false,
            graph_texture_allocations: 1,
            sun_dir: [0.45, 0.80, 0.35],
            exposure: 1.0,
            delta_time_s: DEFAULT_DELTA_TIME_S,
            time_s: 0.0,
            water_material_id: DEFAULT_WATER_MATERIAL_ID,
            target_voxel: None,
            atmosphere_configured_explicitly: false,
            last_final_hdr_is_b: false,
            last_bloom_extents: None,
        };
        presenter.write_overlay_params(None);
        presenter.write_upscale_params(None, false);
        presenter
    }

    fn should_use_taau(&self, preset: u32) -> bool {
        is_scene_preset(preset)
            && self.temporal_upscaling_enabled
            && self.render_scale.get() <= 1.0 + f32::EPSILON
    }

    fn current_jitter(&self, preset: u32) -> [f32; 2] {
        if self.should_use_taau(preset) {
            halton_jitter(self.frame_index, self.render_scale)
        } else {
            [0.0, 0.0]
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn effective_shadow_taps(&self) -> u32 {
        ((self.quality.shadow_taps as f32 * self.sampling_budget_scale).round() as u32)
            .clamp(1, self.quality.shadow_taps.max(1))
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn effective_denoise_passes(&self) -> u32 {
        ((self.quality.denoise_passes as f32 * self.sampling_budget_scale).round() as u32)
            .clamp(1, MAX_DENOISE_PASSES)
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn effective_cloud_steps(&self) -> u32 {
        ((self.quality.cloud_steps as f32 * self.sampling_budget_scale).round() as u32)
            .clamp(16, self.quality.cloud_steps.max(16))
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "subtract integer planet coordinates before converting camera-relative metres"
    )]
    pub(crate) fn local_up(&self) -> [f32; 3] {
        let center = self.atmosphere.config().planet_center_m;
        let relative: [f32; 3] = std::array::from_fn(|i| {
            (i64::from(self.camera_origin[i]) - center[i]) as f32 + self.camera_offset[i]
        });
        let distance = relative[0].hypot(relative[1]).hypot(relative[2]);
        if !self.atmosphere_configured_explicitly || distance == 0.0 {
            return [0.0, 1.0, 0.0];
        }
        relative.map(|v| v / distance)
    }

    fn build_params(&self) -> Params {
        let jitter = self.current_jitter(self.preset);
        let atmo_cfg = self.atmosphere.config();
        let (wind_x, wind_z, wind_strength) = if atmo_cfg.has_atmosphere {
            let wx = atmo_cfg.wind_velocity_m_s[0];
            let wz = atmo_cfg.wind_velocity_m_s[2];
            let speed = wx.hypot(wz).hypot(atmo_cfg.wind_velocity_m_s[1]);
            if speed > 1e-4 {
                (wx, wz, (speed / 6.0).clamp(0.25, 2.0))
            } else {
                (0.0, 0.0, 0.0)
            }
        } else {
            (0.0, 0.0, 0.0)
        };
        Params {
            width: self.render_width,
            height: self.render_height,
            preset: self.preset,
            frame_index: self.frame_index,
            exposure: self.exposure,
            shadow_taps: self.effective_shadow_taps(),
            denoise_passes: self.effective_denoise_passes(),
            motion_stride_words: self.graph_textures.motion_bytes_per_row / 4,
            camera_x: self.camera_origin[0],
            camera_y: self.camera_origin[1],
            camera_z: self.camera_origin[2],
            history_valid: u32::from(self.history_valid && !self.pending_history_reset),
            camera_frac_x: self.camera_offset[0],
            camera_frac_y: self.camera_offset[1],
            camera_frac_z: self.camera_offset[2],
            reflection_bounces: self.quality.reflection_bounces.max(1),
            camera_yaw: self.camera_angles[0],
            camera_pitch: self.camera_angles[1],
            camera_fov_degrees: self.camera_fov_degrees,
            delta_time_s: self.delta_time_s,
            sun_dir_x: self.sun_dir[0],
            sun_dir_y: self.sun_dir[1],
            sun_dir_z: self.sun_dir[2],
            time_s: self.time_s,
            jitter_x: jitter[0],
            jitter_y: jitter[1],
            prev_jitter_x: self.prev_jitter[0],
            prev_jitter_y: self.prev_jitter[1],
            prev_camera_x: self.prev_camera_origin[0],
            prev_camera_y: self.prev_camera_origin[1],
            prev_camera_z: self.prev_camera_origin[2],
            prev_width: self.prev_render_width,
            prev_camera_frac_x: self.prev_camera_offset[0],
            prev_camera_frac_y: self.prev_camera_offset[1],
            prev_camera_frac_z: self.prev_camera_offset[2],
            prev_height: self.prev_render_height,
            prev_camera_yaw: self.prev_camera_angles[0],
            prev_camera_pitch: self.prev_camera_angles[1],
            prev_camera_fov_degrees: self.prev_camera_fov_degrees,
            cloud_steps: self.effective_cloud_steps(),
            water_material_id: self.water_material_id,
            wind_x,
            wind_z,
            wind_strength,
            target_voxel_x: self.target_voxel.map_or(0, |v| v[0]),
            target_voxel_y: self.target_voxel.map_or(0, |v| v[1]),
            target_voxel_z: self.target_voxel.map_or(0, |v| v[2]),
            local_up: self.local_up(),
            wind_y: atmo_cfg.wind_velocity_m_s[1],
            target_voxel_active: u32::from(self.target_voxel.is_some())
                | (u32::from(self.dynamic_bodies.active_body_count() > 0) << 1),
        }
    }

    fn write_overlay_params(&self, queue: Option<&wgpu::Queue>) {
        let params = self.build_params();
        if let Some(queue) = queue {
            queue.write_buffer(&self.overlay_params, 0, bytemuck::bytes_of(&params));
        }
    }

    fn write_bloom_mip_params(&mut self, queue: &wgpu::Queue, extents: ActiveSubExtents) {
        if self.last_bloom_extents == Some(extents.full) {
            return;
        }
        self.last_bloom_extents = Some(extents.full);
        for i in 0..(MAX_BLOOM_MIPS - 1) {
            let down = BloomMipParams {
                src_width: extents.bloom_mips[i].0,
                src_height: extents.bloom_mips[i].1,
                dst_width: extents.bloom_mips[i + 1].0,
                dst_height: extents.bloom_mips[i + 1].1,
            };
            queue.write_buffer(&self.bloom_down_params[i], 0, bytemuck::bytes_of(&down));

            let up = BloomMipParams {
                src_width: extents.bloom_mips[i + 1].0,
                src_height: extents.bloom_mips[i + 1].1,
                dst_width: extents.bloom_mips[i].0,
                dst_height: extents.bloom_mips[i].1,
            };
            queue.write_buffer(&self.bloom_up_params[i], 0, bytemuck::bytes_of(&up));
        }
    }

    fn write_upscale_params(&self, queue: Option<&wgpu::Queue>, taau_active: bool) {
        let (src_width, src_height) = if taau_active {
            (self.output_width, self.output_height)
        } else {
            (self.render_width, self.render_height)
        };
        let params = UpscaleParams {
            render_width: src_width,
            render_height: src_height,
            output_width: self.output_width,
            output_height: self.output_height,
            output_bytes_per_row: self.output_bytes_per_row,
            _padding: [0; 3],
        };
        if let Some(queue) = queue {
            queue.write_buffer(&self.upscale_params, 0, bytemuck::bytes_of(&params));
        }
    }

    /// Reallocate fixed max-resolution render targets when the OS window
    /// resizes. Never called by DRS `RenderScale` adjustments within the supported range.
    pub fn resize(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if !self.upscaler.resize(device, width, height) {
            tracing::warn!(
                width,
                height,
                "Reconstruction size unsupported, switching to ComputeTAAU"
            );
            self.upscaler = Box::new(ComputeTAAU::new(device, width, height));
            self.render_scale = RenderScale::clamp(self.render_scale.get());
        }
        self.output_width = width;
        self.output_height = height;
        self.render_width = scaled_dimension(width, self.render_scale);
        self.render_height = scaled_dimension(height, self.render_scale);
        let alloc_w = width.max(self.render_width);
        let alloc_h = height.max(self.render_height);
        (self.out, self.output_bytes_per_row) =
            create_output_buffer(device, self.format_kind, width, height);
        (self.render_target, self.render_target_view) =
            create_render_target(device, self.format_kind, alloc_w, alloc_h);
        self.graph_textures = GraphTextures::new(device, alloc_w, alloc_h);
        self.particles.resize(device, alloc_w, alloc_h);
        self.graph_texture_allocations += 1;

        self.history_valid = false;
        self.pending_history_reset = true;
        self.prev_render_width = self.render_width;
        self.prev_render_height = self.render_height;
        self.write_overlay_params(Some(queue));
        let taau_active = self.should_use_taau(self.preset);
        self.write_upscale_params(Some(queue), taau_active);
    }

    /// Set the sampling budget the graph runs at.
    pub fn set_quality(&mut self, quality: QualityTier, queue: &wgpu::Queue) {
        if self.quality == quality {
            return;
        }
        self.quality = quality;
        self.write_overlay_params(Some(queue));
    }

    /// Current sampling quality tier.
    #[must_use]
    pub const fn quality(&self) -> QualityTier {
        self.quality
    }

    /// Update internal DRS render scale without destroying or reallocating any
    /// GPU textures whenever the new sub-viewport fits inside the pre-allocated
    /// texture pool (which holds for every DRS scale up to native resolution).
    ///
    /// Only when supersampling (`render_scale > 1.0`) exceeds the current
    /// pool capacity does the pool grow once to accommodate the higher bound.
    pub fn set_render_scale(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        render_scale: RenderScale,
    ) {
        if self.render_scale == render_scale {
            return;
        }
        self.render_scale = render_scale;
        self.render_width = scaled_dimension(self.output_width, render_scale);
        self.render_height = scaled_dimension(self.output_height, render_scale);
        self.sharpen_strength = sharpen_for_scale(render_scale);

        // MetalFX requires input textures matching its descriptor. Restore
        // output-sized targets once when leaving supersampling.
        let restore_native_size = self.upscaler.backend() == UpscalerBackend::MetalFx
            && render_scale.get() <= 1.0
            && self.allocated_extent() != (self.output_width, self.output_height);
        if restore_native_size
            || self.render_width > self.graph_textures.allocated_width
            || self.render_height > self.graph_textures.allocated_height
        {
            let alloc_w = self.output_width.max(self.render_width);
            let alloc_h = self.output_height.max(self.render_height);
            (self.render_target, self.render_target_view) =
                create_render_target(device, self.format_kind, alloc_w, alloc_h);
            self.graph_textures = GraphTextures::new(device, alloc_w, alloc_h);
            self.particles.resize(device, alloc_w, alloc_h);
            self.graph_texture_allocations += 1;
            self.history_valid = false;
            self.upscaler.reset_history();
        }

        self.write_overlay_params(Some(queue));
        let taau_active = self.should_use_taau(self.preset);
        self.write_upscale_params(Some(queue), taau_active);
    }

    /// Enable or disable temporal upscaling (`ComputeTAAU`). Enabled by default
    /// for in-game frames at `render_scale <= 1.0`.
    pub fn set_temporal_upscaling_enabled(&mut self, enabled: bool) {
        if self.temporal_upscaling_enabled != enabled {
            self.temporal_upscaling_enabled = enabled;
            self.upscaler.reset_history();
        }
    }

    /// Reset accumulated temporal history in both the denoiser and upscaler
    /// (e.g., on camera teleport or scene cut).
    pub fn reset_temporal_history(&mut self) {
        self.history_valid = false;
        self.pending_history_reset = true;
        self.upscaler.reset_history();
    }

    /// Active temporal upscaler backend behind the [`TemporalUpscaler`] trait.
    #[must_use]
    pub fn upscaler_backend(&self) -> UpscalerBackend {
        self.upscaler.backend()
    }

    /// Current active internal DRS sub-viewport `(width, height)`.
    #[must_use]
    pub const fn render_extent(&self) -> (u32, u32) {
        (self.render_width, self.render_height)
    }

    /// Pre-allocated fixed texture pool backing dimensions `(width, height)`.
    #[must_use]
    pub const fn allocated_extent(&self) -> (u32, u32) {
        (
            self.graph_textures.allocated_width,
            self.graph_textures.allocated_height,
        )
    }

    /// Number of times the graph texture pool was allocated (`1` initially;
    /// stays constant across all DRS adjustments up to native resolution).
    #[must_use]
    pub const fn graph_texture_allocations(&self) -> u64 {
        self.graph_texture_allocations
    }

    /// Total texture pool allocations across both the render graph and the
    /// temporal upscaler (`2` initially; stays constant across all DRS steps).
    #[must_use]
    pub fn total_texture_allocations(&self) -> u64 {
        self.graph_texture_allocations + self.upscaler.texture_allocation_count()
    }

    /// True if the active device supports hardware `wgpu::QueryType::Timestamp`.
    #[must_use]
    pub const fn supports_gpu_timestamps(&self) -> bool {
        self.gpu_timer.is_supported()
    }

    /// Poll completed hardware GPU frame timestamps without blocking.
    pub fn poll_gpu_frame_ms(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f32> {
        self.gpu_timer.poll_gpu_frame_ms(device, queue)
    }

    /// Wait for any in-flight GPU timestamp queries and return the latest GPU
    /// frame duration in milliseconds.
    pub fn wait_gpu_frame_ms(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f32> {
        self.gpu_timer.wait_gpu_frame_ms(device, queue)
    }

    /// Most recently collected GPU frame duration in milliseconds, if available.
    #[must_use]
    pub const fn last_gpu_frame_ms(&self) -> Option<f32> {
        self.gpu_timer.latest_gpu_ms()
    }

    /// Poll hardware GPU timestamps (falling back to `cpu_fallback_ms` only
    /// when `TIMESTAMP_QUERY` is unsupported), advance `controller`, and apply
    /// the resulting DRS scale with zero texture allocations.
    pub fn update_drs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        controller: &mut DynamicResolutionController,
        cpu_fallback_ms: f32,
    ) -> DrsFrameControl {
        controller.set_reconstruction_limit(if self.temporal_upscaling_enabled {
            self.upscaler.minimum_scale()
        } else {
            RenderScale::MIN
        });
        let gpu_ms = self.gpu_timer.poll_gpu_frame_ms(device, queue);
        let control =
            controller.update_from_gpu_or_cpu_ms(gpu_ms, cpu_fallback_ms, self.frame_index);
        self.set_render_scale(device, queue, control.render_scale);
        self.sharpen_strength = control.sharpen_strength;
        self.sampling_budget_scale = control.sampling_budget_scale.clamp(0.5, 1.0);
        if control.reset_history {
            self.reset_temporal_history();
        }
        control
    }

    /// Advance the frame counter the STBN sampling passes and Halton jitter use.
    pub const fn set_frame_index(&mut self, frame_index: u32) {
        self.frame_index = frame_index;
    }

    /// Sub-voxel eye offset, in voxels, from the origin set by
    /// [`Self::set_camera_origin`]. Each component must be finite.
    ///
    /// # Panics
    ///
    /// Panics if any coordinate component is NaN or infinite.
    pub fn set_camera_offset(&mut self, x: f32, y: f32, z: f32) {
        assert!(
            x.is_finite() && y.is_finite() && z.is_finite(),
            "camera offset must be finite, got ({x}, {y}, {z})"
        );
        self.camera_offset = [x, y, z];
    }

    /// Set the integer voxel origin of the camera.
    pub const fn set_camera_origin(&mut self, x: i32, y: i32, z: i32) {
        self.camera_origin = [x, y, z];
    }

    /// Set the targeted world voxel for the depth-occluded 3D selection hairline
    /// outline, or `None` to hide the selection outline.
    pub const fn set_target_voxel(&mut self, voxel: Option<[i32; 3]>) {
        self.target_voxel = voxel;
    }

    /// Set camera yaw and pitch in radians.
    pub const fn set_camera_angles(&mut self, yaw_radians: f32, pitch_radians: f32) {
        self.camera_angles = [yaw_radians, pitch_radians];
    }

    /// Set the vertical camera field of view in degrees.
    ///
    /// # Panics
    ///
    /// Panics if `camera_fov_degrees` is outside `MIN_CAMERA_FOV_DEGREES..=MAX_CAMERA_FOV_DEGREES`.
    pub fn set_camera_fov_degrees(&mut self, camera_fov_degrees: f32) {
        assert!(
            (MIN_CAMERA_FOV_DEGREES..=MAX_CAMERA_FOV_DEGREES).contains(&camera_fov_degrees),
            "camera fov {camera_fov_degrees} is outside {MIN_CAMERA_FOV_DEGREES}..={MAX_CAMERA_FOV_DEGREES}",
        );
        self.camera_fov_degrees = camera_fov_degrees;
    }

    /// Set the directional sun vector in world space.
    pub const fn set_sun_direction(&mut self, x: f32, y: f32, z: f32) {
        self.sun_dir = [x, y, z];
    }

    /// Set the manual exposure multiplier applied on top of eye adaptation.
    ///
    /// # Panics
    ///
    /// Panics if `exposure <= 0.0`.
    pub fn set_exposure(&mut self, exposure: f32) {
        assert!(exposure > 0.0, "exposure must be positive");
        self.exposure = exposure;
    }

    /// Set the frame delta time in seconds for dt-scaled pupil adaptation and
    /// GPU compute particle simulation.
    ///
    /// # Panics
    ///
    /// Panics if `delta_time_s` is not finite or not strictly positive.
    pub fn set_delta_time_s(&mut self, delta_time_s: f32) {
        assert!(
            delta_time_s > 0.0 && delta_time_s.is_finite(),
            "delta_time_s must be finite and positive, got {delta_time_s}"
        );
        self.delta_time_s = delta_time_s;
    }

    /// Set the accumulated simulation time in seconds for radial Gerstner wave
    /// motion, cloud wind advection, and star scintillation.
    ///
    /// # Panics
    ///
    /// Panics if `time_s` is not finite.
    pub fn set_time_s(&mut self, time_s: f32) {
        assert!(time_s.is_finite(), "time_s must be finite, got {time_s}");
        self.time_s = time_s;
    }

    /// Configure the active planet's Bruneton/Hillaire atmosphere parameters.
    /// Triggers LUT regeneration on GPU when physical scattering/scale parameters change.
    pub fn set_atmosphere(&mut self, config: PlanetAtmosphereConfig) {
        if !self.atmosphere.config().lut_parameters_equal(&config) {
            self.pending_history_reset = true;
        }
        self.atmosphere_configured_explicitly = true;
        self.atmosphere.set_config(config);
    }

    /// Current planetary atmosphere configuration.
    #[must_use]
    pub const fn atmosphere_config(&self) -> PlanetAtmosphereConfig {
        self.atmosphere.config()
    }

    pub(crate) const fn atmosphere_system(&self) -> &AtmosphereSystem {
        &self.atmosphere
    }

    /// Set the deterministic seed for the 1024x1024x6 starfield cubemap.
    pub fn set_starfield_seed(&mut self, queue: &wgpu::Queue, seed: u32) {
        self.atmosphere.set_starfield_seed(queue, seed);
    }

    /// Upload a CPU-authoritative weather cloud-water field for volumetric clouds.
    pub fn upload_weather_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        texels: &[WeatherTexel],
    ) {
        self.atmosphere
            .upload_weather_map(device, queue, width, height, texels);
    }

    /// Update the active wind velocity (m/s) driving Gerstner waves, clouds, and particles.
    pub fn set_wind_velocity(&mut self, wind_m_s: [f32; 3]) {
        let mut cfg = self.atmosphere.config();
        cfg.wind_velocity_m_s = wind_m_s;
        self.atmosphere.set_config(cfg);
    }

    /// Set the material id treated as liquid water (default `5` matching `assets/materials.toml`).
    pub const fn set_water_material_id(&mut self, material_id: u32) {
        self.water_material_id = material_id;
    }

    /// Queue a GPU particle emitter command for the next frame.
    pub fn queue_particle_emitter(&mut self, request: ParticleEmitterRequest) {
        self.particles.queue_emitter(request);
    }

    /// Clear all active particles and restore the 100,000-slot free-list stack.
    pub fn clear_particles(&mut self, queue: &wgpu::Queue) {
        self.particles.clear_all(queue);
    }

    /// Reset persisted eye-adaptation pupil state to a known linear exposure value.
    pub fn reset_exposure(&self, queue: &wgpu::Queue, exposure_value: f32) {
        let clamped = exposure_value.clamp(0.08, 12.0);
        let avg_lum = (0.18 / clamped).max(0.0005);
        let state: [f32; 4] = [clamped, avg_lum.log2(), avg_lum, 0.0];
        queue.write_buffer(&self.exposure_state, 0, bytemuck::cast_slice(&state));
    }

    fn active_scene_buffer(&self) -> &wgpu::Buffer {
        self.legacy_scene_words
            .as_ref()
            .unwrap_or_else(|| self.scene_arena.buffer())
    }

    /// Borrow the active Kulla-Conty 32×32 `R16Float` multi-scattering LUT.
    #[must_use]
    pub const fn kulla_conty_lut(&self) -> &KullaContyLut {
        &self.kulla_conty
    }

    /// Replace the active Kulla-Conty LUT (used by furnace tests to compare
    /// energy-compensated reflections against an all-ones identity LUT).
    pub fn set_kulla_conty_lut(&mut self, lut: KullaContyLut) {
        self.kulla_conty = lut;
        self.reset_temporal_history();
    }

    /// Borrow the persistent GPU scene arena.
    #[must_use]
    pub const fn scene_arena(&self) -> &GpuSceneArena {
        &self.scene_arena
    }

    /// Mutably borrow the persistent GPU scene arena.
    pub fn scene_arena_mut(&mut self) -> &mut GpuSceneArena {
        self.legacy_scene_words = None;
        self.cached_legacy_scene_words = None;
        self.scene_arena_mutated_externally = true;
        &mut self.scene_arena
    }

    /// Insert or update a single chunk's S64 payload in the persistent scene
    /// arena. Call [`Self::flush_scene_arena`] to stream dirty ranges to GPU.
    ///
    /// # Errors
    ///
    /// Returns [`ArenaError`] if inserting the chunk exceeds the GPU voxel budget.
    pub fn upsert_chunk_s64(&mut self, coord: ChunkCoord, s64: &S64) -> Result<(), ArenaError> {
        self.legacy_scene_words = None;
        self.cached_legacy_scene_words = None;
        self.scene_arena.upsert_chunk(coord, s64)?;
        self.light_table
            .upsert_chunk(coord, s64, &self.cached_palette);
        Ok(())
    }

    /// Remove a chunk from the persistent scene arena.
    pub fn remove_chunk_s64(&mut self, coord: ChunkCoord) -> bool {
        self.legacy_scene_words = None;
        self.cached_legacy_scene_words = None;
        self.light_table.remove_chunk(coord);
        self.scene_arena.remove_chunk(coord)
    }

    /// Stream pending dirty ranges in the persistent GPU arena via the ring
    /// buffer (or UMA zero-copy mapping when `MAPPABLE_PRIMARY_BUFFERS` is set).
    pub fn flush_scene_arena(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> ArenaFlushStats {
        self.legacy_scene_words = None;
        self.cached_legacy_scene_words = None;
        if self.scene_arena_mutated_externally {
            self.light_table
                .rebuild_from_scene_words(self.scene_arena.arena().words(), &self.cached_palette);
            self.scene_arena_mutated_externally = false;
        }
        self.scene_arena.flush(device, queue)
    }

    /// Borrow the GPU dynamic `VoxelBody` manager.
    #[must_use]
    pub const fn dynamic_bodies(&self) -> &GpuDynamicBodyManager {
        &self.dynamic_bodies
    }

    /// Mutably borrow the GPU dynamic `VoxelBody` manager.
    pub const fn dynamic_bodies_mut(&mut self) -> &mut GpuDynamicBodyManager {
        &mut self.dynamic_bodies
    }

    /// Insert or replace a dynamic `VoxelBody`'s chunks in the dedicated
    /// dynamic S64 arena (never mutating the static world `SceneArena`).
    ///
    /// # Errors
    ///
    /// Returns an error if the dynamic S64 arena budget or body capacity is exceeded.
    pub fn upsert_dynamic_body_chunks<'a>(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
        flags: u32,
        chunks: impl IntoIterator<Item = (ChunkCoord, &'a [MaterialId; CHUNK_VOLUME])>,
    ) -> Result<(), DynamicBodyError> {
        self.dynamic_bodies
            .scene_mut()
            .upsert_body_chunks(id, transform, flags, chunks)
    }

    /// Insert or replace a dynamic `VoxelBody` using pre-built [`S64`] chunks.
    ///
    /// # Errors
    ///
    /// Returns an error if the dynamic S64 arena budget or body capacity is exceeded.
    pub fn upsert_dynamic_body_s64(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
        flags: u32,
        chunks: impl IntoIterator<Item = (ChunkCoord, S64)>,
    ) -> Result<(), DynamicBodyError> {
        self.dynamic_bodies
            .scene_mut()
            .upsert_body_s64(id, transform, flags, chunks)
    }

    /// Incrementally update a single chunk of an existing dynamic `VoxelBody`.
    ///
    /// # Errors
    ///
    /// Returns an error if `id` is unknown or the dynamic S64 arena budget is exceeded.
    pub fn upsert_dynamic_body_chunk_materials(
        &mut self,
        id: u64,
        coord: ChunkCoord,
        materials: &[MaterialId; CHUNK_VOLUME],
    ) -> Result<(), DynamicBodyError> {
        self.dynamic_bodies
            .scene_mut()
            .upsert_body_chunk_materials(id, coord, materials)
    }

    /// Update ONLY the rigid transform of dynamic body `id` (descriptor-only;
    /// zero S64 rebuild and zero voxel payload upload).
    ///
    /// # Errors
    ///
    /// Returns [`DynamicBodyError::UnknownBody`] if `id` is not registered.
    pub fn set_dynamic_body_transform(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
    ) -> Result<(), DynamicBodyError> {
        self.dynamic_bodies
            .scene_mut()
            .set_body_transform(id, transform)
    }

    /// Update current and explicit previous-frame transforms of dynamic body `id`.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicBodyError::UnknownBody`] if `id` is not registered.
    pub fn set_dynamic_body_transforms(
        &mut self,
        id: u64,
        current: DynamicBodyTransform,
        previous: DynamicBodyTransform,
    ) -> Result<(), DynamicBodyError> {
        self.dynamic_bodies
            .scene_mut()
            .set_body_transforms(id, current, previous)
    }

    /// Update active / shadow flags of dynamic body `id` without touching S64.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicBodyError::UnknownBody`] if `id` is not registered.
    pub fn set_dynamic_body_flags(&mut self, id: u64, flags: u32) -> Result<(), DynamicBodyError> {
        self.dynamic_bodies.scene_mut().set_body_flags(id, flags)
    }

    /// Remove dynamic body `id` from the dynamic scene and recycle its S64 blocks.
    pub fn remove_dynamic_body(&mut self, id: u64) -> bool {
        self.dynamic_bodies.scene_mut().remove_body(id)
    }

    fn camera_origin_i64(&self) -> [i64; 3] {
        [
            i64::from(self.camera_origin[0]),
            i64::from(self.camera_origin[1]),
            i64::from(self.camera_origin[2]),
        ]
    }

    /// Flush dirty dynamic S64 ranges and camera-relative body descriptors + BVH
    /// to GPU storage buffers.
    pub fn flush_dynamic_bodies(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> DynamicBodyFlushStats {
        let cam_origin = self.camera_origin_i64();
        let cam_offset = self.camera_offset;
        self.dynamic_bodies
            .flush(device, queue, cam_origin, cam_offset)
    }

    /// Number of active emissive voxel lights currently indexed for `ReSTIR` DI/GI.
    #[must_use]
    pub const fn emissive_light_count(&self) -> usize {
        self.light_table.emissive_count()
    }
    /// Upload analytic spherical planet impostors rendered beyond 4 km.
    pub fn upload_planet_impostors(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        impostors: &[PlanetImpostorGpu],
    ) {
        let fallback = [PlanetImpostorGpu::empty()];
        let data = if impostors.is_empty() {
            &fallback[..]
        } else {
            impostors
        };
        let size = std::mem::size_of_val(data) as u64;
        if self.planet_impostors.size() != size {
            self.planet_impostors = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("present planet impostors"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.planet_impostors, 0, cast_slice(data));
    }

    /// Upload active dynamic `VoxelBody` motion regions so hits inside moving
    /// bodies emit body-relative `rg16float` screen-space motion vectors.
    pub fn upload_body_motions(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        regions: &[BodyMotionRegion],
    ) {
        let fallback = [BodyMotionRegion::empty()];
        let data = if regions.is_empty() {
            &fallback[..]
        } else {
            regions
        };
        let size = std::mem::size_of_val(data) as u64;
        if self.body_motions.size() != size {
            self.body_motions = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("present body motions"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.body_motions, 0, cast_slice(data));
    }

    /// Upload a legacy flat packed scene word slice (used by tests and benchmarks).
    ///
    /// # Panics
    ///
    /// Panics if the legacy scene buffer allocation fails internally.
    pub fn upload_scene_words(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene_words: &[u32],
    ) {
        let size = (std::cmp::max(scene_words.len(), 1) * std::mem::size_of::<u32>()) as u64;
        let recreate = self
            .legacy_scene_words
            .as_ref()
            .is_none_or(|buf| buf.size() != size);
        if recreate {
            self.legacy_scene_words = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("present scene words"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let data: &[u32] = if scene_words.is_empty() {
            &[0]
        } else {
            scene_words
        };
        queue.write_buffer(
            self.legacy_scene_words
                .as_ref()
                .expect("legacy scene buffer created above"),
            0,
            cast_slice(data),
        );
        self.cached_legacy_scene_words = Some(scene_words.to_vec());
        self.light_table
            .rebuild_from_scene_words(scene_words, &self.cached_palette);
    }

    /// Upload the material palette. The registry is fixed for a session, so
    /// the client calls this once at startup rather than per frame.
    ///
    /// # Panics
    ///
    /// Panics if `palette` is empty.
    pub fn upload_material_palette(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        palette: &[MaterialGpu],
    ) {
        assert!(
            !palette.is_empty(),
            "material palette must have at least the empty material"
        );
        let size = std::mem::size_of_val(palette) as u64;
        if self.material_palette.size() != size {
            self.material_palette = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("present material palette"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.material_palette, 0, cast_slice(palette));
        self.cached_palette = palette.to_vec();
        if let Some(words) = &self.cached_legacy_scene_words {
            self.light_table
                .rebuild_from_scene_words(words, &self.cached_palette);
        } else if !self.scene_arena.arena().is_empty() {
            self.light_table
                .rebuild_from_scene_words(self.scene_arena.arena().words(), &self.cached_palette);
        }
    }

    fn dispatch_render_xy(&self, cpass: &mut wgpu::ComputePass<'_>) {
        cpass.dispatch_workgroups(
            self.render_width.div_ceil(8),
            self.render_height.div_ceil(8),
            1,
        );
    }

    fn encode_overlay(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        begin_timestamp: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let overlay_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("overlay bg"),
            layout: &self.overlay_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.render_target_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.overlay_params.as_entire_binding(),
                },
            ],
        });
        let timestamp_writes =
            begin_timestamp.map(|(query_set, idx)| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(idx),
                end_of_pass_write_index: None,
            });
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("overlay"),
            timestamp_writes,
        });
        cpass.set_pipeline(&self.overlay_pipeline);
        cpass.set_bind_group(0, &overlay_bg, &[]);
        self.dispatch_render_xy(&mut cpass);
    }

    fn encode_upscale(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        source_view: &wgpu::TextureView,
        end_timestamp: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let upscale_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present upscale bg"),
            layout: &self.upscale_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.upscale_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.out.as_entire_binding(),
                },
            ],
        });
        let timestamp_writes =
            end_timestamp.map(|(query_set, idx)| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(idx),
            });
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("present upscale compute"),
            timestamp_writes,
        });
        cpass.set_pipeline(&self.upscale_pipeline);
        cpass.set_bind_group(0, &upscale_bg, &[]);
        cpass.dispatch_workgroups(
            self.output_width.div_ceil(8),
            self.output_height.div_ceil(8),
            1,
        );
    }

    fn clear_probe(&self, queue: &wgpu::Queue) {
        queue.write_buffer(
            &self.probe,
            0,
            bytemuck::bytes_of(&InteractionProbe::empty()),
        );
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "per-frame camera translation delta between adjacent frames is small and exact in f32"
    )]
    fn camera_delta_from_prev(&self) -> [f32; 3] {
        [
            (self.camera_origin[0] - self.prev_camera_origin[0]) as f32
                + (self.camera_offset[0] - self.prev_camera_offset[0]),
            (self.camera_origin[1] - self.prev_camera_origin[1]) as f32
                + (self.camera_offset[1] - self.prev_camera_offset[1]),
            (self.camera_origin[2] - self.prev_camera_origin[2]) as f32
                + (self.camera_offset[2] - self.prev_camera_offset[2]),
        ]
    }

    fn sync_restir_uniforms(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.scene_arena_mutated_externally {
            self.light_table
                .rebuild_from_scene_words(self.scene_arena.arena().words(), &self.cached_palette);
            self.scene_arena_mutated_externally = false;
        }
        let light_table_changed = self.light_table.sync_local(
            device,
            queue,
            &self.cached_palette,
            self.sun_dir,
            self.local_up(),
        );
        let spatial_taps = if self.quality.shadow_taps >= 8 { 5 } else { 3 };
        let truncated = u32::from(self.light_table.is_truncated());
        let changed_u32 = u32::from(light_table_changed);
        let di_stride = self.graph_textures.allocated_width;
        let gi_stride = (self.graph_textures.allocated_width / 2).max(1);
        for mode in 0..2u32 {
            let di_params = RestirParams {
                mode,
                spatial_taps,
                reservoir_stride: di_stride,
                light_table_changed: changed_u32,
                max_temporal_m: DEFAULT_DI_MAX_TEMPORAL_M,
                initial_candidates: DEFAULT_DI_INITIAL_CANDIDATES,
                light_table_truncated: truncated,
                pad0: 0,
            };
            queue.write_buffer(
                &self.restir_di_params[mode as usize],
                0,
                bytemuck::bytes_of(&di_params),
            );
            let gi_params = RestirParams {
                mode,
                spatial_taps,
                reservoir_stride: gi_stride,
                light_table_changed: changed_u32,
                max_temporal_m: DEFAULT_GI_MAX_TEMPORAL_M,
                initial_candidates: 1,
                light_table_truncated: truncated,
                pad0: 0,
            };
            queue.write_buffer(
                &self.restir_gi_params[mode as usize],
                0,
                bytemuck::bytes_of(&gi_params),
            );
        }
    }

    /// Encode all compute graph, temporal upscaling, and surface-packing passes
    /// into `encoder`. Native `MetalFX` submits the preceding commands on
    /// `queue` and replaces the encoder. Submit the remaining commands as usual.
    pub fn encode_compute_only(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        preset: u32,
    ) {
        // Upload the 128x128x64 STBN 3D texture and 32x32 R16Float Kulla-Conty
        // multi-scattering LUT once on first frame.
        self.stbn.encode_upload_if_pending(encoder);
        self.kulla_conty.encode_upload_if_pending(encoder);

        self.preset = preset;
        let taau_active = self.should_use_taau(preset);
        let curr_jitter = self.current_jitter(preset);
        self.write_overlay_params(Some(queue));
        self.write_upscale_params(Some(queue), taau_active);

        if is_scene_preset(preset) {
            self.sync_restir_uniforms(device, queue);
        }

        let ts_span: Option<FrameTimestampSpan> = self.gpu_timer.begin_frame();
        let begin_ts =
            ts_span.and_then(|span| self.gpu_timer.query_set().map(|qs| (qs, span.begin_index)));

        if is_scene_preset(preset) {
            let cam_origin = self.camera_origin_i64();
            let cam_offset = self.camera_offset;
            if self
                .dynamic_bodies
                .has_pending_updates(cam_origin, cam_offset)
            {
                let _ = self
                    .dynamic_bodies
                    .flush(device, queue, cam_origin, cam_offset);
            }
            // Copy query_set pointer cleanly via split borrow avoidance:
            // `begin_ts` borrows `self.gpu_timer`, so invoke graph with a
            // separate helper that does not borrow `self.gpu_timer`.
            let _ = begin_ts;
            self.encode_game_graph_with_ts(device, queue, encoder, ts_span);

            if taau_active {
                let curr_hist = self.history_index;
                let prev_hist = 1 - curr_hist;
                let cam_delta = self.camera_delta_from_prev();
                let inputs = TemporalUpscaleInputs {
                    color: &self.render_target_view,
                    pos_depth: &self.graph_textures.pos_depth_views[curr_hist],
                    prev_pos_depth: &self.graph_textures.pos_depth_views[prev_hist],
                    motion: &self.graph_textures.motion_view,
                    normal_material: &self.graph_textures.normal_material_views[curr_hist],
                    prev_normal_material: &self.graph_textures.normal_material_views[prev_hist],
                    exposure: &self.exposure_state,
                    render_extent: (self.render_width, self.render_height),
                    prev_render_extent: (self.prev_render_width, self.prev_render_height),
                    output_extent: (self.output_width, self.output_height),
                    jitter_offset: curr_jitter,
                    camera_delta: cam_delta,
                    sharpen_strength: self.sharpen_strength,
                    reactive_weight: 0.0,
                    history_valid: self.history_valid,
                    reset_history: self.pending_history_reset,
                    is_hdr: matches!(self.format_kind, FormatKind::Rgba16Float),
                };
                self.upscaler.encode(device, queue, encoder, &inputs);
            }
        } else {
            self.clear_probe(queue);
            self.encode_overlay(device, encoder, begin_ts);
            self.history_valid = false;
            self.upscaler.reset_history();
        }

        let source_view = if taau_active {
            self.upscaler.output_view()
        } else {
            &self.render_target_view
        };
        let end_ts =
            ts_span.and_then(|span| self.gpu_timer.query_set().map(|qs| (qs, span.end_index)));
        self.encode_upscale(device, encoder, source_view, end_ts);

        if !cfg!(target_os = "macos")
            && let Some(span) = ts_span
        {
            self.gpu_timer.resolve_and_copy(encoder, span);
        }

        // Commit current camera & ping-pong index for next frame's reprojection.
        if is_scene_preset(preset) {
            self.prev_camera_origin = self.camera_origin;
            self.prev_camera_offset = self.camera_offset;
            self.prev_camera_angles = self.camera_angles;
            self.prev_camera_fov_degrees = self.camera_fov_degrees;
            self.prev_jitter = curr_jitter;
            self.prev_render_width = self.render_width;
            self.prev_render_height = self.render_height;
            self.history_valid = true;
            self.pending_history_reset = false;
            self.history_index = 1 - self.history_index;
        }
    }

    fn encode_game_graph_with_ts(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ts_span: Option<FrameTimestampSpan>,
    ) {
        let extents = ActiveSubExtents::from_render(self.render_width, self.render_height);
        self.write_bloom_mip_params(queue, extents);
        self.atmosphere.write_frame_params(
            queue,
            self.camera_origin,
            self.camera_offset,
            !self.atmosphere_configured_explicitly,
        );
        let update_froxels =
            !self.history_valid || self.pending_history_reset || self.frame_index.is_multiple_of(2);
        self.atmosphere.encode_prepare_cadenced(
            device,
            encoder,
            &self.overlay_params,
            update_froxels,
        );

        let begin_ts =
            ts_span.and_then(|span| self.gpu_timer.query_set().map(|qs| (qs, span.begin_index)));
        self.encode_scene_and_env_passes(device, encoder, extents, begin_ts, None);

        // Particle emit -> S64/radial-gravity/wind update -> 16x16 tile bin ->
        // depth-sorted HDR composite (`hdr_c` -> `hdr_b`, preserving `hdr_a`
        // as untouched pre-atmosphere `shade.wgsl` output).
        let curr_hist = self.history_index;
        let scene_buffer = self
            .legacy_scene_words
            .as_ref()
            .unwrap_or_else(|| self.scene_arena.buffer());
        let particles_rendered = self.particles.encode_passes(
            device,
            queue,
            encoder,
            &self.overlay_params,
            scene_buffer,
            &self.material_palette,
            self.atmosphere.params_buffer(),
            &self.graph_textures.pos_depth_views[curr_hist],
            &self.graph_textures.hdr_c_view,
            &self.graph_textures.hdr_b_view,
            extents.full,
            self.delta_time_s,
        );
        self.last_final_hdr_is_b = particles_rendered;

        self.encode_post_passes(device, encoder, extents, particles_rendered, None);
    }

    /// Execute one full in-game compute frame and return per-pass hardware GPU
    /// durations in milliseconds (requires `wgpu::Features::TIMESTAMP_QUERY`).
    #[expect(
        clippy::too_many_lines,
        reason = "runs full GPU render graph with per-pass timestamp queries"
    )]
    pub fn profile_pass_timings(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: u32,
    ) -> Vec<(String, f32)> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return Vec::new();
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cosmos pass profile encoder"),
        });
        let mut recorder = PassTimestampRecorder::new(device);

        self.stbn.encode_upload_if_pending(&mut encoder);
        self.kulla_conty.encode_upload_if_pending(&mut encoder);
        self.preset = preset;
        let taau_active = self.should_use_taau(preset);
        let curr_jitter = self.current_jitter(preset);
        self.write_overlay_params(Some(queue));
        self.write_upscale_params(Some(queue), taau_active);
        if is_scene_preset(preset) {
            self.sync_restir_uniforms(device, queue);
            let cam_origin = self.camera_origin_i64();
            let cam_offset = self.camera_offset;
            if self
                .dynamic_bodies
                .has_pending_updates(cam_origin, cam_offset)
            {
                let _ = self
                    .dynamic_bodies
                    .flush(device, queue, cam_origin, cam_offset);
            }
            let extents = ActiveSubExtents::from_render(self.render_width, self.render_height);
            self.write_bloom_mip_params(queue, extents);
            self.atmosphere.write_frame_params(
                queue,
                self.camera_origin,
                self.camera_offset,
                !self.atmosphere_configured_explicitly,
            );
            let update_froxels = !self.history_valid
                || self.pending_history_reset
                || self.frame_index.is_multiple_of(2);
            self.atmosphere.encode_prepare_cadenced(
                device,
                &mut encoder,
                &self.overlay_params,
                update_froxels,
            );
            self.encode_scene_and_env_passes(
                device,
                &mut encoder,
                extents,
                None,
                Some(&mut recorder),
            );
            let curr_hist = self.history_index;
            let scene_buffer = self
                .legacy_scene_words
                .as_ref()
                .unwrap_or_else(|| self.scene_arena.buffer());
            let particles_rendered = self.particles.encode_passes(
                device,
                queue,
                &mut encoder,
                &self.overlay_params,
                scene_buffer,
                &self.material_palette,
                self.atmosphere.params_buffer(),
                &self.graph_textures.pos_depth_views[curr_hist],
                &self.graph_textures.hdr_c_view,
                &self.graph_textures.hdr_b_view,
                extents.full,
                self.delta_time_s,
            );
            self.last_final_hdr_is_b = particles_rendered;
            self.encode_post_passes(
                device,
                &mut encoder,
                extents,
                particles_rendered,
                Some(&mut recorder),
            );
            if taau_active {
                let prev_hist = 1 - curr_hist;
                let inputs = TemporalUpscaleInputs {
                    color: &self.render_target_view,
                    pos_depth: &self.graph_textures.pos_depth_views[curr_hist],
                    prev_pos_depth: &self.graph_textures.pos_depth_views[prev_hist],
                    motion: &self.graph_textures.motion_view,
                    normal_material: &self.graph_textures.normal_material_views[curr_hist],
                    prev_normal_material: &self.graph_textures.normal_material_views[prev_hist],
                    exposure: &self.exposure_state,
                    render_extent: (self.render_width, self.render_height),
                    prev_render_extent: (self.prev_render_width, self.prev_render_height),
                    output_extent: (self.output_width, self.output_height),
                    jitter_offset: curr_jitter,
                    camera_delta: self.camera_delta_from_prev(),
                    sharpen_strength: self.sharpen_strength,
                    reactive_weight: 0.0,
                    history_valid: self.history_valid,
                    reset_history: self.pending_history_reset,
                    is_hdr: matches!(self.format_kind, FormatKind::Rgba16Float),
                };
                self.upscaler.encode(device, queue, &mut encoder, &inputs);
            }
            let source_view = if taau_active {
                self.upscaler.output_view()
            } else {
                &self.render_target_view
            };
            self.encode_upscale(device, &mut encoder, source_view, None);
            self.prev_camera_origin = self.camera_origin;
            self.prev_camera_offset = self.camera_offset;
            self.prev_camera_angles = self.camera_angles;
            self.prev_camera_fov_degrees = self.camera_fov_degrees;
            self.prev_jitter = curr_jitter;
            self.prev_render_width = self.render_width;
            self.prev_render_height = self.render_height;
            self.history_valid = true;
            self.pending_history_reset = false;
            self.history_index = 1 - self.history_index;
        }
        recorder.finish_and_read(device, queue, encoder)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "explicit bind-group wiring and dispatch sequence for the scene and environment compute passes"
    )]
    fn encode_scene_and_env_passes(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        extents: ActiveSubExtents,
        begin_timestamp: Option<(&wgpu::QuerySet, u32)>,
        mut profiler: Option<&mut PassTimestampRecorder>,
    ) {
        let curr_hist = self.history_index;
        let prev_hist = 1 - curr_hist;
        let curr_pd_view = &self.graph_textures.pos_depth_views[curr_hist];
        let prev_pd_view = &self.graph_textures.pos_depth_views[prev_hist];
        let curr_nm_view = &self.graph_textures.normal_material_views[curr_hist];
        let prev_nm_view = &self.graph_textures.normal_material_views[prev_hist];
        let curr_gi_hist = &self.graph_textures.gi_history_views[curr_hist];
        let prev_gi_hist = &self.graph_textures.gi_history_views[prev_hist];
        let curr_refl_hist = &self.graph_textures.reflect_history_views[curr_hist];
        let prev_refl_hist = &self.graph_textures.reflect_history_views[prev_hist];

        let scene_buffer = self.active_scene_buffer();
        let dyn_bodies_buf = self.dynamic_bodies.bodies_buffer();
        let dyn_bvh_buf = self.dynamic_bodies.bvh_buffer();
        let dyn_s64_buf = self.dynamic_bodies.s64_buffer();
        let raymarch_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph raymarch bg"),
            layout: &self.graph_pipelines.raymarch_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.probe.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(curr_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(curr_nm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.graph_textures.motion_pack.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.body_motions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.material_palette.as_entire_binding(),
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
            ],
        });

        {
            let timestamp_writes = profiler.as_deref_mut().map_or_else(
                || {
                    begin_timestamp.map(|(query_set, idx)| wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(idx),
                        end_of_pass_write_index: None,
                    })
                },
                |prof| prof.next_writes("raymarch"),
            );
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("raymarch"),
                timestamp_writes,
            });
            cpass.set_pipeline(&self.graph_pipelines.raymarch);
            cpass.set_bind_group(0, &raymarch_bg, &[]);
            self.dispatch_render_xy(&mut cpass);
        }

        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.graph_textures.motion_pack,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.graph_textures.motion_bytes_per_row),
                    rows_per_image: Some(self.graph_textures.allocated_height),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.graph_textures.motion,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.render_width,
                height: self.render_height,
                depth_or_array_layers: 1,
            },
        );

        let shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph shadow bg"),
            layout: &self.graph_pipelines.shadow_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(curr_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.shadow_mask_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(curr_nm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(self.stbn.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.material_palette.as_entire_binding(),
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
            ],
        });
        let restir_di_temporal_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph restir_di temporal bg"),
            layout: &self.graph_pipelines.restir_di_temporal_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(curr_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(curr_nm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.shadow_mask_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.motion_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(prev_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(prev_nm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: self.restir_di_params[0].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: self.graph_textures.di_reservoirs[prev_hist].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: self.graph_textures.di_reservoirs[curr_hist].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.di_active_tiles_views[curr_hist],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: self.light_table.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(self.stbn.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.material_palette.as_entire_binding(),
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
                    binding: 20,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.di_active_tiles_views[prev_hist],
                    ),
                },
            ],
        });
        let restir_di_spatial_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph restir_di spatial bg"),
            layout: &self.graph_pipelines.restir_di_spatial_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(curr_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(curr_nm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.shadow_mask_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.motion_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(prev_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(prev_nm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: self.restir_di_params[1].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: self.graph_textures.di_reservoirs[curr_hist].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: self.graph_textures.di_reservoirs_temp.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.di_out_view),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: self.light_table.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(self.stbn.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.material_palette.as_entire_binding(),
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
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.surface_cache_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 20,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.di_active_tiles_views[curr_hist],
                    ),
                },
            ],
        });

        let curr_half_nd = &self.graph_textures.half_nd_views[curr_hist];
        let prev_half_nd = &self.graph_textures.half_nd_views[prev_hist];

        let gi_temporal_res_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph gi temporal bg"),
            layout: &self.graph_pipelines.gi_temporal_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(curr_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(curr_nm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.gi_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.motion_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(prev_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(prev_nm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: self.restir_gi_params[0].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: self.graph_textures.gi_reservoirs[prev_hist].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: self.graph_textures.gi_reservoirs[curr_hist].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(curr_half_nd),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(prev_half_nd),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: self.light_table.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(self.stbn.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.material_palette.as_entire_binding(),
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
            ],
        });
        let gi_spatial_res_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph gi spatial bg"),
            layout: &self.graph_pipelines.gi_spatial_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(curr_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(curr_nm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.gi_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.motion_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(prev_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(prev_nm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: self.restir_gi_params[1].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: self.graph_textures.gi_reservoirs[curr_hist].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: self.graph_textures.gi_reservoirs_temp.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(curr_half_nd),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: self.light_table.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(self.stbn.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.material_palette.as_entire_binding(),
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
            ],
        });

        let make_denoise_bg = |label: &str,
                               signal_in: &wgpu::TextureView,
                               signal_out: &wgpu::TextureView,
                               history_in: &wgpu::TextureView,
                               denoise_params: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.graph_pipelines.denoise_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.overlay_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(signal_in),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(curr_pd_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(curr_nm_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(signal_out),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: denoise_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(history_in),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(
                            &self.graph_textures.motion_view,
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(prev_pd_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(prev_nm_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(curr_half_nd),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(prev_half_nd),
                    },
                ],
            })
        };

        let gi_temporal_bg = make_denoise_bg(
            "graph denoise gi temporal bg",
            &self.graph_textures.gi_view,
            curr_gi_hist,
            prev_gi_hist,
            &self.denoise_temporal_params,
        );

        let denoise_passes = self.effective_denoise_passes();
        let gi_spatial_bgs = (0..denoise_passes)
            .map(|pass| {
                let (source, destination) = if pass == 0 {
                    (curr_gi_hist, &self.graph_textures.gi_denoised_view)
                } else if pass.is_multiple_of(2) {
                    (
                        &self.graph_textures.gi_view,
                        &self.graph_textures.gi_denoised_view,
                    )
                } else {
                    (
                        &self.graph_textures.gi_denoised_view,
                        &self.graph_textures.gi_view,
                    )
                };
                make_denoise_bg(
                    "graph denoise gi spatial bg",
                    source,
                    destination,
                    prev_gi_hist,
                    &self.denoise_strides[pass as usize],
                )
            })
            .collect::<Vec<_>>();

        let reflect_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph reflect bg"),
            layout: &self.graph_pipelines.reflect_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(curr_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(curr_nm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.reflect_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.surface_cache_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(self.stbn.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.material_palette.as_entire_binding(),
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
                    resource: wgpu::BindingResource::TextureView(self.kulla_conty.e_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 20,
                    resource: wgpu::BindingResource::TextureView(self.kulla_conty.e_avg_view()),
                },
            ],
        });

        let reflect_temporal_bg = make_denoise_bg(
            "graph denoise reflect temporal bg",
            &self.graph_textures.reflect_view,
            curr_refl_hist,
            prev_refl_hist,
            &self.denoise_temporal_params,
        );
        let reflect_spatial_bg = make_denoise_bg(
            "graph denoise reflect spatial bg",
            curr_refl_hist,
            &self.graph_textures.reflect_denoised_view,
            prev_refl_hist,
            &self.denoise_strides[0],
        );

        let sss_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph sss bg"),
            layout: &self.graph_pipelines.sss_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(curr_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(curr_nm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.sss_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.shadow_mask_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.material_palette.as_entire_binding(),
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
            ],
        });

        let shade_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph shade bg"),
            layout: &self.graph_pipelines.shade_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(curr_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(curr_nm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.di_out_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.gi_denoised_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.reflect_denoised_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.sss_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(curr_half_nd),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.surface_cache_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.material_palette.as_entire_binding(),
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
            ],
        });

        let water_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph water bg"),
            layout: &self.graph_pipelines.water_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(curr_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(curr_nm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_c_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.atmosphere.params_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(
                        self.atmosphere.transmittance_view(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::Sampler(
                        self.atmosphere.linear_clamp_sampler(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.material_palette.as_entire_binding(),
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
            ],
        });

        let atmosphere_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph atmosphere bg"),
            layout: &self.graph_pipelines.atmosphere_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(curr_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_c_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.planet_impostors.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.atmosphere.params_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(
                        self.atmosphere.transmittance_view(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(
                        self.atmosphere.multiscatter_view(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(
                        self.atmosphere.active_froxel_view(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(self.atmosphere.starfield_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::Sampler(
                        self.atmosphere.linear_clamp_sampler(),
                    ),
                },
            ],
        });

        let clouds_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph clouds bg"),
            layout: &self.graph_pipelines.clouds_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(curr_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_c_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.atmosphere.params_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(
                        self.atmosphere.transmittance_view(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(self.atmosphere.weather_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(self.atmosphere.cloud_base_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(
                        self.atmosphere.cloud_detail_view(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Sampler(
                        self.atmosphere.linear_clamp_sampler(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::Sampler(
                        self.atmosphere.linear_repeat_sampler(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(self.stbn.view()),
                },
            ],
        });

        let volumetric_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph volumetric bg"),
            layout: &self.graph_pipelines.volumetric_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(curr_pd_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.vol_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.atmosphere.params_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(
                        self.atmosphere.transmittance_view(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(
                        self.atmosphere.linear_clamp_sampler(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(self.stbn.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.material_palette.as_entire_binding(),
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
            ],
        });

        let mut dispatch_step = |encoder: &mut wgpu::CommandEncoder,
                                 label: &str,
                                 pipeline: &wgpu::ComputePipeline,
                                 bind_group: &wgpu::BindGroup,
                                 extent: (u32, u32)| {
            let timestamp_writes = profiler.as_deref_mut().and_then(|p| p.next_writes(label));
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes,
            });
            cpass.set_pipeline(pipeline);
            cpass.set_bind_group(0, bind_group, &[]);
            cpass.dispatch_workgroups(extent.0.div_ceil(8), extent.1.div_ceil(8), 1);
        };

        let shadow_pipeline = if self.history_valid && !self.pending_history_reset {
            &self.graph_pipelines.shadow_1tap
        } else {
            &self.graph_pipelines.shadow
        };
        dispatch_step(encoder, "shadow", shadow_pipeline, &shadow_bg, extents.full);
        #[expect(clippy::cast_precision_loss)]
        let cam_world_m = [
            self.camera_origin[0] as f32 + self.camera_offset[0],
            self.camera_origin[1] as f32 + self.camera_offset[1],
            self.camera_origin[2] as f32 + self.camera_offset[2],
        ];
        let (di_tiles_w, di_tiles_h) = self.graph_textures.di_active_tiles_dims;
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.graph_textures.di_active_tiles_zero,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.graph_textures.di_active_tiles_bytes_per_row),
                    rows_per_image: Some(di_tiles_h),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.graph_textures.di_active_tiles[curr_hist],
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: di_tiles_w,
                height: di_tiles_h,
                depth_or_array_layers: 1,
            },
        );
        if self.light_table.has_emissives_within(cam_world_m, 96.0) {
            dispatch_step(
                encoder,
                "restir_di_temporal",
                &self.graph_pipelines.restir_di_temporal,
                &restir_di_temporal_bg,
                extents.full,
            );
        }
        dispatch_step(
            encoder,
            "restir_di_spatial",
            &self.graph_pipelines.restir_di_spatial,
            &restir_di_spatial_bg,
            extents.full,
        );
        if self.history_valid && !self.pending_history_reset {
            let half_checker = (extents.half.0.div_ceil(2), extents.half.1);
            dispatch_step(
                encoder,
                "gi_temporal_checker",
                &self.graph_pipelines.gi_temporal_checker,
                &gi_temporal_res_bg,
                half_checker,
            );
            dispatch_step(
                encoder,
                "gi_temporal_reproject",
                &self.graph_pipelines.gi_temporal_reproject,
                &gi_temporal_res_bg,
                half_checker,
            );
        } else {
            dispatch_step(
                encoder,
                "gi_temporal",
                &self.graph_pipelines.gi_temporal,
                &gi_temporal_res_bg,
                extents.half,
            );
        }
        dispatch_step(
            encoder,
            "gi_spatial",
            &self.graph_pipelines.gi_spatial,
            &gi_spatial_res_bg,
            extents.half,
        );
        dispatch_step(
            encoder,
            "denoise_gi_temporal",
            &self.graph_pipelines.denoise_temporal,
            &gi_temporal_bg,
            extents.half,
        );
        for bg in &gi_spatial_bgs {
            dispatch_step(
                encoder,
                "denoise_gi_spatial",
                &self.graph_pipelines.denoise_spatial,
                bg,
                extents.half,
            );
        }
        if denoise_passes.is_multiple_of(2) {
            encoder.copy_texture_to_texture(
                self.graph_textures.gi.as_image_copy(),
                self.graph_textures.gi_denoised.as_image_copy(),
                wgpu::Extent3d {
                    width: extents.half.0,
                    height: extents.half.1,
                    depth_or_array_layers: 1,
                },
            );
        }
        dispatch_step(
            encoder,
            "reflect",
            &self.graph_pipelines.reflect,
            &reflect_bg,
            extents.half,
        );
        dispatch_step(
            encoder,
            "denoise_reflect_temporal",
            &self.graph_pipelines.denoise_temporal,
            &reflect_temporal_bg,
            extents.half,
        );
        dispatch_step(
            encoder,
            "denoise_reflect_spatial",
            &self.graph_pipelines.denoise_spatial,
            &reflect_spatial_bg,
            extents.half,
        );
        dispatch_step(
            encoder,
            "sss",
            &self.graph_pipelines.sss,
            &sss_bg,
            extents.half,
        );
        dispatch_step(
            encoder,
            "shade",
            &self.graph_pipelines.shade,
            &shade_bg,
            extents.full,
        );
        dispatch_step(
            encoder,
            "water",
            &self.graph_pipelines.water,
            &water_bg,
            // Each 16x8 water workgroup covers two adjacent 8x8 tiles.
            (extents.full.0.div_ceil(2), extents.full.1),
        );
        dispatch_step(
            encoder,
            "atmosphere",
            &self.graph_pipelines.atmosphere,
            &atmosphere_bg,
            extents.full,
        );
        dispatch_step(
            encoder,
            "clouds",
            &self.graph_pipelines.clouds,
            &clouds_bg,
            extents.full,
        );
        dispatch_step(
            encoder,
            "volumetric",
            &self.graph_pipelines.volumetric,
            &volumetric_bg,
            extents.quarter,
        );
    }

    #[expect(
        clippy::too_many_lines,
        reason = "explicit bind-group wiring for 64-bin exposure histogram, multi-mip bloom pyramid, and composite"
    )]
    fn encode_post_passes(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        extents: ActiveSubExtents,
        particles_rendered: bool,
        mut profiler: Option<&mut PassTimestampRecorder>,
    ) {
        let final_hdr_view = if particles_rendered {
            &self.graph_textures.hdr_b_view
        } else {
            &self.graph_textures.hdr_c_view
        };
        // 1. 64-bin parallel log-luminance histogram + dt-scaled asymmetric pupil adaptation.
        encoder.clear_buffer(&self.exposure_histogram, 0, None);
        let exposure_hist_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph exposure histogram bg"),
            layout: &self.graph_pipelines.exposure_histogram_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(final_hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.exposure_histogram.as_entire_binding(),
                },
            ],
        });
        {
            let timestamp_writes = profiler
                .as_deref_mut()
                .and_then(|p| p.next_writes("exposure_histogram"));
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("exposure_histogram"),
                timestamp_writes,
            });
            cpass.set_pipeline(&self.graph_pipelines.exposure_histogram);
            cpass.set_bind_group(0, &exposure_hist_bg, &[]);
            cpass.dispatch_workgroups(extents.full.0.div_ceil(32), extents.full.1.div_ceil(32), 1);
        }

        let exposure_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph exposure bg"),
            layout: &self.graph_pipelines.exposure_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.exposure_state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.exposure_histogram.as_entire_binding(),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("exposure_adapt"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.graph_pipelines.exposure);
            cpass.set_bind_group(0, &exposure_bg, &[]);
            cpass.dispatch_workgroups(1, 1, 1);
        }

        let mut dispatch_step = |encoder: &mut wgpu::CommandEncoder,
                                 label: &str,
                                 pipeline: &wgpu::ComputePipeline,
                                 bind_group: &wgpu::BindGroup,
                                 extent: (u32, u32)| {
            let timestamp_writes = profiler.as_deref_mut().and_then(|p| p.next_writes(label));
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes,
            });
            cpass.set_pipeline(pipeline);
            cpass.set_bind_group(0, bind_group, &[]);
            cpass.dispatch_workgroups(extent.0.div_ceil(8), extent.1.div_ceil(8), 1);
        };

        // 2. Tier-scaled 4/6-mip 13-tap bloom pyramid (`Standard = 4`, `High = 6`).
        let bloom_mips = (self.quality.bloom_mips as usize).clamp(2, MAX_BLOOM_MIPS);
        let bloom_extract_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph bloom_extract bg"),
            layout: &self.graph_pipelines.bloom_extract_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(final_hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.bloom_down_views[0],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.exposure_state.as_entire_binding(),
                },
            ],
        });
        dispatch_step(
            encoder,
            "bloom_extract",
            &self.graph_pipelines.bloom_extract,
            &bloom_extract_bg,
            extents.bloom_mips[0],
        );

        for level in 0..(bloom_mips - 1) {
            let down_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("graph bloom_downsample bg"),
                layout: &self.graph_pipelines.bloom_downsample_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(
                            &self.graph_textures.bloom_down_views[level],
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            &self.graph_textures.bloom_down_views[level + 1],
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.bloom_down_params[level].as_entire_binding(),
                    },
                ],
            });
            dispatch_step(
                encoder,
                "bloom_downsample",
                &self.graph_pipelines.bloom_downsample,
                &down_bg,
                extents.bloom_mips[level + 1],
            );
        }

        for level in (0..(bloom_mips - 1)).rev() {
            let small_view = if level == bloom_mips - 2 {
                &self.graph_textures.bloom_down_views[level + 1]
            } else {
                &self.graph_textures.bloom_up_views[level + 1]
            };
            let up_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("graph bloom_upsample bg"),
                layout: &self.graph_pipelines.bloom_upsample_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(small_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            &self.graph_textures.bloom_down_views[level],
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            &self.graph_textures.bloom_up_views[level],
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.bloom_up_params[level].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(
                            self.atmosphere.linear_clamp_sampler(),
                        ),
                    },
                ],
            });
            dispatch_step(
                encoder,
                "bloom_upsample",
                &self.graph_pipelines.bloom_upsample,
                &up_bg,
                extents.bloom_mips[level],
            );
        }

        // 3. Final HDR/LDR composite.
        let curr_hist = self.history_index;
        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph composite bg"),
            layout: &self.graph_pipelines.composite_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(final_hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.bloom_up_views[0],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.vol_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.exposure_state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.render_target_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.pos_depth_views[curr_hist],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.normal_material_views[curr_hist],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::Sampler(
                        self.atmosphere.linear_clamp_sampler(),
                    ),
                },
            ],
        });
        dispatch_step(
            encoder,
            "composite",
            &self.graph_pipelines.composite,
            &composite_bg,
            extents.full,
        );
    }

    /// Encode compute passes, copy the packed output buffer to `frame`, and
    /// submit along with non-blocking interaction-probe and GPU-timestamp readbacks.
    pub fn encode_and_present(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &wgpu::SurfaceTexture,
        preset: u32,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("present encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, preset);
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.out,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.output_bytes_per_row),
                    rows_per_image: Some(self.output_height),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &frame.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.output_width,
                height: self.output_height,
                depth_or_array_layers: 1,
            },
        );
        self.probe_readback.encode(&mut encoder, &self.probe);

        queue.submit(Some(encoder.finish()));
        self.probe_readback.start_mapping();
        self.gpu_timer.submitted(queue);
    }
}

const fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32 & 1) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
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

impl ComputePresenter {
    /// Execute the compute pipeline and read back the raw surface-formatted
    /// bytes produced by the present upscale pass.
    ///
    /// # Panics
    ///
    /// Panics if GPU buffer mapping fails or the internal callback mutex is
    /// poisoned.
    pub fn render_to_surface_bytes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: u32,
    ) -> PresentedSurfaceBytes {
        let out_size = u64::from(self.output_bytes_per_row) * u64::from(self.output_height);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present surface readback"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("present readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, preset);
        encoder.copy_buffer_to_buffer(&self.out, 0, &readback, 0, out_size);
        queue.submit(Some(encoder.finish()));
        self.gpu_timer.submitted(queue);

        let slice = readback.slice(..);
        let mapped = std::sync::Arc::new(std::sync::Mutex::new(None));
        let mapped_clone = mapped.clone();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            *mapped_clone
                .lock()
                .expect("present readback callback lock poisoned") = Some(result);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let result = mapped
            .lock()
            .expect("present readback result lock poisoned")
            .take()
            .expect("present readback callback did not run");
        result.expect("present readback failed");

        let bytes = slice.get_mapped_range().to_vec();
        readback.unmap();

        PresentedSurfaceBytes {
            width: self.output_width,
            height: self.output_height,
            bytes_per_pixel: self.format_kind.bytes_per_pixel(),
            bytes_per_row: self.output_bytes_per_row,
            bytes,
        }
    }

    /// Execute an in-game frame and read back the active `Rg16Float` motion
    /// vector attachment decoded to `[f32; 2]` per pixel `(prev_uv - curr_uv)`.
    pub fn render_and_readback_motion(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 2]>) {
        let w = self.render_width;
        let h = self.render_height;
        let bpr = align_to(w * 4, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let size = u64::from(bpr) * u64::from(h);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("motion readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("motion readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, IN_GAME_PRESET);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.graph_textures.motion,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        self.gpu_timer.submitted(queue);

        let bytes = map_read_buffer_blocking(device, &readback);
        let mut vectors = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            let row_start = (y * bpr) as usize;
            let row = &bytes[row_start..row_start + (w * 4) as usize];
            for px in row.as_chunks::<4>().0 {
                let vx = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
                let vy = f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
                vectors.push([vx, vy]);
            }
        }
        (w, h, vectors)
    }

    /// Execute an in-game frame and read back the active half-resolution
    /// temporally+spatially denoised GI texture (`Rgba16Float`) decoded to
    /// `[f32; 4]` per half-res pixel.
    pub fn render_and_readback_gi_denoised(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let half_w = (self.render_width / 2).max(1);
        let half_h = (self.render_height / 2).max(1);
        let bpr = align_to(half_w * 8, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let size = u64::from(bpr) * u64::from(half_h);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gi denoised readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gi denoised readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, IN_GAME_PRESET);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.graph_textures.gi_denoised,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(half_h),
                },
            },
            wgpu::Extent3d {
                width: half_w,
                height: half_h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        self.gpu_timer.submitted(queue);

        let bytes = map_read_buffer_blocking(device, &readback);
        let mut rgba = Vec::with_capacity((half_w * half_h) as usize);
        for y in 0..half_h {
            let row_start = (y * bpr) as usize;
            let row = &bytes[row_start..row_start + (half_w * 8) as usize];
            for px in row.as_chunks::<8>().0 {
                rgba.push([
                    f16_to_f32(u16::from_le_bytes([px[0], px[1]])),
                    f16_to_f32(u16::from_le_bytes([px[2], px[3]])),
                    f16_to_f32(u16::from_le_bytes([px[4], px[5]])),
                    f16_to_f32(u16::from_le_bytes([px[6], px[7]])),
                ]);
            }
        }
        (half_w, half_h, rgba)
    }

    fn render_and_readback_rgba16f_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        label: &str,
        select_tex: impl FnOnce(&GraphTextures) -> &wgpu::Texture,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let bpr = align_to(width * 8, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let size = u64::from(bpr) * u64::from(height);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        self.encode_compute_only(device, queue, &mut encoder, IN_GAME_PRESET);
        let texture = select_tex(&self.graph_textures);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        self.gpu_timer.submitted(queue);

        let bytes = map_read_buffer_blocking(device, &readback);
        let mut rgba = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            let row_start = (y * bpr) as usize;
            let row = &bytes[row_start..row_start + (width * 8) as usize];
            for px in row.as_chunks::<8>().0 {
                rgba.push([
                    f16_to_f32(u16::from_le_bytes([px[0], px[1]])),
                    f16_to_f32(u16::from_le_bytes([px[2], px[3]])),
                    f16_to_f32(u16::from_le_bytes([px[4], px[5]])),
                    f16_to_f32(u16::from_le_bytes([px[6], px[7]])),
                ]);
            }
        }
        (width, height, rgba)
    }

    /// Execute an in-game frame and read back the half-resolution raw GGX
    /// reflection output (`Rgba16Float`) before temporal-spatial denoising.
    pub fn render_and_readback_reflect_raw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let half_w = (self.render_width / 2).max(1);
        let half_h = (self.render_height / 2).max(1);
        self.render_and_readback_rgba16f_texture(
            device,
            queue,
            half_w,
            half_h,
            "reflect raw readback",
            |t| &t.reflect,
        )
    }

    /// Execute an in-game frame and read back the half-resolution denoised GGX
    /// reflection texture (`Rgba16Float`).
    pub fn render_and_readback_reflect_denoised(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let half_w = (self.render_width / 2).max(1);
        let half_h = (self.render_height / 2).max(1);
        self.render_and_readback_rgba16f_texture(
            device,
            queue,
            half_w,
            half_h,
            "reflect denoised readback",
            |t| &t.reflect_denoised,
        )
    }

    /// Execute an in-game frame and read back the half-resolution subsurface
    /// scattering radiance texture (`Rgba16Float`) from `sss.wgsl`.
    pub fn render_and_readback_sss(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let (half_w, half_h) =
            ActiveSubExtents::from_render(self.render_width, self.render_height).half;
        self.render_and_readback_rgba16f_texture(
            device,
            queue,
            half_w,
            half_h,
            "sss readback",
            |t| &t.sss,
        )
    }

    /// Execute an in-game frame and read back the pre-atmosphere linear HDR
    /// shaded radiance texture (`Rgba16Float`) emitted by `shade.wgsl`.
    pub fn render_and_readback_hdr_shaded(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let w = self.render_width;
        let h = self.render_height;
        self.render_and_readback_rgba16f_texture(device, queue, w, h, "hdr shaded readback", |t| {
            &t.hdr_a
        })
    }

    /// Execute an in-game frame and read back the pre-post-process linear HDR
    /// radiance buffer (`hdr_a`, output of `shade.wgsl` before atmosphere/bloom/
    /// exposure/tonemapping) for physical transport verification against the
    /// path-traced reference.
    pub fn render_and_readback_hdr_lit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let w = self.render_width;
        let h = self.render_height;
        self.render_and_readback_rgba16f_texture(device, queue, w, h, "hdr_lit readback", |t| {
            &t.hdr_a
        })
    }

    /// Execute an in-game frame and read back the full-resolution `ReSTIR` DI
    /// direct illumination buffer (`di_out`, linear HDR radiance).
    pub fn render_and_readback_di(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let w = self.render_width;
        let h = self.render_height;
        self.render_and_readback_rgba16f_texture(device, queue, w, h, "restir_di readback", |t| {
            &t.di_out
        })
    }

    /// Execute the compute pipeline and decode the 8-bit surface buffer into
    /// tightly packed RGB bytes.
    ///
    /// # Panics
    ///
    /// Panics if this presenter was not created with an 8-bit sRGB surface
    /// format (`Bgra8UnormSrgb` or `Rgba8UnormSrgb`).
    pub fn render_to_rgb(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: u32,
    ) -> PresentedRgbFrame {
        assert!(
            matches!(
                self.format_kind,
                FormatKind::Bgra8Srgb | FormatKind::Rgba8Srgb
            ),
            "rgb capture requires an 8-bit sRGB presenter"
        );
        let raw = self.render_to_surface_bytes(device, queue, preset);
        let mut rgb = Vec::with_capacity((raw.width * raw.height * 3) as usize);
        for y in 0..raw.height {
            let row_start = (y * raw.bytes_per_row) as usize;
            let row = &raw.bytes[row_start..row_start + (raw.width * 4) as usize];
            match self.format_kind {
                FormatKind::Bgra8Srgb => {
                    for px in row.as_chunks::<4>().0 {
                        rgb.extend_from_slice(&[px[2], px[1], px[0]]);
                    }
                }
                FormatKind::Rgba8Srgb => {
                    for px in row.as_chunks::<4>().0 {
                        rgb.extend_from_slice(&[px[0], px[1], px[2]]);
                    }
                }
                FormatKind::Rgba16Float => unreachable!("guarded by assertion above"),
            }
        }

        PresentedRgbFrame {
            width: raw.width,
            height: raw.height,
            rgb,
        }
    }

    /// Execute the HDR compute pipeline and decode linear scRGB `Rgba16Float`
    /// surface output into `[f32; 4]` pixels.
    ///
    /// # Panics
    ///
    /// Panics if this presenter was not created with `Rgba16Float`.
    pub fn render_to_hdr_f32(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: u32,
    ) -> PresentedHdrFrame {
        assert!(
            matches!(self.format_kind, FormatKind::Rgba16Float),
            "hdr capture requires an Rgba16Float presenter"
        );
        let raw = self.render_to_surface_bytes(device, queue, preset);
        let mut rgba = Vec::with_capacity((raw.width * raw.height) as usize);
        for y in 0..raw.height {
            let row_start = (y * raw.bytes_per_row) as usize;
            let row = &raw.bytes[row_start..row_start + (raw.width * 8) as usize];
            for px in row.as_chunks::<8>().0 {
                let r = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
                let g = f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
                let b = f16_to_f32(u16::from_le_bytes([px[4], px[5]]));
                let a = f16_to_f32(u16::from_le_bytes([px[6], px[7]]));
                rgba.push([r, g, b, a]);
            }
        }
        PresentedHdrFrame {
            width: raw.width,
            height: raw.height,
            rgba,
        }
    }

    /// Snapshot the current camera and sun state for [`ReferenceRenderer`].
    #[must_use]
    pub const fn reference_camera(&self) -> ReferenceCamera {
        ReferenceCamera {
            origin: self.camera_origin,
            offset: self.camera_offset,
            yaw_radians: self.camera_angles[0],
            pitch_radians: self.camera_angles[1],
            fov_degrees: self.camera_fov_degrees,
            sun_direction: self.sun_dir,
        }
    }

    /// Active GPU scene storage buffer (either legacy packed words or persistent arena).
    #[must_use]
    pub fn scene_storage_buffer(&self) -> &wgpu::Buffer {
        self.active_scene_buffer()
    }

    /// Uploaded GPU material palette storage buffer.
    #[must_use]
    pub const fn material_palette_buffer(&self) -> &wgpu::Buffer {
        &self.material_palette
    }

    /// Uploaded GPU planet impostors storage buffer.
    #[must_use]
    pub const fn planet_impostors_buffer(&self) -> &wgpu::Buffer {
        &self.planet_impostors
    }

    /// Output swapchain dimensions `(width, height)`.
    #[must_use]
    pub const fn output_dimensions(&self) -> (u32, u32) {
        (self.output_width, self.output_height)
    }

    /// Internal render dimensions `(width, height)` after `RenderScale`.
    #[must_use]
    pub const fn render_dimensions(&self) -> (u32, u32) {
        (self.render_width, self.render_height)
    }

    fn readback_rgba16f_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
        label: &str,
    ) -> LinearHdrImage {
        let bytes_per_row = align_to(width * 8, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let size = u64::from(bytes_per_row) * u64::from(height);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let mapped = std::sync::Arc::new(std::sync::Mutex::new(None));
        let mapped_clone = mapped.clone();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            *mapped_clone
                .lock()
                .expect("texture readback callback lock poisoned") = Some(result);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        mapped
            .lock()
            .expect("texture readback result lock poisoned")
            .take()
            .expect("texture readback callback did not run")
            .expect("texture readback failed");

        let bytes = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((width as usize) * (height as usize));
        for y in 0..height {
            let row_start = (y * bytes_per_row) as usize;
            let row = &bytes[row_start..row_start + (width * 8) as usize];
            for px in row.as_chunks::<8>().0 {
                let r = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
                let g = f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
                let b = f16_to_f32(u16::from_le_bytes([px[4], px[5]]));
                pixels.push([r, g, b]);
            }
        }
        drop(bytes);
        readback.unmap();

        LinearHdrImage::new(width, height, pixels)
    }

    /// Execute the real-time compute graph and read back the pre-post-processing
    /// linear-HDR radiance buffer (`hdr_b`, directly after shading and
    /// atmosphere, before bloom, eye adaptation, tone mapping, and upscaling).
    ///
    /// # Panics
    ///
    /// Panics if `preset` is not a voxel scene preset or if GPU buffer mapping fails.
    pub fn render_to_linear_hdr(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: u32,
    ) -> LinearHdrImage {
        assert!(
            is_scene_preset(preset),
            "linear-HDR radiance capture requires a voxel scene preset (got {preset})"
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("linear hdr readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, preset);
        let final_hdr_tex = if self.last_final_hdr_is_b {
            &self.graph_textures.hdr_b
        } else {
            &self.graph_textures.hdr_c
        };
        let image = Self::readback_rgba16f_texture(
            device,
            queue,
            encoder,
            final_hdr_tex,
            self.render_width,
            self.render_height,
            "graph hdr_b readback",
        );
        self.gpu_timer.submitted(queue);
        image
    }

    /// Execute the real-time compute graph and read back the half-resolution
    /// bloom pyramid output (`bloom_up0`) for dedicated post-processing assertions.
    ///
    /// # Panics
    ///
    /// Panics if `preset` is not a voxel scene preset or if GPU buffer mapping fails.
    pub fn render_and_read_bloom(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: u32,
    ) -> LinearHdrImage {
        assert!(
            is_scene_preset(preset),
            "bloom readback requires a voxel scene preset (got {preset})"
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bloom readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, preset);
        let (bw, bh) =
            ActiveSubExtents::from_render(self.render_width, self.render_height).bloom_mips[0];
        let image = Self::readback_rgba16f_texture(
            device,
            queue,
            encoder,
            &self.graph_textures.bloom_up[0],
            bw,
            bh,
            "graph bloom_up0 readback",
        );
        self.gpu_timer.submitted(queue);
        image
    }

    /// Read back the current persisted eye-adaptation exposure multiplier.
    ///
    /// # Panics
    ///
    /// Panics if GPU staging buffer mapping fails.
    #[must_use]
    pub fn read_exposure_state(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> f32 {
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("exposure state readback"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("exposure readback encoder"),
        });
        encoder.copy_buffer_to_buffer(&self.exposure_state, 0, &readback, 0, 16);
        queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let mapped = std::sync::Arc::new(std::sync::Mutex::new(None));
        let mapped_clone = mapped.clone();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            *mapped_clone
                .lock()
                .expect("exposure readback callback lock poisoned") = Some(result);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        mapped
            .lock()
            .expect("exposure readback result lock poisoned")
            .take()
            .expect("exposure readback callback did not run")
            .expect("exposure readback failed");

        let bytes = slice.get_mapped_range();
        let state: &[f32] = cast_slice(&bytes);
        let value = state[0];
        drop(bytes);
        readback.unmap();
        value
    }

    /// Reset the persisted eye-adaptation state (useful for deterministic step
    /// response tests and camera teleports).
    ///
    /// # Panics
    ///
    /// Panics if `value` is not finite and strictly positive.
    pub fn reset_exposure_state(&self, queue: &wgpu::Queue, value: f32) {
        assert!(
            value.is_finite() && value > 0.0,
            "exposure state must be positive and finite"
        );
        let avg_lum = (0.18 / value).max(0.0005);
        let data: [f32; 4] = [value, avg_lum.log2(), avg_lum, 0.0];
        queue.write_buffer(&self.exposure_state, 0, cast_slice(&data));
    }

    /// Capture a high-quality path-traced reference frame of the currently
    /// loaded scene, camera, material palette, and planet impostors (used by
    /// Screenshot Mode and reference validation).
    #[must_use]
    pub fn capture_reference_screenshot(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &ReferenceConfig,
    ) -> LinearHdrImage {
        let renderer = ReferenceRenderer::new(device);
        renderer.render_presenter_scene(device, queue, self, config)
    }

    /// The freshest interaction probe the GPU has handed back, without waiting
    /// for the frame in flight. See [`ProbeReadback`] for why this never blocks.
    pub fn collect_interaction_probe(&mut self, device: &wgpu::Device) -> InteractionProbe {
        self.probe_readback.poll(device)
    }

    /// Drop the retained target when leaving a session, so the next one does
    /// not start out pointing at a voxel from the previous world.
    pub const fn forget_interaction_probe(&mut self) {
        self.probe_readback.reset_latest();
    }

    /// Execute an in-game frame and read back the pre-composite linear HDR
    /// buffer (`hdr_b`, `Rgba16Float`) decoded to `[f32; 4]` per render pixel.
    pub fn render_and_readback_hdr_buffer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let w = self.render_width;
        let h = self.render_height;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hdr buffer readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, IN_GAME_PRESET);
        let final_hdr_tex = if self.last_final_hdr_is_b {
            &self.graph_textures.hdr_b
        } else {
            &self.graph_textures.hdr_c
        };
        let rgba = readback_rgba16f_texture(device, queue, encoder, final_hdr_tex, w, h);
        self.gpu_timer.submitted(queue);
        (w, h, rgba)
    }

    /// Execute an in-game frame and read back the quarter-resolution volumetric
    /// light-shaft buffer (`Rgba16Float`) decoded to `[f32; 4]`.
    pub fn render_and_readback_volumetric(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let (quarter_w, quarter_h) =
            ActiveSubExtents::from_render(self.render_width, self.render_height).quarter;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("volumetric readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, IN_GAME_PRESET);
        let rgba = readback_rgba16f_texture(
            device,
            queue,
            encoder,
            &self.graph_textures.vol,
            quarter_w,
            quarter_h,
        );
        self.gpu_timer.submitted(queue);
        (quarter_w, quarter_h, rgba)
    }

    /// Execute an in-game frame and read back the final upsampled bloom pyramid
    /// mip 0 (`Rgba16Float`) decoded to `[f32; 4]`.
    pub fn render_and_readback_bloom(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let half_w = (self.render_width / 2).max(1);
        let half_h = (self.render_height / 2).max(1);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bloom readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, IN_GAME_PRESET);
        let rgba = readback_rgba16f_texture(
            device,
            queue,
            encoder,
            &self.graph_textures.bloom_up[0],
            half_w,
            half_h,
        );
        self.gpu_timer.submitted(queue);
        (half_w, half_h, rgba)
    }

    /// Read back the persisted eye-adaptation state `[exposure, adapted_log_lum, avg_lum, 0]`.
    #[must_use]
    pub fn readback_exposure_state(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> [f32; 4] {
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("exposure state readback"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("exposure state readback encoder"),
        });
        encoder.copy_buffer_to_buffer(&self.exposure_state, 0, &readback, 0, 16);
        queue.submit(Some(encoder.finish()));
        let bytes = map_read_buffer_blocking(device, &readback);
        let floats: &[f32] = bytemuck::cast_slice(&bytes);
        [floats[0], floats[1], floats[2], floats[3]]
    }

    /// Read back the GPU particle free-list counters `(free_count, alive_count)`.
    #[must_use]
    pub fn readback_particle_counters(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (i32, u32) {
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particle counters readback"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("particle counters readback encoder"),
        });
        encoder.copy_buffer_to_buffer(self.particles.counters_buffer(), 0, &readback, 0, 16);
        queue.submit(Some(encoder.finish()));
        let bytes = map_read_buffer_blocking(device, &readback);
        let free_count = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let alive_count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        (free_count, alive_count)
    }

    /// Read back the precomputed 256x64 Bruneton transmittance LUT (`Rgba16Float`).
    #[must_use]
    pub fn readback_transmittance_lut(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Vec<[f32; 4]> {
        let encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("transmittance lut readback encoder"),
        });
        readback_rgba16f_texture(
            device,
            queue,
            encoder,
            self.atmosphere.transmittance_texture(),
            crate::atmosphere::TRANSMITTANCE_LUT_WIDTH,
            crate::atmosphere::TRANSMITTANCE_LUT_HEIGHT,
        )
    }
}

fn readback_rgba16f_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut encoder: wgpu::CommandEncoder,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<[f32; 4]> {
    let bpr = align_to(width * 8, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let size = u64::from(bpr) * u64::from(height);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rgba16f texture readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let bytes = map_read_buffer_blocking(device, &readback);
    let mut rgba = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        let row_start = (y * bpr) as usize;
        let row = &bytes[row_start..row_start + (width * 8) as usize];
        for px in row.as_chunks::<8>().0 {
            rgba.push([
                f16_to_f32(u16::from_le_bytes([px[0], px[1]])),
                f16_to_f32(u16::from_le_bytes([px[2], px[3]])),
                f16_to_f32(u16::from_le_bytes([px[4], px[5]])),
                f16_to_f32(u16::from_le_bytes([px[6], px[7]])),
            ]);
        }
    }
    rgba
}

fn map_read_buffer_blocking(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u8> {
    let slice = buffer.slice(..);
    let mapped = std::sync::Arc::new(std::sync::Mutex::new(None));
    let mapped_clone = mapped.clone();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        *mapped_clone
            .lock()
            .expect("buffer readback callback lock poisoned") = Some(result);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let result = mapped
        .lock()
        .expect("buffer readback result lock poisoned")
        .take()
        .expect("buffer readback callback did not run");
    result.expect("buffer readback failed");
    let bytes = slice.get_mapped_range().to_vec();
    buffer.unmap();
    bytes
}

impl GpuContext {
    /// Render the compute graph into `frame` and return the latest interaction probe.
    pub fn render_compute_to_surface(
        &mut self,
        frame: &wgpu::SurfaceTexture,
        preset: u32,
    ) -> InteractionProbe {
        self.presenter
            .encode_and_present(&self.device, &self.queue, frame, preset);
        self.presenter.collect_interaction_probe(&self.device)
    }

    /// Acquire the next swapchain frame, render the compute graph, and present it.
    pub fn present_compute(&mut self, preset: u32) -> Option<InteractionProbe> {
        let frame = self.acquire_surface_frame()?;
        let probe = self.render_compute_to_surface(&frame, preset);
        frame.present();
        Some(probe)
    }
    /// Render the active world through the built-in `REFERENCE_MODE` compute
    /// path tracer for pause-menu Screenshot Mode.
    #[must_use]
    pub fn capture_reference_screenshot(&self, config: &ReferenceConfig) -> LinearHdrImage {
        self.presenter
            .capture_reference_screenshot(&self.device, &self.queue, config)
    }

    /// Poll hardware GPU timestamps and update DRS with zero texture allocations.
    pub fn update_drs(
        &mut self,
        controller: &mut DynamicResolutionController,
        cpu_fallback_ms: f32,
    ) -> DrsFrameControl {
        self.presenter
            .update_drs(&self.device, &self.queue, controller, cpu_fallback_ms)
    }
}
