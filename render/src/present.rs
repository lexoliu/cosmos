use std::borrow::Cow;

use bytemuck::{Pod, Zeroable, cast_slice};
use cosmos_core::coord::ChunkCoord;
use wgpu::util::DeviceExt as _;

use crate::arena::{ArenaError, ArenaFlushStats, GpuSceneArena};
use crate::atmosphere::{AtmosphereSystem, PlanetAtmosphereConfig, WeatherTexel};
use crate::drs::{
    BodyMotionRegion, DrsFrameControl, FrameTimestampSpan, GpuFrameTimer, halton_jitter,
    sharpen_for_scale,
};
use crate::impostor::PlanetImpostorGpu;
use crate::material_gpu::MaterialGpu;
use crate::particles::{ParticleEmitterRequest, ParticleSystem};
use crate::platform::UpscalerBackend;
use crate::probe::{InteractionProbe, ProbeReadback};
use crate::s64::S64;
use crate::shader::{resolve_includes, sources};
use crate::stbn::StbnTexture;
use crate::upscale::{ComputeTAAU, TemporalUpscaleInputs, TemporalUpscaler};
use crate::{DynamicResolutionController, GpuContext, QualityTier, RenderScale};

pub const MIN_CAMERA_FOV_DEGREES: f32 = 60.0;
pub const MAX_CAMERA_FOV_DEGREES: f32 = 120.0;
pub const DEFAULT_CAMERA_FOV_DEGREES: f32 = 2.0 * 0.95 * 180.0 / std::f32::consts::PI;

const IN_GAME_PRESET: u32 = 1;

/// Iterations the a-trous filter is allocated for. The highest tier's count --
/// buffers are made once at this size so a quality change is a uniform write
/// rather than an allocation.
const MAX_DENOISE_PASSES: u32 = QualityTier::HIGH.denoise_passes;
/// Maximum bloom pyramid depth allocated once in the fixed DRS texture pool
/// (`4` used on Standard, `6` on High per Spec 05).
const MAX_BLOOM_MIPS: usize = 6;
const DEFAULT_WATER_MATERIAL_ID: u32 = 4;
const DEFAULT_DELTA_TIME_S: f32 = 1.0 / 60.0;
const EXPOSURE_HISTOGRAM_BINS: usize = 64;

/// Mirrors `Params` in `assets/shaders/common/types.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Params {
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
    water_material_id: u32,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresentedRgbFrame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

/// Raw surface-format output buffer read back from the present upscale pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresentedSurfaceBytes {
    pub width: u32,
    pub height: u32,
    pub bytes_per_pixel: u32,
    pub bytes_per_row: u32,
    pub bytes: Vec<u8>,
}

/// Linear scRGB HDR frame decoded from an `Rgba16Float` surface readback.
#[derive(Debug, Clone, PartialEq)]
pub struct PresentedHdrFrame {
    pub width: u32,
    pub height: u32,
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

/// Active DRS sub-viewport dimensions derived from `(render_width, render_height)`.
#[derive(Debug, Clone, Copy)]
struct ActiveSubExtents {
    full: (u32, u32),
    half: (u32, u32),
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
            bloom_mips,
        }
    }
}

/// Fixed render-graph texture pool pre-allocated once at maximum dimensions.
///
/// DRS scale adjustments (`0.5..=1.0`) dispatch over active sub-viewports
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
    hdr_a_view: wgpu::TextureView,
    hdr_b_view: wgpu::TextureView,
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
    vol_view: wgpu::TextureView,
    _pos_depth: [wgpu::Texture; 2],
    _normal_material: [wgpu::Texture; 2],
    _shadow_mask: wgpu::Texture,
    hdr_a: wgpu::Texture,
    _hdr_b: wgpu::Texture,
    _bloom_down: [wgpu::Texture; MAX_BLOOM_MIPS],
    bloom_up: [wgpu::Texture; MAX_BLOOM_MIPS - 1],
    gi: wgpu::Texture,
    _gi_history: [wgpu::Texture; 2],
    gi_denoised: wgpu::Texture,
    _reflect: wgpu::Texture,
    _reflect_history: [wgpu::Texture; 2],
    _reflect_denoised: wgpu::Texture,
    vol: wgpu::Texture,
}

impl GraphTextures {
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
            wgpu::TextureFormat::R32Float,
            width,
            height,
        );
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
        let mip0_w = (width / 2).max(1);
        let mip0_h = (height / 2).max(1);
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
        let (vol, vol_view) = make(
            "graph volumetric",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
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
            hdr_a_view,
            hdr_b_view,
            bloom_down_views,
            bloom_up_views,
            gi_view,
            gi_history_views: [gi_hist_a_view, gi_hist_b_view],
            gi_denoised_view,
            reflect_view,
            reflect_history_views: [reflect_hist_a_view, reflect_hist_b_view],
            reflect_denoised_view,
            vol_view,
            _pos_depth: [pd_a, pd_b],
            _normal_material: [nm_a, nm_b],
            _shadow_mask: shadow_mask,
            hdr_a,
            _hdr_b: hdr_b,
            _bloom_down: bloom_down,
            bloom_up,
            gi,
            _gi_history: [gi_hist_a, gi_hist_b],
            gi_denoised,
            _reflect: reflect_tex,
            _reflect_history: [reflect_hist_a, reflect_hist_b],
            _reflect_denoised: reflect_denoised,
            vol,
        }
    }
}

#[derive(Debug)]
struct GraphPipelines {
    raymarch: wgpu::ComputePipeline,
    raymarch_layout: wgpu::BindGroupLayout,
    shadow: wgpu::ComputePipeline,
    shadow_layout: wgpu::BindGroupLayout,
    shade: wgpu::ComputePipeline,
    shade_layout: wgpu::BindGroupLayout,
    gi: wgpu::ComputePipeline,
    gi_layout: wgpu::BindGroupLayout,
    denoise: wgpu::ComputePipeline,
    denoise_layout: wgpu::BindGroupLayout,
    reflect: wgpu::ComputePipeline,
    reflect_layout: wgpu::BindGroupLayout,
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
    fn new(device: &wgpu::Device, format_kind: FormatKind) -> Self {
        let raymarch_shader = make_shader(device, "raymarch.wgsl", sources::RAYMARCH_WGSL);
        let shadow_shader = make_shader(device, "shadow.wgsl", sources::SHADOW_WGSL);
        let shade_shader = make_shader(device, "shade.wgsl", sources::SHADE_WGSL);
        let gi_shader = make_shader(device, "gi.wgsl", sources::GI_WGSL);
        let denoise_shader = make_shader(device, "denoise.wgsl", sources::DENOISE_WGSL);
        let reflect_shader = make_shader(device, "reflect.wgsl", sources::REFLECT_WGSL);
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
            ],
        });
        let raymarch = make_pipeline(device, "graph raymarch", &raymarch_layout, &raymarch_shader);

        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph shadow bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                storage_texture_entry(3, wgpu::TextureFormat::R32Float),
                texture_entry(4, wgpu::TextureSampleType::Uint),
                texture_3d_entry(14),
            ],
        });
        let shadow = make_pipeline(device, "graph shadow", &shadow_layout, &shadow_shader);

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
            ],
        });
        let denoise = make_pipeline(device, "graph denoise", &denoise_layout, &denoise_shader);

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
                storage_buffer_entry(15, true),
            ],
        });
        let shade = make_pipeline(device, "graph shade", &shade_layout, &shade_shader);

        let gi_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph gi bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Uint),
                storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float),
                texture_3d_entry(14),
                storage_buffer_entry(15, true),
            ],
        });
        let gi = make_pipeline(device, "graph gi", &gi_layout, &gi_shader);

        let reflect_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph reflect bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Uint),
                storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float),
                texture_3d_entry(14),
                storage_buffer_entry(15, true),
            ],
        });
        let reflect = make_pipeline(device, "graph reflect", &reflect_layout, &reflect_shader);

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
                    texture_entry(0, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                    storage_texture_entry(2, wgpu::TextureFormat::Rgba16Float),
                    uniform_buffer_entry(3),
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
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Float { filterable: false }),
                storage_buffer_entry(4, true),
                storage_texture_entry(5, format_kind.render_texture_format()),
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
            shadow_layout,
            shade,
            shade_layout,
            gi,
            gi_layout,
            denoise,
            denoise_layout,
            reflect,
            reflect_layout,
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
        compilation_options: Default::default(),
        cache: None,
    })
}

fn uniform_buffer_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn storage_buffer_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

fn storage_texture_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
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

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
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

fn texture_3d_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn texture_3d_filterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn texture_cube_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

#[derive(Debug)]
pub struct ComputePresenter {
    format_kind: FormatKind,

    overlay_pipeline: wgpu::ComputePipeline,
    overlay_bind_group_layout: wgpu::BindGroupLayout,
    overlay_params: wgpu::Buffer,
    denoise_temporal_params: wgpu::Buffer,
    denoise_strides: Vec<wgpu::Buffer>,
    /// Pre-allocated bloom mip sub-viewport parameter uniforms:
    /// downsample `0->1 .. 4->5` and upsample `5->4 .. 1->0`.
    bloom_down_params: [wgpu::Buffer; MAX_BLOOM_MIPS - 1],
    bloom_up_params: [wgpu::Buffer; MAX_BLOOM_MIPS - 1],

    graph_pipelines: GraphPipelines,
    graph_textures: GraphTextures,
    atmosphere: AtmosphereSystem,
    particles: ParticleSystem,
    stbn: StbnTexture,
    upscaler: ComputeTAAU,
    gpu_timer: GpuFrameTimer,

    upscale_pipeline: wgpu::ComputePipeline,
    upscale_bind_group_layout: wgpu::BindGroupLayout,
    upscale_params: wgpu::Buffer,

    scene_arena: GpuSceneArena,
    legacy_scene_words: Option<wgpu::Buffer>,
    planet_impostors: wgpu::Buffer,
    body_motions: wgpu::Buffer,
    material_palette: wgpu::Buffer,
    probe: wgpu::Buffer,
    probe_readback: ProbeReadback,
    exposure_state: wgpu::Buffer,
    exposure_histogram: wgpu::Buffer,
    render_target: wgpu::Texture,
    render_target_view: wgpu::TextureView,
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
    pending_history_reset: bool,
    graph_texture_allocations: u64,
    sun_dir: [f32; 3],
    exposure: f32,
    delta_time_s: f32,
    time_s: f32,
    water_material_id: u32,
}

fn align_to(value: u32, alignment: u32) -> u32 {
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value + (alignment - rem)
    }
}

fn scaled_dimension(dimension: u32, render_scale: RenderScale) -> u32 {
    ((dimension as f32 * render_scale.get()).round() as u32).max(1)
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
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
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
        let upscaler = ComputeTAAU::new(device, width, height);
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

        let mut presenter = Self {
            format_kind,
            overlay_pipeline,
            overlay_bind_group_layout,
            overlay_params,
            denoise_temporal_params,
            denoise_strides,
            bloom_down_params,
            bloom_up_params,
            graph_pipelines,
            graph_textures,
            atmosphere,
            particles,
            stbn,
            upscaler,
            gpu_timer,
            upscale_pipeline,
            upscale_bind_group_layout,
            upscale_params,
            scene_arena,
            legacy_scene_words,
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
            pending_history_reset: false,
            graph_texture_allocations: 1,
            sun_dir: [0.45, 0.80, 0.35],
            exposure: 1.0,
            delta_time_s: DEFAULT_DELTA_TIME_S,
            time_s: 0.0,
            water_material_id: DEFAULT_WATER_MATERIAL_ID,
        };
        presenter.write_overlay_params(None);
        presenter.write_upscale_params(None, false);
        presenter
    }

    fn should_use_taau(&self, preset: u32) -> bool {
        preset == IN_GAME_PRESET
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

    fn build_params(&self) -> Params {
        let jitter = self.current_jitter(self.preset);
        Params {
            width: self.render_width,
            height: self.render_height,
            preset: self.preset,
            frame_index: self.frame_index,
            exposure: self.exposure,
            shadow_taps: self.quality.shadow_taps,
            denoise_passes: self.quality.denoise_passes,
            motion_stride_words: self.graph_textures.motion_bytes_per_row / 4,
            camera_x: self.camera_origin[0],
            camera_y: self.camera_origin[1],
            camera_z: self.camera_origin[2],
            history_valid: u32::from(self.history_valid && !self.pending_history_reset),
            camera_frac_x: self.camera_offset[0],
            camera_frac_y: self.camera_offset[1],
            camera_frac_z: self.camera_offset[2],
            water_material_id: self.water_material_id,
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
            cloud_steps: self.quality.cloud_steps,
        }
    }

    fn write_overlay_params(&mut self, queue: Option<&wgpu::Queue>) {
        let params = self.build_params();
        if let Some(queue) = queue {
            queue.write_buffer(&self.overlay_params, 0, bytemuck::bytes_of(&params));
        }
    }

    fn write_bloom_mip_params(&self, queue: &wgpu::Queue, extents: ActiveSubExtents) {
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

    fn write_upscale_params(&mut self, queue: Option<&wgpu::Queue>, taau_active: bool) {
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
    /// resizes. Never called by DRS `RenderScale` adjustments within `0.5..=1.0`.
    pub fn resize(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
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
        self.upscaler.resize(device, width, height);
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

    #[must_use]
    pub const fn quality(&self) -> QualityTier {
        self.quality
    }

    /// Update internal DRS render scale without destroying or reallocating any
    /// GPU textures whenever the new sub-viewport fits inside the pre-allocated
    /// texture pool (which holds for every DRS scale in `0.5..=1.0`).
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

        if self.render_width > self.graph_textures.allocated_width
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
    /// stays constant across all DRS adjustments in `0.5..=1.0`).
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
        let gpu_ms = self.gpu_timer.poll_gpu_frame_ms(device, queue);
        let control =
            controller.update_from_gpu_or_cpu_ms(gpu_ms, cpu_fallback_ms, self.frame_index);
        self.set_render_scale(device, queue, control.render_scale);
        self.sharpen_strength = control.sharpen_strength;
        if control.reset_history {
            self.reset_temporal_history();
        }
        control
    }

    /// Advance the frame counter the STBN sampling passes and Halton jitter use.
    pub fn set_frame_index(&mut self, frame_index: u32) {
        self.frame_index = frame_index;
    }

    /// Sub-voxel eye offset, in voxels, from the origin set by
    /// [`Self::set_camera_origin`]. Each component must be finite.
    pub fn set_camera_offset(&mut self, x: f32, y: f32, z: f32) {
        assert!(
            x.is_finite() && y.is_finite() && z.is_finite(),
            "camera offset must be finite, got ({x}, {y}, {z})"
        );
        self.camera_offset = [x, y, z];
    }

    pub fn set_camera_origin(&mut self, x: i32, y: i32, z: i32) {
        self.camera_origin = [x, y, z];
    }

    pub fn set_camera_angles(&mut self, yaw_radians: f32, pitch_radians: f32) {
        self.camera_angles = [yaw_radians, pitch_radians];
    }

    pub fn set_camera_fov_degrees(&mut self, camera_fov_degrees: f32) {
        assert!(
            (MIN_CAMERA_FOV_DEGREES..=MAX_CAMERA_FOV_DEGREES).contains(&camera_fov_degrees),
            "camera fov {camera_fov_degrees} is outside {MIN_CAMERA_FOV_DEGREES}..={MAX_CAMERA_FOV_DEGREES}",
        );
        self.camera_fov_degrees = camera_fov_degrees;
    }

    pub fn set_sun_direction(&mut self, x: f32, y: f32, z: f32) {
        self.sun_dir = [x, y, z];
    }

    pub fn set_exposure(&mut self, exposure: f32) {
        assert!(exposure > 0.0, "exposure must be positive");
        self.exposure = exposure;
    }

    /// Set the frame delta time in seconds for dt-scaled pupil adaptation and
    /// GPU compute particle simulation.
    pub fn set_delta_time_s(&mut self, delta_time_s: f32) {
        assert!(
            delta_time_s > 0.0 && delta_time_s.is_finite(),
            "delta_time_s must be finite and positive, got {delta_time_s}"
        );
        self.delta_time_s = delta_time_s;
    }

    /// Set the accumulated simulation time in seconds for radial Gerstner wave
    /// motion, cloud wind advection, and star scintillation.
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
        self.atmosphere.set_config(config);
    }

    #[must_use]
    pub const fn atmosphere_config(&self) -> PlanetAtmosphereConfig {
        self.atmosphere.config()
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

    /// Set the material id treated as liquid water (default `4` matching `assets/materials.toml`).
    pub fn set_water_material_id(&mut self, material_id: u32) {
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

    /// Borrow the persistent GPU scene arena.
    #[must_use]
    pub const fn scene_arena(&self) -> &GpuSceneArena {
        &self.scene_arena
    }

    /// Mutably borrow the persistent GPU scene arena.
    pub fn scene_arena_mut(&mut self) -> &mut GpuSceneArena {
        self.legacy_scene_words = None;
        &mut self.scene_arena
    }

    /// Insert or update a single chunk's S64 payload in the persistent scene
    /// arena. Call [`Self::flush_scene_arena`] to stream dirty ranges to GPU.
    pub fn upsert_chunk_s64(&mut self, coord: ChunkCoord, s64: &S64) -> Result<(), ArenaError> {
        self.legacy_scene_words = None;
        self.scene_arena.upsert_chunk(coord, s64)
    }

    /// Remove a chunk from the persistent scene arena.
    pub fn remove_chunk_s64(&mut self, coord: ChunkCoord) -> bool {
        self.legacy_scene_words = None;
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
        self.scene_arena.flush(device, queue)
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
    }

    /// Upload the material palette. The registry is fixed for a session, so
    /// the client calls this once at startup rather than per frame.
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

    pub fn encode_compute_only(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        preset: u32,
    ) {
        // Upload the 128x128x64 STBN 3D texture once on first frame.
        self.stbn.encode_upload_if_pending(encoder);

        self.preset = preset;
        let taau_active = self.should_use_taau(preset);
        let curr_jitter = self.current_jitter(preset);
        self.write_overlay_params(Some(queue));
        self.write_upscale_params(Some(queue), taau_active);

        let ts_span: Option<FrameTimestampSpan> = self.gpu_timer.begin_frame();
        let begin_ts =
            ts_span.and_then(|span| self.gpu_timer.query_set().map(|qs| (qs, span.begin_index)));

        if preset == IN_GAME_PRESET {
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

        if let Some(span) = ts_span {
            self.gpu_timer.resolve_and_copy(encoder, span);
        }

        // Commit current camera & ping-pong index for next frame's reprojection.
        if preset == IN_GAME_PRESET {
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
        self.atmosphere
            .write_frame_params(queue, self.camera_origin, self.camera_offset);
        self.atmosphere
            .encode_prepare(device, encoder, &self.overlay_params);

        let begin_ts =
            ts_span.and_then(|span| self.gpu_timer.query_set().map(|qs| (qs, span.begin_index)));
        self.encode_scene_and_env_passes(device, encoder, extents, begin_ts);

        // Particle emit -> S64/radial-gravity/wind update -> 16x16 tile bin ->
        // depth-sorted HDR composite (`hdr_b` -> `hdr_a`).
        let curr_hist = self.history_index;
        let scene_buffer = self
            .legacy_scene_words
            .as_ref()
            .unwrap_or_else(|| self.scene_arena.buffer());
        self.particles.encode_passes(
            device,
            queue,
            encoder,
            &self.overlay_params,
            scene_buffer,
            self.atmosphere.params_buffer(),
            &self.graph_textures.pos_depth_views[curr_hist],
            &self.graph_textures.hdr_b_view,
            &self.graph_textures.hdr_a_view,
            extents.full,
        );

        self.encode_post_passes(device, encoder, extents);
    }

    fn encode_scene_and_env_passes(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        extents: ActiveSubExtents,
        begin_timestamp: Option<(&wgpu::QuerySet, u32)>,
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
            ],
        });

        {
            let timestamp_writes =
                begin_timestamp.map(|(query_set, idx)| wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(idx),
                    end_of_pass_write_index: None,
                });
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
            ],
        });
        let gi_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph gi bg"),
            layout: &self.graph_pipelines.gi_layout,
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
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(self.stbn.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.material_palette.as_entire_binding(),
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

        let denoise_passes = self.quality.denoise_passes.clamp(1, MAX_DENOISE_PASSES);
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
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(self.stbn.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.material_palette.as_entire_binding(),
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
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.shadow_mask_view,
                    ),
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
                    binding: 15,
                    resource: self.material_palette.as_entire_binding(),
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
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_b_view),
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
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_a_view),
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
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_b_view),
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
            ],
        });

        let dispatch_step = |encoder: &mut wgpu::CommandEncoder,
                             label: &str,
                             pipeline: &wgpu::ComputePipeline,
                             bind_group: &wgpu::BindGroup,
                             extent: (u32, u32)| {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            cpass.set_pipeline(pipeline);
            cpass.set_bind_group(0, bind_group, &[]);
            cpass.dispatch_workgroups(extent.0.div_ceil(8), extent.1.div_ceil(8), 1);
        };

        dispatch_step(
            encoder,
            "shadow",
            &self.graph_pipelines.shadow,
            &shadow_bg,
            extents.full,
        );
        dispatch_step(
            encoder,
            "gi",
            &self.graph_pipelines.gi,
            &gi_bg,
            extents.half,
        );
        dispatch_step(
            encoder,
            "denoise_gi_temporal",
            &self.graph_pipelines.denoise,
            &gi_temporal_bg,
            extents.half,
        );
        for bg in &gi_spatial_bgs {
            dispatch_step(
                encoder,
                "denoise_gi_spatial",
                &self.graph_pipelines.denoise,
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
            &self.graph_pipelines.denoise,
            &reflect_temporal_bg,
            extents.half,
        );
        dispatch_step(
            encoder,
            "denoise_reflect_spatial",
            &self.graph_pipelines.denoise,
            &reflect_spatial_bg,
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
            extents.full,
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
            extents.half,
        );
    }

    fn encode_post_passes(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        extents: ActiveSubExtents,
    ) {
        let dispatch_step = |encoder: &mut wgpu::CommandEncoder,
                             label: &str,
                             pipeline: &wgpu::ComputePipeline,
                             bind_group: &wgpu::BindGroup,
                             extent: (u32, u32)| {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            cpass.set_pipeline(pipeline);
            cpass.set_bind_group(0, bind_group, &[]);
            cpass.dispatch_workgroups(extent.0.div_ceil(8), extent.1.div_ceil(8), 1);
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
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.exposure_histogram.as_entire_binding(),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("exposure_histogram"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.graph_pipelines.exposure_histogram);
            cpass.set_bind_group(0, &exposure_hist_bg, &[]);
            cpass.dispatch_workgroups(extents.full.0.div_ceil(16), extents.full.1.div_ceil(16), 1);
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
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.bloom_down_views[0],
                    ),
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
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_a_view),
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
        self.gpu_timer.start_mapping();
    }
}

fn f16_to_f32(bits: u16) -> f32 {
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

impl ComputePresenter {
    /// Execute the compute pipeline and read back the raw surface-formatted
    /// bytes produced by the present upscale pass.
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
        self.gpu_timer.start_mapping();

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
        self.gpu_timer.start_mapping();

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
        self.gpu_timer.start_mapping();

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

    /// The freshest interaction probe the GPU has handed back, without waiting
    /// for the frame in flight. See [`ProbeReadback`] for why this never blocks.
    pub fn collect_interaction_probe(&mut self, device: &wgpu::Device) -> InteractionProbe {
        self.probe_readback.poll(device)
    }

    /// Drop the retained target when leaving a session, so the next one does
    /// not start out pointing at a voxel from the previous world.
    pub fn forget_interaction_probe(&mut self) {
        self.probe_readback.reset_latest();
    }

    /// Execute an in-game frame and read back the pre-composite linear HDR
    /// buffer (`hdr_a`, `Rgba16Float`) decoded to `[f32; 4]` per render pixel.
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
        let rgba =
            readback_rgba16f_texture(device, queue, encoder, &self.graph_textures.hdr_a, w, h);
        self.gpu_timer.start_mapping();
        (w, h, rgba)
    }

    /// Execute an in-game frame and read back the half-resolution volumetric
    /// light-shaft buffer (`Rgba16Float`) decoded to `[f32; 4]`.
    pub fn render_and_readback_volumetric(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let half_w = (self.render_width / 2).max(1);
        let half_h = (self.render_height / 2).max(1);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("volumetric readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, IN_GAME_PRESET);
        let rgba = readback_rgba16f_texture(
            device,
            queue,
            encoder,
            &self.graph_textures.vol,
            half_w,
            half_h,
        );
        self.gpu_timer.start_mapping();
        (half_w, half_h, rgba)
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
        self.gpu_timer.start_mapping();
        (half_w, half_h, rgba)
    }

    /// Read back the persisted eye-adaptation state `[exposure, adapted_log_lum, avg_lum, 0]`.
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
    pub fn render_compute_to_surface(
        &mut self,
        frame: &wgpu::SurfaceTexture,
        preset: u32,
    ) -> InteractionProbe {
        self.presenter
            .encode_and_present(&self.device, &self.queue, frame, preset);
        self.presenter.collect_interaction_probe(&self.device)
    }

    pub fn present_compute(&mut self, preset: u32) -> Option<InteractionProbe> {
        let frame = self.acquire_surface_frame()?;
        let probe = self.render_compute_to_surface(&frame, preset);
        frame.present();
        Some(probe)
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
