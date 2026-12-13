//! Compute-only render graph, presentation upscaling, and headless frame readback.

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable, cast_slice};
use cosmos_core::coord::ChunkCoord;

use crate::arena::{ArenaError, ArenaFlushStats, GpuSceneArena};
use crate::impostor::PlanetImpostorGpu;
use crate::material_gpu::MaterialGpu;
use crate::probe::{InteractionProbe, ProbeReadback};
use crate::reference::{LinearHdrImage, ReferenceCamera, ReferenceConfig, ReferenceRenderer};
use crate::s64::S64;
use crate::shader::{resolve_includes, sources};
use wgpu::util::DeviceExt as _;

use crate::{GpuContext, QualityTier, RenderScale};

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
    _pad0: u32,
    camera_x: i32,
    camera_y: i32,
    camera_z: i32,
    _pad1: u32,
    /// Sub-voxel eye offset from the voxel above. Kept separate from the
    /// integer part so precision does not decay with distance from the origin:
    /// an f32 world position is metre-accurate at best a few kilometres out.
    camera_frac_x: f32,
    camera_frac_y: f32,
    camera_frac_z: f32,
    _pad4: u32,
    camera_yaw: f32,
    camera_pitch: f32,
    camera_fov_degrees: f32,
    _pad2: u32,
    sun_dir_x: f32,
    sun_dir_y: f32,
    sun_dir_z: f32,
    _pad3: u32,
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
            _pad0: 0,
            camera_x: camera.origin[0],
            camera_y: camera.origin[1],
            camera_z: camera.origin[2],
            _pad1: 0,
            camera_frac_x: camera.offset[0],
            camera_frac_y: camera.offset[1],
            camera_frac_z: camera.offset[2],
            _pad4: 0,
            camera_yaw: camera.yaw_radians,
            camera_pitch: camera.pitch_radians,
            camera_fov_degrees: camera.fov_degrees,
            _pad2: 0,
            sun_dir_x: camera.sun_direction[0],
            sun_dir_y: camera.sun_direction[1],
            sun_dir_z: camera.sun_direction[2],
            _pad3: 0,
        }
    }
}

/// One a-trous iteration's tap stride. Mirrors `DenoiseParams` in
/// `denoise.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DenoiseParams {
    stride: i32,
    _pad: [u32; 3],
}

impl DenoiseParams {
    /// Stride for iteration `pass`. A-trous doubles the gap each time, so the
    /// filter reaches twice as far for the same tap count.
    const fn for_pass(pass: u32) -> Self {
        Self {
            stride: 1 << (pass + 1),
            _pad: [0; 3],
        }
    }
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

#[derive(Debug)]
struct GraphTextures {
    pos_depth_view: wgpu::TextureView,
    normal_material_view: wgpu::TextureView,
    shadow_mask_view: wgpu::TextureView,
    hdr_a_view: wgpu::TextureView,
    hdr_b_view: wgpu::TextureView,
    bloom_mip0_view: wgpu::TextureView,
    bloom_mip1_view: wgpu::TextureView,
    bloom_mip2_view: wgpu::TextureView,
    bloom_up1_view: wgpu::TextureView,
    bloom_up0_view: wgpu::TextureView,
    bloom_mip0_extent: (u32, u32),
    bloom_mip1_extent: (u32, u32),
    bloom_mip2_extent: (u32, u32),
    gi_view: wgpu::TextureView,
    /// Denoised GI. Kept separate from `gi_view` because the filter reads a
    /// neighbourhood of its input, so it cannot write in place.
    gi_denoised_view: wgpu::TextureView,
    gi_extent: (u32, u32),
    reflect_view: wgpu::TextureView,
    /// Denoised reflections. Same reason as `gi_denoised_view`: the filter
    /// reads a neighbourhood of its input and cannot write in place.
    reflect_denoised_view: wgpu::TextureView,
    reflect_extent: (u32, u32),
    vol_view: wgpu::TextureView,
    vol_extent: (u32, u32),
    _pos_depth: wgpu::Texture,
    _normal_material: wgpu::Texture,
    _shadow_mask: wgpu::Texture,
    _hdr_a: wgpu::Texture,
    hdr_b: wgpu::Texture,
    _bloom_mip0: wgpu::Texture,
    _bloom_mip1: wgpu::Texture,
    _bloom_mip2: wgpu::Texture,
    _bloom_up1: wgpu::Texture,
    bloom_up0: wgpu::Texture,
    gi: wgpu::Texture,
    gi_denoised: wgpu::Texture,
    _reflect: wgpu::Texture,
    _reflect_denoised: wgpu::Texture,
    _vol: wgpu::Texture,
}

impl GraphTextures {
    #[expect(
        clippy::too_many_lines,
        reason = "explicit intermediate texture declarations mirror the compute graph"
    )]
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        // COPY_* is for the a-trous ping-pong: with an even iteration count
        // the last write lands in the buffer the graph does not read from, and
        // one copy is cheaper than an extra filter pass to move it.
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
        let (pos_depth, pos_depth_view) = make(
            "graph pos_depth",
            wgpu::TextureFormat::Rgba32Float,
            width,
            height,
        );
        let (normal_material, normal_material_view) = make(
            "graph normal_material",
            wgpu::TextureFormat::Rgba32Uint,
            width,
            height,
        );
        let (shadow_mask, shadow_mask_view) = make(
            "graph shadow_mask",
            wgpu::TextureFormat::R32Float,
            width,
            height,
        );
        let (hdr_shade, hdr_shade_view) = make(
            "graph hdr_a",
            wgpu::TextureFormat::Rgba16Float,
            width,
            height,
        );
        let (hdr_atmo, hdr_atmo_view) = make(
            "graph hdr_b",
            wgpu::TextureFormat::Rgba16Float,
            width,
            height,
        );
        let mip0_w = (width / 2).max(1);
        let mip0_h = (height / 2).max(1);
        let mip1_w = (mip0_w / 2).max(1);
        let mip1_h = (mip0_h / 2).max(1);
        let mip2_w = (mip1_w / 2).max(1);
        let mip2_h = (mip1_h / 2).max(1);
        let (bloom_mip0, bloom_mip0_view) = make(
            "graph bloom_mip0",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (bloom_mip1, bloom_mip1_view) = make(
            "graph bloom_mip1",
            wgpu::TextureFormat::Rgba16Float,
            mip1_w,
            mip1_h,
        );
        let (bloom_mip2, bloom_mip2_view) = make(
            "graph bloom_mip2",
            wgpu::TextureFormat::Rgba16Float,
            mip2_w,
            mip2_h,
        );
        let (bloom_up1, bloom_up1_view) = make(
            "graph bloom_up1",
            wgpu::TextureFormat::Rgba16Float,
            mip1_w,
            mip1_h,
        );
        let (bloom_up0, bloom_up0_view) = make(
            "graph bloom_up0",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (gi, gi_view) = make("graph gi", wgpu::TextureFormat::Rgba16Float, mip0_w, mip0_h);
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
            pos_depth_view,
            normal_material_view,
            shadow_mask_view,
            hdr_a_view: hdr_shade_view,
            hdr_b_view: hdr_atmo_view,
            bloom_mip0_view,
            bloom_mip1_view,
            bloom_mip2_view,
            bloom_up1_view,
            bloom_up0_view,
            bloom_mip0_extent: (mip0_w, mip0_h),
            bloom_mip1_extent: (mip1_w, mip1_h),
            bloom_mip2_extent: (mip2_w, mip2_h),
            gi_view,
            gi_denoised_view,
            gi_extent: (mip0_w, mip0_h),
            reflect_view,
            reflect_denoised_view,
            reflect_extent: (mip0_w, mip0_h),
            vol_view,
            vol_extent: (mip0_w, mip0_h),
            _pos_depth: pos_depth,
            _normal_material: normal_material,
            _shadow_mask: shadow_mask,
            _hdr_a: hdr_shade,
            hdr_b: hdr_atmo,
            _bloom_mip0: bloom_mip0,
            _bloom_mip1: bloom_mip1,
            _bloom_mip2: bloom_mip2,
            _bloom_up1: bloom_up1,
            bloom_up0,
            gi,
            gi_denoised,
            _reflect: reflect_tex,
            _reflect_denoised: reflect_denoised,
            _vol: vol,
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
    volumetric: wgpu::ComputePipeline,
    volumetric_layout: wgpu::BindGroupLayout,
    atmosphere: wgpu::ComputePipeline,
    atmosphere_layout: wgpu::BindGroupLayout,
    bloom_extract: wgpu::ComputePipeline,
    bloom_extract_layout: wgpu::BindGroupLayout,
    bloom_downsample: wgpu::ComputePipeline,
    bloom_downsample_layout: wgpu::BindGroupLayout,
    bloom_upsample: wgpu::ComputePipeline,
    bloom_upsample_layout: wgpu::BindGroupLayout,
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
        // Sources go through `shader::resolve_includes` so the `//!include`
        // directives that share the scene traversal, camera, sky and material
        // modules are expanded. Reading the files directly here would hand
        // naga the raw directive lines.
        let raymarch_shader = make_shader(device, "raymarch.wgsl", sources::RAYMARCH_WGSL);
        let shadow_shader = make_shader(device, "shadow.wgsl", sources::SHADOW_WGSL);
        let shade_shader = make_shader(device, "shade.wgsl", sources::SHADE_WGSL);
        let gi_shader = make_shader(device, "gi.wgsl", sources::GI_WGSL);
        let denoise_shader = make_shader(device, "denoise.wgsl", sources::DENOISE_WGSL);
        let reflect_shader = make_shader(device, "reflect.wgsl", sources::REFLECT_WGSL);
        let volumetric_shader = make_shader(device, "volumetric.wgsl", sources::VOLUMETRIC_WGSL);
        let atmosphere_shader = make_shader(device, "atmosphere.wgsl", sources::ATMOSPHERE_WGSL);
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
                storage_buffer_entry(15, true),
            ],
        });
        let reflect = make_pipeline(device, "graph reflect", &reflect_layout, &reflect_shader);

        let volumetric_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph volumetric bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                storage_texture_entry(3, wgpu::TextureFormat::Rgba16Float),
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
            ],
        });
        let atmosphere = make_pipeline(
            device,
            "graph atmosphere",
            &atmosphere_layout,
            &atmosphere_shader,
        );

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
                ],
            });
        let bloom_upsample = make_pipeline(
            device,
            "graph bloom_upsample",
            &bloom_upsample_layout,
            &bloom_upsample_shader,
        );

        let exposure_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph exposure bgl"),
            entries: &[
                uniform_buffer_entry(0),
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                storage_buffer_entry(2, false),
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
            volumetric,
            volumetric_layout,
            atmosphere,
            atmosphere_layout,
            bloom_extract,
            bloom_extract_layout,
            bloom_downsample,
            bloom_downsample_layout,
            bloom_upsample,
            bloom_upsample_layout,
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
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[bg_layout],
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: shader,
        entry_point: Some("main"),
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

/// Compute-only renderer and surface presenter owning the 14-stage frame graph,
/// persistent GPU S64 scene arena, and surface upscale buffer.
#[derive(Debug)]
pub struct ComputePresenter {
    format_kind: FormatKind,

    overlay_pipeline: wgpu::ComputePipeline,
    overlay_bind_group_layout: wgpu::BindGroupLayout,
    overlay_params: wgpu::Buffer,
    denoise_strides: Vec<wgpu::Buffer>,

    graph_pipelines: GraphPipelines,
    graph_textures: GraphTextures,

    upscale_pipeline: wgpu::ComputePipeline,
    upscale_bind_group_layout: wgpu::BindGroupLayout,
    upscale_params: wgpu::Buffer,

    scene_arena: GpuSceneArena,
    legacy_scene_words: Option<wgpu::Buffer>,
    planet_impostors: wgpu::Buffer,
    material_palette: wgpu::Buffer,
    probe: wgpu::Buffer,
    probe_readback: ProbeReadback,
    exposure_state: wgpu::Buffer,
    render_target: wgpu::Texture,
    render_target_view: wgpu::TextureView,
    /// Packed output staging buffer copied to the swapchain surface texture.
    pub out: wgpu::Buffer,
    output_bytes_per_row: u32,
    output_width: u32,
    output_height: u32,
    render_width: u32,
    render_height: u32,
    render_scale: RenderScale,
    quality: QualityTier,
    preset: u32,
    frame_index: u32,
    camera_origin: [i32; 3],
    camera_offset: [f32; 3],
    camera_angles: [f32; 2],
    camera_fov_degrees: f32,
    sun_dir: [f32; 3],
    exposure: f32,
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
    reason = "viewport dimensions fit in f32 and render_scale is strictly positive"
)]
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
            width,
            height,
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
    /// Create a compute presenter targeting `format` at `width x height`.
    ///
    /// # Panics
    ///
    /// Panics if `format` is not one of `Bgra8UnormSrgb`, `Rgba8UnormSrgb`, or
    /// `Rgba16Float`.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "initializes compute pipelines, graph textures, and default uniform buffers"
    )]
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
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
        let graph_textures = GraphTextures::new(device, render_width, render_height);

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
            create_render_target(device, format_kind, render_width, render_height);

        let overlay_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // One buffer per a-trous iteration, holding that iteration's stride.
        // Allocated for the largest tier so changing quality is a bind-group
        // choice rather than an allocation, and uploaded at creation because
        // the strides are fixed by the algorithm and never change.
        let denoise_strides = (0..MAX_DENOISE_PASSES)
            .map(|pass| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("graph denoise stride"),
                    contents: bytemuck::bytes_of(&DenoiseParams::for_pass(pass)),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            })
            .collect::<Vec<_>>();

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

        // Sized for one entry until the client uploads the real palette; the
        // shader clamps against `arrayLength`, so a frame drawn before then
        // shades as the empty material rather than reading out of bounds.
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
            let initial: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
            view.copy_from_slice(bytemuck::cast_slice(&initial));
        }
        exposure_state.unmap();

        Self {
            format_kind,
            overlay_pipeline,
            overlay_bind_group_layout,
            overlay_params,
            denoise_strides,
            graph_pipelines,
            graph_textures,
            upscale_pipeline,
            upscale_bind_group_layout,
            upscale_params,
            scene_arena,
            legacy_scene_words,
            planet_impostors,
            material_palette,
            probe,
            probe_readback,
            exposure_state,
            render_target,
            render_target_view,
            out,
            output_bytes_per_row,
            output_width: width,
            output_height: height,
            render_width,
            render_height,
            render_scale,
            quality: QualityTier::default(),
            preset: 0,
            frame_index: 0,
            camera_origin: [0, 0, 0],
            // Voxel centre in x/z at standing eye height, the old hardcoded default.
            camera_offset: [0.5, 1.62, 0.5],
            camera_angles: [0.0, 0.0],
            camera_fov_degrees: DEFAULT_CAMERA_FOV_DEGREES,
            sun_dir: [0.45, 0.80, 0.35],
            exposure: 1.0,
        }
    }

    const fn build_params(&self) -> Params {
        Params {
            width: self.render_width,
            height: self.render_height,
            preset: self.preset,
            frame_index: self.frame_index,
            exposure: self.exposure,
            shadow_taps: self.quality.shadow_taps,
            denoise_passes: self.quality.denoise_passes,
            _pad0: 0,
            camera_x: self.camera_origin[0],
            camera_y: self.camera_origin[1],
            camera_z: self.camera_origin[2],
            _pad1: 0,
            camera_frac_x: self.camera_offset[0],
            camera_frac_y: self.camera_offset[1],
            camera_frac_z: self.camera_offset[2],
            _pad4: 0,
            camera_yaw: self.camera_angles[0],
            camera_pitch: self.camera_angles[1],
            camera_fov_degrees: self.camera_fov_degrees,
            _pad2: 0,
            sun_dir_x: self.sun_dir[0],
            sun_dir_y: self.sun_dir[1],
            sun_dir_z: self.sun_dir[2],
            _pad3: 0,
        }
    }

    fn write_overlay_params(&self, queue: &wgpu::Queue) {
        let params = self.build_params();
        queue.write_buffer(&self.overlay_params, 0, bytemuck::bytes_of(&params));
    }

    fn write_upscale_params(&self, queue: &wgpu::Queue) {
        let params = UpscaleParams {
            render_width: self.render_width,
            render_height: self.render_height,
            output_width: self.output_width,
            output_height: self.output_height,
            output_bytes_per_row: self.output_bytes_per_row,
            _padding: [0; 3],
        };
        queue.write_buffer(&self.upscale_params, 0, bytemuck::bytes_of(&params));
    }

    /// Resize the presentation output and intermediate compute graph textures.
    pub fn resize(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) {
        self.output_width = width;
        self.output_height = height;
        self.render_width = scaled_dimension(width, self.render_scale);
        self.render_height = scaled_dimension(height, self.render_scale);
        (self.out, self.output_bytes_per_row) =
            create_output_buffer(device, self.format_kind, width, height);
        (self.render_target, self.render_target_view) = create_render_target(
            device,
            self.format_kind,
            self.render_width,
            self.render_height,
        );
        self.graph_textures = GraphTextures::new(device, self.render_width, self.render_height);
        self.write_overlay_params(queue);
        self.write_upscale_params(queue);
    }

    /// Set the sampling budget the graph runs at.
    ///
    /// Separate from `set_render_scale`, which dynamic resolution drives per
    /// frame: this is the player's setting and changes only when they change
    /// it.
    pub fn set_quality(&mut self, quality: QualityTier, queue: &wgpu::Queue) {
        if self.quality == quality {
            return;
        }
        self.quality = quality;
        self.write_overlay_params(queue);
    }

    /// Return the active quality tier.
    #[must_use]
    pub const fn quality(&self) -> QualityTier {
        self.quality
    }

    /// Update the internal render resolution scale factor and recreate graph textures.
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
        (self.render_target, self.render_target_view) = create_render_target(
            device,
            self.format_kind,
            self.render_width,
            self.render_height,
        );
        self.graph_textures = GraphTextures::new(device, self.render_width, self.render_height);
        self.write_overlay_params(queue);
        self.write_upscale_params(queue);
    }

    /// Advance the frame counter the sampling passes seed their noise from.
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

    /// Set the integer world-space voxel origin of the camera.
    pub const fn set_camera_origin(&mut self, x: i32, y: i32, z: i32) {
        self.camera_origin = [x, y, z];
    }

    /// Set camera yaw and pitch angles in radians.
    pub const fn set_camera_angles(&mut self, yaw_radians: f32, pitch_radians: f32) {
        self.camera_angles = [yaw_radians, pitch_radians];
    }

    /// Set the vertical camera field of view in degrees.
    ///
    /// # Panics
    ///
    /// Panics if `camera_fov_degrees` is outside
    /// `MIN_CAMERA_FOV_DEGREES..=MAX_CAMERA_FOV_DEGREES`.
    pub fn set_camera_fov_degrees(&mut self, camera_fov_degrees: f32) {
        assert!(
            (MIN_CAMERA_FOV_DEGREES..=MAX_CAMERA_FOV_DEGREES).contains(&camera_fov_degrees),
            "camera fov {camera_fov_degrees} is outside {MIN_CAMERA_FOV_DEGREES}..={MAX_CAMERA_FOV_DEGREES}",
        );
        self.camera_fov_degrees = camera_fov_degrees;
    }

    /// Set the directional sunlight vector.
    pub const fn set_sun_direction(&mut self, x: f32, y: f32, z: f32) {
        self.sun_dir = [x, y, z];
    }

    /// Set the manual exposure multiplier.
    ///
    /// # Panics
    ///
    /// Panics if `exposure <= 0.0` or NaN.
    pub fn set_exposure(&mut self, exposure: f32) {
        assert!(exposure > 0.0, "exposure must be positive");
        self.exposure = exposure;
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
    ///
    /// # Errors
    ///
    /// Returns [`ArenaError::BudgetExceeded`] if inserting `s64` would exceed
    /// the arena's configured GPU byte budget.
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

    /// Upload a full packed scene buffer directly (legacy path for static scenes).
    ///
    /// # Panics
    ///
    /// Never panics under normal execution; the backing storage buffer is
    /// created before writing.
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
    }

    fn dispatch_render_xy(&self, cpass: &mut wgpu::ComputePass<'_>) {
        cpass.dispatch_workgroups(
            self.render_width.div_ceil(8),
            self.render_height.div_ceil(8),
            1,
        );
    }

    #[expect(
        clippy::too_many_lines,
        reason = "explicit bind-group wiring for the 14-stage compute graph"
    )]
    fn encode_game_graph(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        struct Step<'a> {
            label: &'static str,
            pipeline: &'a wgpu::ComputePipeline,
            bind_group: &'a wgpu::BindGroup,
            extent: (u32, u32),
        }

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
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.pos_depth_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.normal_material_view,
                    ),
                },
            ],
        });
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
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.pos_depth_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.shadow_mask_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.normal_material_view,
                    ),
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
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.pos_depth_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.normal_material_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.gi_view),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.material_palette.as_entire_binding(),
                },
            ],
        });
        // One bind group per a-trous iteration, alternating which of the two
        // GI buffers is read and which is written -- a storage texture cannot
        // be both in the same dispatch.
        let denoise_pass_bg = |pass: u32| {
            let (source, destination) = if pass.is_multiple_of(2) {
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
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("graph denoise bg"),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.overlay_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(source),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            &self.graph_textures.pos_depth_view,
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(
                            &self.graph_textures.normal_material_view,
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(destination),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.denoise_strides[pass as usize].as_entire_binding(),
                    },
                ],
                layout: &self.graph_pipelines.denoise_layout,
            })
        };
        let denoise_passes = self.quality.denoise_passes.clamp(1, MAX_DENOISE_PASSES);
        let denoise_bgs = (0..denoise_passes).map(denoise_pass_bg).collect::<Vec<_>>();

        let reflect_denoise_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph reflect denoise bg"),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.reflect_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.pos_depth_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.normal_material_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.reflect_denoised_view,
                    ),
                },
                // Reflections take one iteration whatever the tier: they are
                // already importance-sampled, so the wide passes that make
                // sense for a 1-spp GI estimate would only over-blur them.
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.denoise_strides[0].as_entire_binding(),
                },
            ],
            layout: &self.graph_pipelines.denoise_layout,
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
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.pos_depth_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.normal_material_view,
                    ),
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
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.pos_depth_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.normal_material_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.reflect_view),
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
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.pos_depth_view,
                    ),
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
                    resource: self.planet_impostors.as_entire_binding(),
                },
            ],
        });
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
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.bloom_mip0_view,
                    ),
                },
            ],
        });
        let bloom_downsample_01_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph bloom_downsample 0->1 bg"),
            layout: &self.graph_pipelines.bloom_downsample_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.bloom_mip0_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.bloom_mip1_view,
                    ),
                },
            ],
        });
        let bloom_downsample_12_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph bloom_downsample 1->2 bg"),
            layout: &self.graph_pipelines.bloom_downsample_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.bloom_mip1_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.bloom_mip2_view,
                    ),
                },
            ],
        });
        let bloom_upsample_21_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph bloom_upsample 2->1 bg"),
            layout: &self.graph_pipelines.bloom_upsample_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.bloom_mip2_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.bloom_mip1_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.bloom_up1_view,
                    ),
                },
            ],
        });
        let bloom_upsample_10_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph bloom_upsample 1->0 bg"),
            layout: &self.graph_pipelines.bloom_upsample_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.bloom_up1_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.bloom_mip0_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.bloom_up0_view,
                    ),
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
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.pos_depth_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.vol_view),
                },
            ],
        });
        let exposure_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph exposure bg"),
            layout: &self.graph_pipelines.exposure_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.exposure_state.as_entire_binding(),
                },
            ],
        });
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
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.bloom_up0_view,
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

        let mip0 = self.graph_textures.bloom_mip0_extent;
        let mip1 = self.graph_textures.bloom_mip1_extent;
        let mip2 = self.graph_textures.bloom_mip2_extent;
        let gi_extent = self.graph_textures.gi_extent;
        let reflect_extent = self.graph_textures.reflect_extent;
        let vol_extent = self.graph_textures.vol_extent;
        let render_extent = (self.render_width, self.render_height);
        let single = (1, 1);
        let steps: Vec<Step<'_>> = vec![
            Step {
                label: "raymarch",
                pipeline: &self.graph_pipelines.raymarch,
                bind_group: &raymarch_bg,
                extent: render_extent,
            },
            Step {
                label: "shadow",
                pipeline: &self.graph_pipelines.shadow,
                bind_group: &shadow_bg,
                extent: render_extent,
            },
            Step {
                label: "gi",
                pipeline: &self.graph_pipelines.gi,
                bind_group: &gi_bg,
                extent: gi_extent,
            },
        ]
        .into_iter()
        .chain(denoise_bgs.iter().map(|bind_group| Step {
            label: "denoise_gi",
            pipeline: &self.graph_pipelines.denoise,
            bind_group,
            extent: gi_extent,
        }))
        .chain(vec![
            Step {
                label: "reflect",
                pipeline: &self.graph_pipelines.reflect,
                bind_group: &reflect_bg,
                extent: reflect_extent,
            },
            Step {
                label: "denoise_reflect",
                pipeline: &self.graph_pipelines.denoise,
                bind_group: &reflect_denoise_bg,
                extent: reflect_extent,
            },
            Step {
                label: "shade",
                pipeline: &self.graph_pipelines.shade,
                bind_group: &shade_bg,
                extent: render_extent,
            },
            Step {
                label: "atmosphere",
                pipeline: &self.graph_pipelines.atmosphere,
                bind_group: &atmosphere_bg,
                extent: render_extent,
            },
            Step {
                label: "volumetric",
                pipeline: &self.graph_pipelines.volumetric,
                bind_group: &volumetric_bg,
                extent: vol_extent,
            },
            Step {
                label: "exposure",
                pipeline: &self.graph_pipelines.exposure,
                bind_group: &exposure_bg,
                extent: single,
            },
            Step {
                label: "bloom_extract",
                pipeline: &self.graph_pipelines.bloom_extract,
                bind_group: &bloom_extract_bg,
                extent: mip0,
            },
            Step {
                label: "bloom_downsample_01",
                pipeline: &self.graph_pipelines.bloom_downsample,
                bind_group: &bloom_downsample_01_bg,
                extent: mip1,
            },
            Step {
                label: "bloom_downsample_12",
                pipeline: &self.graph_pipelines.bloom_downsample,
                bind_group: &bloom_downsample_12_bg,
                extent: mip2,
            },
            Step {
                label: "bloom_upsample_21",
                pipeline: &self.graph_pipelines.bloom_upsample,
                bind_group: &bloom_upsample_21_bg,
                extent: mip1,
            },
            Step {
                label: "bloom_upsample_10",
                pipeline: &self.graph_pipelines.bloom_upsample,
                bind_group: &bloom_upsample_10_bg,
                extent: mip0,
            },
        ])
        .collect();
        for step in &steps {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(step.label),
                timestamp_writes: None,
            });
            cpass.set_pipeline(step.pipeline);
            cpass.set_bind_group(0, step.bind_group, &[]);
            cpass.dispatch_workgroups(step.extent.0.div_ceil(8), step.extent.1.div_ceil(8), 1);
        }
        if denoise_passes.is_multiple_of(2) {
            // Iterations alternate, so an even count leaves the result in the
            // raw GI buffer while `shade` reads the denoised one.
            encoder.copy_texture_to_texture(
                self.graph_textures.gi.as_image_copy(),
                self.graph_textures.gi_denoised.as_image_copy(),
                wgpu::Extent3d {
                    width: gi_extent.0,
                    height: gi_extent.1,
                    depth_or_array_layers: 1,
                },
            );
        }
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("composite"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.graph_pipelines.composite);
            cpass.set_bind_group(0, &composite_bg, &[]);
            self.dispatch_render_xy(&mut cpass);
        }
    }

    fn encode_overlay(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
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
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("overlay"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.overlay_pipeline);
        cpass.set_bind_group(0, &overlay_bg, &[]);
        self.dispatch_render_xy(&mut cpass);
    }

    fn encode_upscale(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        let upscale_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present upscale bg"),
            layout: &self.upscale_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.render_target_view),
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
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("present upscale compute"),
            timestamp_writes: None,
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

    /// Encode all compute graph and upscale passes into `encoder`.
    pub fn encode_compute_only(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        preset: u32,
    ) {
        self.preset = preset;
        self.write_overlay_params(queue);
        self.write_upscale_params(queue);

        if is_scene_preset(preset) {
            self.encode_game_graph(device, encoder);
        } else {
            self.clear_probe(queue);
            self.encode_overlay(device, encoder);
        }

        self.encode_upscale(device, encoder);
    }

    /// Encode compute passes, copy the packed output buffer to `frame`, and
    /// submit the command buffer along with the interaction probe readback.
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
        // Queued behind the submission above, so it observes this frame's copy.
        self.probe_readback.start_mapping();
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
        Self::readback_rgba16f_texture(
            device,
            queue,
            encoder,
            &self.graph_textures.hdr_b,
            self.render_width,
            self.render_height,
            "graph hdr_b readback",
        )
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
        let (bw, bh) = self.graph_textures.bloom_mip0_extent;
        Self::readback_rgba16f_texture(
            device,
            queue,
            encoder,
            &self.graph_textures.bloom_up0,
            bw,
            bh,
            "graph bloom_up0 readback",
        )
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
        let data: [f32; 4] = [value, 0.0, 0.0, 0.0];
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
}
