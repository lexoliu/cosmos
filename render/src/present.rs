use std::borrow::Cow;

use bytemuck::{Pod, Zeroable, cast_slice};

use crate::{GpuContext, RenderScale};

pub const MIN_CAMERA_FOV_DEGREES: f32 = 60.0;
pub const MAX_CAMERA_FOV_DEGREES: f32 = 120.0;
pub const DEFAULT_CAMERA_FOV_DEGREES: f32 = 2.0 * 0.95 * 180.0 / std::f32::consts::PI;

const IN_GAME_PRESET: u32 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Params {
    width: u32,
    height: u32,
    preset: u32,
    frame_index: u32,
    overlay_value: u32,
    overlay_max: u32,
    exposure: f32,
    _pad0: f32,
    camera_x: i32,
    camera_y: i32,
    camera_z: i32,
    _pad1: u32,
    camera_yaw: f32,
    camera_pitch: f32,
    camera_fov_degrees: f32,
    _pad2: u32,
    sun_dir_x: f32,
    sun_dir_y: f32,
    sun_dir_z: f32,
    _pad3: u32,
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

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct InteractionProbe {
    pub hit_x: i32,
    pub hit_y: i32,
    pub hit_z: i32,
    pub place_x: i32,
    pub place_y: i32,
    pub place_z: i32,
    pub face: u32,
    pub material: u32,
    pub has_hit: u32,
    pub _padding: [u32; 3],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresentedRgbFrame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FormatKind {
    Bgra8Srgb,
    Rgba16Float,
}

impl FormatKind {
    fn from_surface_format(format: wgpu::TextureFormat) -> Self {
        match format {
            wgpu::TextureFormat::Rgba16Float => Self::Rgba16Float,
            wgpu::TextureFormat::Bgra8UnormSrgb => Self::Bgra8Srgb,
            wgpu::TextureFormat::Rgba8UnormSrgb => Self::Bgra8Srgb,
            other => panic!("unsupported surface format for compute presenter: {other:?}"),
        }
    }

    const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Bgra8Srgb => 4,
            Self::Rgba16Float => 8,
        }
    }

    const fn render_texture_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Bgra8Srgb => wgpu::TextureFormat::Rgba8Unorm,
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
    gi_extent: (u32, u32),
    reflect_view: wgpu::TextureView,
    reflect_extent: (u32, u32),
    vol_view: wgpu::TextureView,
    vol_extent: (u32, u32),
    _pos_depth: wgpu::Texture,
    _normal_material: wgpu::Texture,
    _shadow_mask: wgpu::Texture,
    _hdr_a: wgpu::Texture,
    _hdr_b: wgpu::Texture,
    _bloom_mip0: wgpu::Texture,
    _bloom_mip1: wgpu::Texture,
    _bloom_mip2: wgpu::Texture,
    _bloom_up1: wgpu::Texture,
    _bloom_up0: wgpu::Texture,
    _gi: wgpu::Texture,
    _reflect: wgpu::Texture,
    _vol: wgpu::Texture,
}

impl GraphTextures {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let storage_sampled =
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let make =
            |label: &str, format: wgpu::TextureFormat, w: u32, h: u32| {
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
        let (pos_depth, pos_depth_view) =
            make("graph pos_depth", wgpu::TextureFormat::Rgba32Float, width, height);
        let (normal_material, normal_material_view) = make(
            "graph normal_material",
            wgpu::TextureFormat::Rgba32Uint,
            width,
            height,
        );
        let (shadow_mask, shadow_mask_view) =
            make("graph shadow_mask", wgpu::TextureFormat::R32Float, width, height);
        let (hdr_a, hdr_a_view) =
            make("graph hdr_a", wgpu::TextureFormat::Rgba16Float, width, height);
        let (hdr_b, hdr_b_view) =
            make("graph hdr_b", wgpu::TextureFormat::Rgba16Float, width, height);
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
        let (gi, gi_view) = make(
            "graph gi",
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
            hdr_a_view,
            hdr_b_view,
            bloom_mip0_view,
            bloom_mip1_view,
            bloom_mip2_view,
            bloom_up1_view,
            bloom_up0_view,
            bloom_mip0_extent: (mip0_w, mip0_h),
            bloom_mip1_extent: (mip1_w, mip1_h),
            bloom_mip2_extent: (mip2_w, mip2_h),
            gi_view,
            gi_extent: (mip0_w, mip0_h),
            reflect_view,
            reflect_extent: (mip0_w, mip0_h),
            vol_view,
            vol_extent: (mip0_w, mip0_h),
            _pos_depth: pos_depth,
            _normal_material: normal_material,
            _shadow_mask: shadow_mask,
            _hdr_a: hdr_a,
            _hdr_b: hdr_b,
            _bloom_mip0: bloom_mip0,
            _bloom_mip1: bloom_mip1,
            _bloom_mip2: bloom_mip2,
            _bloom_up1: bloom_up1,
            _bloom_up0: bloom_up0,
            _gi: gi,
            _reflect: reflect_tex,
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
    fn new(device: &wgpu::Device, format_kind: FormatKind) -> Self {
        let raymarch_shader = make_shader(
            device,
            "raymarch.wgsl",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/shaders/raymarch.wgsl"
            )),
        );
        let shadow_shader = make_shader(
            device,
            "shadow.wgsl",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/shaders/shadow.wgsl"
            )),
        );
        let shade_shader = make_shader(
            device,
            "shade.wgsl",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/shaders/shade.wgsl"
            )),
        );
        let gi_shader = make_shader(
            device,
            "gi.wgsl",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/shaders/gi.wgsl"
            )),
        );
        let reflect_shader = make_shader(
            device,
            "reflect.wgsl",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/shaders/reflect.wgsl"
            )),
        );
        let volumetric_shader = make_shader(
            device,
            "volumetric.wgsl",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/shaders/volumetric.wgsl"
            )),
        );
        let atmosphere_shader = make_shader(
            device,
            "atmosphere.wgsl",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/shaders/atmosphere.wgsl"
            )),
        );
        let bloom_extract_shader = make_shader(
            device,
            "bloom.wgsl",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/shaders/bloom.wgsl"
            )),
        );
        let bloom_downsample_shader = make_shader(
            device,
            "bloom_downsample.wgsl",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/shaders/bloom_downsample.wgsl"
            )),
        );
        let bloom_upsample_shader = make_shader(
            device,
            "bloom_upsample.wgsl",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/shaders/bloom_upsample.wgsl"
            )),
        );
        let exposure_shader = make_shader(
            device,
            "exposure.wgsl",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/shaders/exposure.wgsl"
            )),
        );
        let (composite_label, composite_src) = match format_kind {
            FormatKind::Bgra8Srgb => (
                "composite.wgsl",
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../assets/shaders/composite.wgsl"
                )),
            ),
            FormatKind::Rgba16Float => (
                "composite_rgba16f.wgsl",
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../assets/shaders/composite_rgba16f.wgsl"
                )),
            ),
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
        let raymarch = make_pipeline(
            device,
            "graph raymarch",
            &raymarch_layout,
            &raymarch_shader,
        );

        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph shadow bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                storage_texture_entry(3, wgpu::TextureFormat::R32Float),
            ],
        });
        let shadow = make_pipeline(device, "graph shadow", &shadow_layout, &shadow_shader);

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
        let exposure = make_pipeline(
            device,
            "graph exposure",
            &exposure_layout,
            &exposure_shader,
        );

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

fn make_shader(
    device: &wgpu::Device,
    label: &'static str,
    src: &'static str,
) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(src)),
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

fn storage_texture_entry(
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

#[derive(Debug)]
pub struct ComputePresenter {
    format_kind: FormatKind,

    overlay_pipeline: wgpu::ComputePipeline,
    overlay_bind_group_layout: wgpu::BindGroupLayout,
    overlay_params: wgpu::Buffer,

    graph_pipelines: GraphPipelines,
    graph_textures: GraphTextures,

    upscale_pipeline: wgpu::ComputePipeline,
    upscale_bind_group_layout: wgpu::BindGroupLayout,
    upscale_params: wgpu::Buffer,

    scene_words: wgpu::Buffer,
    probe: wgpu::Buffer,
    probe_readback: wgpu::Buffer,
    exposure_state: wgpu::Buffer,
    render_target: wgpu::Texture,
    render_target_view: wgpu::TextureView,
    pub out: wgpu::Buffer,
    output_bytes_per_row: u32,
    output_width: u32,
    output_height: u32,
    render_width: u32,
    render_height: u32,
    render_scale: RenderScale,
    preset: u32,
    frame_index: u32,
    overlay_value: u32,
    overlay_max: u32,
    camera_origin: [i32; 3],
    camera_angles: [f32; 2],
    camera_fov_degrees: f32,
    sun_dir: [f32; 3],
    exposure: f32,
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
            FormatKind::Bgra8Srgb => (
                "present_bgra8.wgsl",
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../assets/shaders/present_bgra8.wgsl"
                )),
            ),
            FormatKind::Rgba16Float => (
                "present_rgba16f.wgsl",
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../assets/shaders/present_rgba16f.wgsl"
                )),
            ),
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
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../assets/shaders/present_upscale_bgra8.wgsl"
                )),
            ),
            FormatKind::Rgba16Float => (
                "present_upscale_rgba16f.wgsl",
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../assets/shaders/present_upscale_rgba16f.wgsl"
                )),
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
        let upscale_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present upscale params"),
            size: std::mem::size_of::<UpscaleParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let scene_words = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present scene words"),
            size: std::mem::size_of::<u64>() as u64,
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
        let probe_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present interaction probe readback"),
            size: probe_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let exposure_state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("graph exposure state"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let mut view = exposure_state.slice(..).get_mapped_range_mut();
            let initial: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
            view.copy_from_slice(bytemuck::cast_slice(&initial));
        }
        exposure_state.unmap();

        let mut presenter = Self {
            format_kind,
            overlay_pipeline,
            overlay_bind_group_layout,
            overlay_params,
            graph_pipelines,
            graph_textures,
            upscale_pipeline,
            upscale_bind_group_layout,
            upscale_params,
            scene_words,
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
            preset: 0,
            frame_index: 0,
            overlay_value: 0,
            overlay_max: 1,
            camera_origin: [0, 0, 0],
            camera_angles: [0.0, 0.0],
            camera_fov_degrees: DEFAULT_CAMERA_FOV_DEGREES,
            sun_dir: [0.45, 0.80, 0.35],
            exposure: 1.0,
        };
        presenter.write_overlay_params(None);
        presenter.write_upscale_params(None);
        presenter
    }

    fn build_params(&self) -> Params {
        Params {
            width: self.render_width,
            height: self.render_height,
            preset: self.preset,
            frame_index: self.frame_index,
            overlay_value: self.overlay_value,
            overlay_max: self.overlay_max,
            exposure: self.exposure,
            _pad0: 0.0,
            camera_x: self.camera_origin[0],
            camera_y: self.camera_origin[1],
            camera_z: self.camera_origin[2],
            _pad1: 0,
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

    fn write_overlay_params(&mut self, queue: Option<&wgpu::Queue>) {
        let params = self.build_params();
        if let Some(queue) = queue {
            queue.write_buffer(&self.overlay_params, 0, bytemuck::bytes_of(&params));
        }
    }

    fn write_upscale_params(&mut self, queue: Option<&wgpu::Queue>) {
        let params = UpscaleParams {
            render_width: self.render_width,
            render_height: self.render_height,
            output_width: self.output_width,
            output_height: self.output_height,
            output_bytes_per_row: self.output_bytes_per_row,
            _padding: [0; 3],
        };
        if let Some(queue) = queue {
            queue.write_buffer(&self.upscale_params, 0, bytemuck::bytes_of(&params));
        }
    }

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
        self.write_overlay_params(Some(queue));
        self.write_upscale_params(Some(queue));
    }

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
        self.write_overlay_params(Some(queue));
        self.write_upscale_params(Some(queue));
    }

    pub fn set_overlay_state(&mut self, frame_index: u32, overlay_value: u32, overlay_max: u32) {
        assert!(overlay_max > 0, "overlay_max must be greater than zero");
        assert!(
            overlay_value <= overlay_max,
            "overlay_value exceeded overlay_max"
        );
        self.frame_index = frame_index;
        self.overlay_value = overlay_value;
        self.overlay_max = overlay_max;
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

    pub fn upload_scene_words(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene_words: &[u32],
    ) {
        let size = std::cmp::max(scene_words.len(), 1) * std::mem::size_of::<u32>();
        if self.scene_words.size() != size as u64 {
            self.scene_words = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("present scene words"),
                size: size as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        let data: &[u32] = if scene_words.is_empty() { &[0] } else { scene_words };
        queue.write_buffer(&self.scene_words, 0, cast_slice(data));
    }

    fn dispatch_render_xy(&self, cpass: &mut wgpu::ComputePass<'_>) {
        cpass.dispatch_workgroups(
            self.render_width.div_ceil(8),
            self.render_height.div_ceil(8),
            1,
        );
    }

    fn dispatch_half_xy(&self, cpass: &mut wgpu::ComputePass<'_>) {
        let half_w = (self.render_width / 2).max(1);
        let half_h = (self.render_height / 2).max(1);
        cpass.dispatch_workgroups(half_w.div_ceil(8), half_h.div_ceil(8), 1);
    }

    fn dispatch_single(&self, cpass: &mut wgpu::ComputePass<'_>) {
        cpass.dispatch_workgroups(1, 1, 1);
    }

    fn encode_game_graph(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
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
                    resource: self.scene_words.as_entire_binding(),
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
                    resource: self.scene_words.as_entire_binding(),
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
                    resource: self.scene_words.as_entire_binding(),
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
                    resource: self.scene_words.as_entire_binding(),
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
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.gi_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(
                        &self.graph_textures.reflect_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.graph_textures.hdr_a_view),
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
                    resource: self.scene_words.as_entire_binding(),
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
                        &self.graph_textures.reflect_view,
                    ),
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
                    resource: self.scene_words.as_entire_binding(),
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
        struct Step<'a> {
            label: &'static str,
            pipeline: &'a wgpu::ComputePipeline,
            bind_group: &'a wgpu::BindGroup,
            extent: (u32, u32),
        }
        let render_extent = (self.render_width, self.render_height);
        let single = (1, 1);
        let steps: [Step<'_>; 13] = [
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
            Step {
                label: "reflect",
                pipeline: &self.graph_pipelines.reflect,
                bind_group: &reflect_bg,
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
        ];
        for step in &steps {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(step.label),
                timestamp_writes: None,
            });
            cpass.set_pipeline(step.pipeline);
            cpass.set_bind_group(0, step.bind_group, &[]);
            cpass.dispatch_workgroups(step.extent.0.div_ceil(8), step.extent.1.div_ceil(8), 1);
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
        let zeroed = InteractionProbe {
            hit_x: 0,
            hit_y: 0,
            hit_z: 0,
            place_x: 0,
            place_y: 0,
            place_z: 0,
            face: 0,
            material: 0,
            has_hit: 0,
            _padding: [0; 3],
        };
        queue.write_buffer(&self.probe, 0, bytemuck::bytes_of(&zeroed));
    }

    pub fn encode_compute_only(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        preset: u32,
    ) {
        self.preset = preset;
        self.write_overlay_params(Some(queue));
        self.write_upscale_params(Some(queue));

        if preset == IN_GAME_PRESET {
            self.encode_game_graph(device, encoder);
        } else {
            self.clear_probe(queue);
            self.encode_overlay(device, encoder);
        }

        self.encode_upscale(device, encoder);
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
        encoder.copy_buffer_to_buffer(
            &self.probe,
            0,
            &self.probe_readback,
            0,
            std::mem::size_of::<InteractionProbe>() as u64,
        );

        queue.submit(Some(encoder.finish()));
    }
}

impl ComputePresenter {
    pub fn render_to_rgb(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: u32,
    ) -> PresentedRgbFrame {
        assert!(
            matches!(self.format_kind, FormatKind::Bgra8Srgb),
            "rgb capture requires a BGRA8 presenter"
        );
        let out_size = u64::from(self.output_bytes_per_row) * u64::from(self.output_height);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present rgb readback"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("present rgb encoder"),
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
                .expect("present rgb callback lock poisoned") = Some(result);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let result = mapped
            .lock()
            .expect("present rgb result lock poisoned")
            .take()
            .expect("present rgb callback did not run");
        result.expect("present rgb readback failed");

        let bytes = slice.get_mapped_range();
        let mut rgb = Vec::with_capacity((self.output_width * self.output_height * 3) as usize);
        for y in 0..self.output_height {
            let row_start = (y * self.output_bytes_per_row) as usize;
            let row = &bytes[row_start..row_start + (self.output_width * 4) as usize];
            for px in row.chunks_exact(4) {
                rgb.extend_from_slice(&[px[2], px[1], px[0]]);
            }
        }
        drop(bytes);
        readback.unmap();

        PresentedRgbFrame {
            width: self.output_width,
            height: self.output_height,
            rgb,
        }
    }

    pub fn read_interaction_probe(&self, device: &wgpu::Device) -> Option<InteractionProbe> {
        let slice = self.probe_readback.slice(..);
        let mapped = std::sync::Arc::new(std::sync::Mutex::new(None));
        let mapped_clone = mapped.clone();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            *mapped_clone
                .lock()
                .expect("interaction probe callback lock poisoned") = Some(result);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let result = mapped
            .lock()
            .expect("interaction probe result lock poisoned")
            .take()
            .expect("interaction probe callback did not run");
        result.expect("interaction probe readback failed");
        let bytes = slice.get_mapped_range();
        let probe = *bytemuck::from_bytes::<InteractionProbe>(&bytes);
        drop(bytes);
        self.probe_readback.unmap();
        Some(probe)
    }
}

impl GpuContext {
    pub fn render_compute_to_surface(
        &mut self,
        frame: &wgpu::SurfaceTexture,
        preset: u32,
    ) -> Option<InteractionProbe> {
        self.presenter
            .encode_and_present(&self.device, &self.queue, frame, preset);
        self.presenter.read_interaction_probe(&self.device)
    }

    pub fn present_compute(&mut self, preset: u32) -> Option<InteractionProbe> {
        let frame = self.acquire_surface_frame()?;
        let probe = self.render_compute_to_surface(&frame, preset);
        frame.present();
        probe
    }
}
