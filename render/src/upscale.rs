//! Temporal upscaler abstraction and pure-`wgpu` `ComputeTAAU` implementation.
//!
//! Spec 05 places all temporal upscalers (`ComputeTAAU`, `MetalFxUpscaler`,
//! `DlssUpscaler`, `DirectSrUpscaler`) behind one `TemporalUpscaler` trait so
//! the render graph never branches on platform or vendor upscaler internals.
//!
//! `ComputeTAAU` allocates its ping-pong history textures once at the maximum
//! output resolution and reuses them across every DRS `render_extent` change
//! with zero GPU texture allocations.

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};

use crate::platform::UpscalerBackend;
use crate::shader::{resolve_includes, sources};

/// Per-frame semantic inputs consumed by any [`TemporalUpscaler`] backend.
#[derive(Debug)]
pub struct TemporalUpscaleInputs<'a> {
    /// Post-composite color buffer (LDR `rgba8unorm` or HDR `rgba16float`)
    /// containing the active sub-viewport `render_extent` at `(0, 0)`.
    pub color: &'a wgpu::TextureView,
    /// Current frame G-buffer `position_depth` (`rgba32float`).
    pub pos_depth: &'a wgpu::TextureView,
    /// Previous frame G-buffer `position_depth` (`rgba32float`) for depth
    /// disocclusion rejection.
    pub prev_pos_depth: &'a wgpu::TextureView,
    /// Current frame `rg16float` motion vectors (`prev_uv - curr_uv`).
    pub motion: &'a wgpu::TextureView,
    /// Current frame `normal_material` (`rgba32uint`).
    pub normal_material: &'a wgpu::TextureView,
    /// Previous frame `normal_material` (`rgba32uint`).
    pub prev_normal_material: &'a wgpu::TextureView,
    /// Current exposure state storage buffer.
    pub exposure: &'a wgpu::Buffer,
    /// Active internal render sub-viewport `(width, height)`.
    pub render_extent: (u32, u32),
    /// Previous frame's active internal render sub-viewport `(width, height)`.
    pub prev_render_extent: (u32, u32),
    /// Target output resolution `(width, height)`.
    pub output_extent: (u32, u32),
    /// Sub-pixel camera jitter in internal render pixels (`[-0.5, 0.5)`).
    pub jitter_offset: [f32; 2],
    /// Camera origin delta `(curr - prev)` in metres for depth reprojection.
    pub camera_delta: [f32; 3],
    /// Subtle contrast-adaptive sharpening strength (`0.0..=1.0`).
    pub sharpen_strength: f32,
    /// Reactive weight (`0.0..=1.0`) boosting current-frame responsiveness.
    pub reactive_weight: f32,
    /// Whether previous-frame history textures contain valid data.
    pub history_valid: bool,
    /// Force a clean temporal history reset this frame.
    pub reset_history: bool,
    /// True when the surface format is linear scRGB HDR (`Rgba16Float`).
    pub is_hdr: bool,
}

/// Cross-platform interface for temporal upscalers (`ComputeTAAU`, `MetalFX`,
/// `DLSS`, `DirectSR`).
pub trait TemporalUpscaler: std::fmt::Debug {
    /// Identify which upscaler backend this instance runs.
    fn backend(&self) -> UpscalerBackend;

    /// Smallest input/output dimension ratio the backend can reconstruct.
    fn minimum_scale(&self) -> f32 {
        crate::RenderScale::MIN
    }

    /// Resize output-resolution history buffers when the OS window resizes.
    /// Never called on DRS `RenderScale` changes. Returns false when the
    /// backend cannot reconstruct the new size and must be replaced.
    fn resize(&mut self, device: &wgpu::Device, output_width: u32, output_height: u32) -> bool;

    /// Invalidate accumulated temporal history (e.g. on camera cut or preset switch).
    fn reset_history(&mut self);

    /// Encode the temporal upscaling pass into `encoder`.
    fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &TemporalUpscaleInputs<'_>,
    );

    /// Output texture view written by the most recent [`Self::encode`] call at
    /// full `output_extent`.
    fn output_view(&self) -> &wgpu::TextureView;

    /// Total number of output-history texture pool allocations performed since
    /// creation (1 on construction, incremented only on `resize()`).
    fn texture_allocation_count(&self) -> u64;
}

/// Mirrors `TaauParams` in `assets/shaders/taau.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct TaauParams {
    render_width: u32,
    render_height: u32,
    output_width: u32,
    output_height: u32,
    prev_render_width: u32,
    prev_render_height: u32,
    history_valid: u32,
    is_hdr: u32,
    jitter_x: f32,
    jitter_y: f32,
    sharpen_strength: f32,
    reactive_weight: f32,
    cam_delta_x: f32,
    cam_delta_y: f32,
    cam_delta_z: f32,
    _pad0: f32,
}

/// Pure-`wgpu` compute temporal anti-aliasing and upscaling (`ComputeTAAU`).
///
/// Uses closest-depth 3×3 velocity dilation, unjittered Lanczos/Gaussian
/// current-frame reconstruction, 5-tap Catmull-Rom history reprojection, and
/// `YCoCg` neighbourhood variance clipping with depth/normal disocclusion gating.
#[derive(Debug)]
pub struct ComputeTAAU {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    linear_sampler: wgpu::Sampler,
    params_buffer: wgpu::Buffer,
    history: [wgpu::Texture; 2],
    history_views: [wgpu::TextureView; 2],
    /// Index of the texture written by the latest `encode` call.
    write_index: usize,
    output_width: u32,
    output_height: u32,
    has_valid_history: bool,
    texture_allocations: u64,
}

impl ComputeTAAU {
    /// Allocate the `ComputeTAAU` compute pipeline and output-resolution
    /// ping-pong history textures once at `(output_width, output_height)`.
    #[must_use]
    pub fn new(device: &wgpu::Device, output_width: u32, output_height: u32) -> Self {
        let output_width = output_width.max(1);
        let output_height = output_height.max(1);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("taau.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(resolve_includes(sources::TAAU_WGSL))),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compute taau bgl"),
            entries: &[
                // 0: TaauParams uniform
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 1: current color (active sub-rect render_width x render_height)
                tex2d_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                // 2: current pos_depth (rgba32float)
                tex2d_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                // 3: previous pos_depth (rgba32float)
                tex2d_entry(3, wgpu::TextureSampleType::Float { filterable: false }),
                // 4: motion vectors (rg16float)
                tex2d_entry(4, wgpu::TextureSampleType::Float { filterable: false }),
                // 5: current normal_material (rgba32uint)
                tex2d_entry(5, wgpu::TextureSampleType::Uint),
                // 6: previous normal_material (rgba32uint)
                tex2d_entry(6, wgpu::TextureSampleType::Uint),
                // 7: previous output history (rgba16float, output_width x output_height, hardware linear)
                tex2d_entry(7, wgpu::TextureSampleType::Float { filterable: true }),
                // 8: current output history write (rgba16float, output_width x output_height)
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                // 9: exposure state storage buffer (read-only)
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 10: clamp-to-edge linear sampler for 5-tap hardware Catmull-Rom history
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("compute taau linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("compute taau layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("compute taau pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compute taau params"),
            size: std::mem::size_of::<TaauParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (history, history_views) = create_history_pair(device, output_width, output_height);

        Self {
            pipeline,
            bind_group_layout,
            linear_sampler,
            params_buffer,
            history,
            history_views,
            write_index: 0,
            output_width,
            output_height,
            has_valid_history: false,
            texture_allocations: 1,
        }
    }
}

impl TemporalUpscaler for ComputeTAAU {
    fn backend(&self) -> UpscalerBackend {
        UpscalerBackend::ComputeTAAU
    }

    fn resize(&mut self, device: &wgpu::Device, output_width: u32, output_height: u32) -> bool {
        let output_width = output_width.max(1);
        let output_height = output_height.max(1);
        if self.output_width == output_width && self.output_height == output_height {
            return true;
        }
        self.output_width = output_width;
        self.output_height = output_height;
        let (history, history_views) = create_history_pair(device, output_width, output_height);
        self.history = history;
        self.history_views = history_views;
        self.write_index = 0;
        self.has_valid_history = false;
        self.texture_allocations += 1;
        true
    }

    fn reset_history(&mut self) {
        self.has_valid_history = false;
    }

    fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &TemporalUpscaleInputs<'_>,
    ) {
        let read_index = self.write_index;
        let write_index = 1 - read_index;
        let use_history = self.has_valid_history && inputs.history_valid && !inputs.reset_history;

        let params = TaauParams {
            render_width: inputs.render_extent.0,
            render_height: inputs.render_extent.1,
            output_width: inputs.output_extent.0,
            output_height: inputs.output_extent.1,
            prev_render_width: inputs.prev_render_extent.0,
            prev_render_height: inputs.prev_render_extent.1,
            history_valid: u32::from(use_history),
            is_hdr: u32::from(inputs.is_hdr),
            jitter_x: inputs.jitter_offset[0],
            jitter_y: inputs.jitter_offset[1],
            sharpen_strength: inputs.sharpen_strength,
            reactive_weight: inputs.reactive_weight,
            cam_delta_x: inputs.camera_delta[0],
            cam_delta_y: inputs.camera_delta[1],
            cam_delta_z: inputs.camera_delta[2],
            _pad0: 0.0,
        };
        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&params));

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("compute taau bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(inputs.color),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(inputs.pos_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(inputs.prev_pos_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(inputs.motion),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(inputs.normal_material),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(inputs.prev_normal_material),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.history_views[read_index]),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&self.history_views[write_index]),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: inputs.exposure.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
            ],
        });

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("compute taau"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipeline);
        cpass.set_bind_group(0, &bind_group, &[]);
        cpass.dispatch_workgroups(
            inputs.output_extent.0.div_ceil(8),
            inputs.output_extent.1.div_ceil(8),
            1,
        );

        self.write_index = write_index;
        self.has_valid_history = true;
    }

    fn output_view(&self) -> &wgpu::TextureView {
        &self.history_views[self.write_index]
    }

    fn texture_allocation_count(&self) -> u64 {
        self.texture_allocations
    }
}

const fn tex2d_entry(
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

fn create_history_pair(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> ([wgpu::Texture; 2], [wgpu::TextureView; 2]) {
    let make = |label: &str| {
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
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    };
    let (tex_a, view_a) = make("taau history a");
    let (tex_b, view_b) = make("taau history b");
    ([tex_a, tex_b], [view_a, view_b])
}
