use std::borrow::Cow;

use bytemuck::{Pod, Zeroable, cast_slice};

use crate::{GpuContext, RenderScale};

pub const MIN_CAMERA_FOV_DEGREES: f32 = 60.0;
pub const MAX_CAMERA_FOV_DEGREES: f32 = 120.0;
pub const DEFAULT_CAMERA_FOV_DEGREES: f32 = 2.0 * 0.95 * 180.0 / std::f32::consts::PI;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Params {
    width: u32,
    height: u32,
    preset: u32,
    frame_index: u32,
    overlay_value: u32,
    overlay_max: u32,
    camera_x: i32,
    camera_y: i32,
    camera_z: i32,
    camera_yaw: f32,
    camera_pitch: f32,
    camera_fov_degrees: f32,
    _padding: [u32; 2],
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
    Bgra8Srgb = 0,
    Rgba16Float = 1,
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
pub struct ComputePresenter {
    format_kind: FormatKind,
    scene_pipeline: wgpu::ComputePipeline,
    scene_bind_group_layout: wgpu::BindGroupLayout,
    scene_params: wgpu::Buffer,
    upscale_pipeline: wgpu::ComputePipeline,
    upscale_bind_group_layout: wgpu::BindGroupLayout,
    upscale_params: wgpu::Buffer,
    scene_words: wgpu::Buffer,
    probe: wgpu::Buffer,
    probe_readback: wgpu::Buffer,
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

        let (scene_shader_label, scene_shader_src) = match format_kind {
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
        let scene_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(scene_shader_label),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(scene_shader_src)),
        });

        let scene_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("present scene bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: format_kind.render_texture_format(),
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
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

        let scene_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("present scene pipeline layout"),
                bind_group_layouts: &[&scene_bind_group_layout],
                push_constant_ranges: &[],
            });
        let scene_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("present scene pipeline"),
            layout: Some(&scene_pipeline_layout),
            module: &scene_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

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
        let upscale_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(upscale_shader_label),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(upscale_shader_src)),
        });

        let upscale_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("present upscale bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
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

        let upscale_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("present upscale pipeline layout"),
                bind_group_layouts: &[&upscale_bind_group_layout],
                push_constant_ranges: &[],
            });
        let upscale_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("present upscale pipeline"),
            layout: Some(&upscale_pipeline_layout),
            module: &upscale_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let (out, output_bytes_per_row) = create_output_buffer(device, format_kind, width, height);
        let (render_target, render_target_view) =
            create_render_target(device, format_kind, render_width, render_height);

        let scene_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present scene params"),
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

        let mut presenter = Self {
            format_kind,
            scene_pipeline,
            scene_bind_group_layout,
            scene_params,
            upscale_pipeline,
            upscale_bind_group_layout,
            upscale_params,
            scene_words,
            probe,
            probe_readback,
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
        };
        presenter.write_scene_params(None);
        presenter.write_upscale_params(None);
        presenter
    }

    fn write_scene_params(&mut self, queue: Option<&wgpu::Queue>) {
        let params = Params {
            width: self.render_width,
            height: self.render_height,
            preset: self.preset,
            frame_index: self.frame_index,
            overlay_value: self.overlay_value,
            overlay_max: self.overlay_max,
            camera_x: self.camera_origin[0],
            camera_y: self.camera_origin[1],
            camera_z: self.camera_origin[2],
            camera_yaw: self.camera_angles[0],
            camera_pitch: self.camera_angles[1],
            camera_fov_degrees: self.camera_fov_degrees,
            _padding: [0, 0],
        };
        if let Some(queue) = queue {
            queue.write_buffer(&self.scene_params, 0, bytemuck::bytes_of(&params));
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
        self.write_scene_params(Some(queue));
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
        self.write_scene_params(Some(queue));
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
        let data: &[u32] = if scene_words.is_empty() {
            &[0]
        } else {
            scene_words
        };
        queue.write_buffer(&self.scene_words, 0, cast_slice(data));
    }

    pub fn encode_compute_only(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        preset: u32,
    ) {
        self.preset = preset;
        self.write_scene_params(Some(queue));
        self.write_upscale_params(Some(queue));

        let scene_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present scene bg"),
            layout: &self.scene_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.render_target_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.scene_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.scene_words.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.probe.as_entire_binding(),
                },
            ],
        });

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("present scene compute"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.scene_pipeline);
            cpass.set_bind_group(0, &scene_bind_group, &[]);
            cpass.dispatch_workgroups(
                self.render_width.div_ceil(8),
                self.render_height.div_ceil(8),
                1,
            );
        }

        let upscale_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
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

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("present upscale compute"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.upscale_pipeline);
            cpass.set_bind_group(0, &upscale_bind_group, &[]);
            cpass.dispatch_workgroups(
                self.output_width.div_ceil(8),
                self.output_height.div_ceil(8),
                1,
            );
        }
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
