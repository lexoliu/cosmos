use std::borrow::Cow;

use bytemuck::{Pod, Zeroable, cast_slice};

use crate::GpuContext;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Params {
    width: u32,
    height: u32,
    bytes_per_row: u32,
    format_kind: u32,
    preset: u32,
    frame_index: u32,
    overlay_value: u32,
    overlay_max: u32,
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

    const fn as_u32(self) -> u32 {
        self as u32
    }
}

#[derive(Debug)]
pub struct ComputePresenter {
    format_kind: FormatKind,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    scene_words: wgpu::Buffer,
    out: wgpu::Buffer,
    bytes_per_row: u32,
    width: u32,
    height: u32,
    preset: u32,
    frame_index: u32,
    overlay_value: u32,
    overlay_max: u32,
}

fn align_to(value: u32, alignment: u32) -> u32 {
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value + (alignment - rem)
    }
}

impl ComputePresenter {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let format_kind = FormatKind::from_surface_format(format);

        let (shader_label, shader_src) = match format_kind {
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
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(shader_label),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(shader_src)),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("present bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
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
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("present pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("present pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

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

        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let scene_words = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present scene words"),
            size: std::mem::size_of::<u64>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut presenter = Self {
            format_kind,
            pipeline,
            bind_group_layout,
            params,
            scene_words,
            out,
            bytes_per_row,
            width,
            height,
            preset: 0,
            frame_index: 0,
            overlay_value: 0,
            overlay_max: 1,
        };

        presenter.write_params(None);
        presenter
    }

    fn write_params(&mut self, queue: Option<&wgpu::Queue>) {
        let params = Params {
            width: self.width,
            height: self.height,
            bytes_per_row: self.bytes_per_row,
            format_kind: self.format_kind.as_u32(),
            preset: self.preset,
            frame_index: self.frame_index,
            overlay_value: self.overlay_value,
            overlay_max: self.overlay_max,
        };
        if let Some(queue) = queue {
            queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        }
    }

    pub fn resize(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        self.bytes_per_row = align_to(
            width * self.format_kind.bytes_per_pixel(),
            wgpu::COPY_BYTES_PER_ROW_ALIGNMENT,
        );

        let out_size = u64::from(self.bytes_per_row) * u64::from(height);
        self.out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present out"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        self.write_params(Some(queue));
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

    pub fn upload_scene_words(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene_words: &[u64],
    ) {
        let size = std::cmp::max(scene_words.len(), 1) * std::mem::size_of::<u64>();
        if self.scene_words.size() != size as u64 {
            self.scene_words = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("present scene words"),
                size: size as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        let data: &[u64] = if scene_words.is_empty() {
            &[0]
        } else {
            scene_words
        };
        queue.write_buffer(&self.scene_words, 0, cast_slice(data));
    }

    pub fn encode_and_present(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &wgpu::SurfaceTexture,
        preset: u32,
    ) {
        self.preset = preset;
        self.write_params(Some(queue));
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.scene_words.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("present encoder"),
        });

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("present compute"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            let gx = self.width.div_ceil(8);
            let gy = self.height.div_ceil(8);
            cpass.dispatch_workgroups(gx, gy, 1);
        }

        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.out,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &frame.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );

        queue.submit(Some(encoder.finish()));
    }
}

impl GpuContext {
    pub fn present_compute(&mut self, preset: u32) {
        let Some(frame) = self.acquire_surface_frame() else {
            return;
        };

        self.presenter
            .encode_and_present(&self.device, &self.queue, &frame, preset);
        frame.present();
    }
}
