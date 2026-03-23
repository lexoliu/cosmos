use std::borrow::Cow;
use std::path::Path;

use anyhow::Context;
use bytemuck::{Pod, Zeroable};

use crate::headless_gpu::HeadlessGpu;
use crate::preset::ScenePreset;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Params {
    width: u32,
    height: u32,
    bytes_per_row: u32,
    format_kind: u32,
    preset: u32,
    _padding0: u32,
    _padding1: u32,
    _padding2: u32,
}

fn align_to(value: u32, alignment: u32) -> u32 {
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value + (alignment - rem)
    }
}

pub async fn render_present_shader_to_jpeg(
    out_path: impl AsRef<Path>,
    width: u32,
    height: u32,
    preset: ScenePreset,
) -> anyhow::Result<()> {
    let gpu = HeadlessGpu::new().await?;

    // We force BGRA8 output for JPEG.
    let bytes_per_row = align_to(width * 4, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let out_size = u64::from(bytes_per_row) * u64::from(height);

    let out = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("present out"),
        size: out_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("present readback"),
        size: out_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let params_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("present params"),
        size: std::mem::size_of::<Params>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let params = Params {
        width,
        height,
        bytes_per_row,
        format_kind: 0,
        preset: preset.as_u32(),
        _padding0: 0,
        _padding1: 0,
        _padding2: 0,
    };
    gpu.queue
        .write_buffer(&params_buf, 0, bytemuck::bytes_of(&params));

    let shader_src = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/shaders/present_bgra8.wgsl"
    ));
    let shader = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("present_bgra8.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(shader_src)),
        });

    let bgl = gpu
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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

    let layout = gpu
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("present pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

    let pipeline = gpu
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("present pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

    let scene_words: [u32; 7] = if matches!(preset, ScenePreset::Clear) {
        [0, 0, 0, 0, 0, 0, 0]
    } else {
        [1, 0, 0, 0, 0, 1, 0]
    };
    let scene_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("present scene words"),
        size: std::mem::size_of_val(&scene_words) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue
        .write_buffer(&scene_buf, 0, bytemuck::cast_slice(&scene_words));

    let interaction_probe = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("present interaction probe"),
        size: 48,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("present bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: out.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: scene_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: interaction_probe.as_entire_binding(),
            },
        ],
    });

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("present encoder"),
        });

    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("present compute"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((width + 7) / 8, (height + 7) / 8, 1);
    }

    encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, out_size);
    gpu.queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = tokio::sync::oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });

    // Drive the map callback.
    gpu.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    })?;
    rx.await.context("map_async dropped")??;

    let data = slice.get_mapped_range();

    // Convert BGRA8 -> RGB
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        let row_start = (y * bytes_per_row) as usize;
        let row = &data[row_start..row_start + (width * 4) as usize];
        for px in row.chunks_exact(4) {
            let b = px[0];
            let g = px[1];
            let r = px[2];
            rgb.extend_from_slice(&[r, g, b]);
        }
    }

    drop(data);
    readback.unmap();

    let file = std::fs::File::create(out_path.as_ref()).context("create jpeg file")?;
    let mut encoder = image::codecs::jpeg::JpegEncoder::new(file);
    encoder
        .encode(&rgb, width, height, image::ColorType::Rgb8.into())
        .context("encode jpeg")?;

    Ok(())
}
