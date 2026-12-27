//! `MetalFX` temporal reconstruction on the same queue as the wgpu graph.

use foreign_types::ForeignType;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLDevice, MTLPixelFormat, MTLTexture};
use objc2_metal_fx::{
    MTLFXTemporalScaler, MTLFXTemporalScalerBase as _, MTLFXTemporalScalerDescriptor as Descriptor,
};
use wgpu::hal::api::Metal;

use super::{
    make_pipeline, make_shader, storage_texture_entry, texture_entry, uniform_buffer_entry,
};
use crate::{TemporalUpscaleInputs, TemporalUpscaler, UpscalerBackend};

type Scaler = Retained<ProtocolObject<dyn MTLFXTemporalScaler>>;

#[derive(Debug)]
pub(super) struct MetalFx {
    scaler: Scaler,
    params: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    depth: wgpu::TextureView,
    output: wgpu::TextureView,
    format: MTLPixelFormat,
    reset: bool,
    allocations: u64,
}

fn create_scaler(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: MTLPixelFormat,
) -> Option<Scaler> {
    if !objc2::available!(macos = 14.0) {
        return None;
    }
    // SAFETY: Retain the MTLDevice under the HAL guard and device lock. The
    // descriptor is owned here and only used on supported systems/devices.
    unsafe {
        let hal = device.as_hal::<Metal>()?;
        let gpu: Retained<ProtocolObject<dyn MTLDevice>> =
            Retained::retain(hal.raw_device().lock().as_ptr().cast())?;
        drop(hal);
        if !Descriptor::supportsDevice(&gpu) {
            return None;
        }
        let desc = Descriptor::new();
        desc.setInputWidth(width as usize);
        desc.setInputHeight(height as usize);
        desc.setOutputWidth(width as usize);
        desc.setOutputHeight(height as usize);
        desc.setColorTextureFormat(format);
        desc.setDepthTextureFormat(MTLPixelFormat::R32Float);
        desc.setMotionTextureFormat(MTLPixelFormat::RG16Float);
        desc.setOutputTextureFormat(MTLPixelFormat::RGBA16Float);
        desc.setInputContentPropertiesEnabled(true);
        desc.setInputContentMinScale(1.0);
        desc.setInputContentMaxScale(
            Descriptor::supportedInputContentMaxScaleForDevice(&gpu).min(3.0),
        );
        desc.newTemporalScalerWithDevice(&gpu)
    }
}

fn target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("MetalFX temporal target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            // MetalFX requires shader read/write and render-target usage
            // on the output texture. The depth conversion only needs storage.
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | if format == wgpu::TextureFormat::Rgba16Float {
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                } else {
                    wgpu::TextureUsages::empty()
                },
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

impl MetalFx {
    pub(super) fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        hdr: bool,
        params: &wgpu::Buffer,
    ) -> Option<Self> {
        let format = if hdr {
            MTLPixelFormat::RGBA16Float
        } else {
            MTLPixelFormat::RGBA8Unorm
        };
        let scaler = create_scaler(device, width, height, format)?;
        let shader = make_shader(
            device,
            "metalfx_depth.wgsl",
            crate::shader::sources::METALFX_DEPTH_WGSL,
        );
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MetalFX reverse Z"),
            entries: &[
                uniform_buffer_entry(0),
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                storage_texture_entry(2, wgpu::TextureFormat::R32Float),
            ],
        });
        Some(Self {
            scaler,
            params: params.clone(),
            pipeline: make_pipeline(device, "MetalFX depth", &layout, &shader),
            depth: target(device, width, height, wgpu::TextureFormat::R32Float),
            output: target(device, width, height, wgpu::TextureFormat::Rgba16Float),
            format,
            reset: true,
            allocations: 1,
        })
    }
}

fn metal_texture(view: &wgpu::TextureView) -> Retained<ProtocolObject<dyn MTLTexture>> {
    // SAFETY: The view owns a live Metal texture. Retain it before releasing
    // the HAL guard so the native object remains valid during encoding.
    unsafe {
        let texture = view
            .texture()
            .as_hal::<Metal>()
            .expect("MetalFX needs a Metal texture");
        Retained::retain(texture.raw_handle().as_ptr().cast()).expect("live MTLTexture")
    }
}

impl TemporalUpscaler for MetalFx {
    fn minimum_scale(&self) -> f32 {
        // SAFETY: The initialized descriptor fixes this read-only limit.
        unsafe { self.scaler.inputContentMaxScale().recip() }
    }
    fn backend(&self) -> UpscalerBackend {
        UpscalerBackend::MetalFx
    }
    fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        let size = self.output.texture().size();
        if (size.width, size.height) == (width, height) {
            return true;
        }
        let Some(scaler) = create_scaler(device, width, height, self.format) else {
            return false;
        };
        self.scaler = scaler;
        self.depth = target(device, width, height, wgpu::TextureFormat::R32Float);
        self.output = target(device, width, height, wgpu::TextureFormat::Rgba16Float);
        self.reset = true;
        self.allocations += 1;
        true
    }
    fn reset_history(&mut self) {
        self.reset = true;
    }
    fn output_view(&self) -> &wgpu::TextureView {
        &self.output
    }
    fn texture_allocation_count(&self) -> u64 {
        self.allocations
    }
    #[allow(clippy::cast_precision_loss)]
    fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &TemporalUpscaleInputs<'_>,
    ) {
        let (w, h) = inputs.render_extent;
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("MetalFX depth inputs"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(inputs.pos_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.depth),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("MetalFX depth"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        let textures = [inputs.color, inputs.motion, &self.depth, &self.output];
        encoder.transition_resources(
            std::iter::empty(),
            textures
                .into_iter()
                .enumerate()
                .map(|(i, view)| wgpu::TextureTransition {
                    texture: view.texture(),
                    selector: None,
                    state: if i == 3 {
                        wgpu::TextureUses::STORAGE_WRITE_ONLY
                    } else {
                        wgpu::TextureUses::RESOURCE
                    },
                }),
        );
        // wgpu 27 defers pass recording until finish(), whereas as_hal_mut
        // records immediately. Submit the producers first on the same queue,
        // then start the output command buffer with the native consumer.
        let tail = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("MetalFX and presentation"),
        });
        queue.submit([std::mem::replace(encoder, tail).finish()]);
        let [color, motion, depth, output] = textures.map(metal_texture);
        let scaler = &self.scaler;
        // SAFETY: All four textures match the descriptor and are retained
        // through encoding. No pass is open. wgpu owns and submits the command
        // buffer, which is borrowed only for the duration of the callback.
        unsafe {
            scaler.setColorTexture(Some(&color));
            scaler.setMotionTexture(Some(&motion));
            scaler.setDepthTexture(Some(&depth));
            scaler.setOutputTexture(Some(&output));
            scaler.setDepthReversed(true);
            scaler.setInputContentWidth(w as usize);
            scaler.setInputContentHeight(h as usize);
            // raymarch stores unjittered previous UV minus current UV.
            scaler.setMotionVectorScaleX(w as f32);
            scaler.setMotionVectorScaleY(h as f32);
            // Ray generation offsets the sample location in image space.
            // The projection of a stationary point shifts by the opposite amount.
            scaler.setJitterOffsetX(-inputs.jitter_offset[0]);
            scaler.setJitterOffsetY(-inputs.jitter_offset[1]);
            scaler.setReset(self.reset || inputs.reset_history || !inputs.history_valid);
            encoder.as_hal_mut::<Metal, _, _>(|hal| {
                let buffer = hal
                    .and_then(|e| e.raw_command_buffer())
                    .expect("open Metal command buffer");
                scaler.encodeToCommandBuffer(&*buffer.as_ptr().cast());
            });
        }
        self.reset = false;
    }
}
