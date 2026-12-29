//! `MetalFX` temporal reconstruction on the same queue as the wgpu graph.

use foreign_types::ForeignType;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLCommandBuffer, MTLDevice, MTLPixelFormat, MTLResource as _, MTLStorageMode, MTLTexture,
};
use objc2_metal_fx::{
    MTLFXTemporalScaler, MTLFXTemporalScalerBase as _, MTLFXTemporalScalerDescriptor as Descriptor,
};
use wgpu::hal::api::Metal;

use super::{
    HistoryBindings, LinearTarget, PresentUpscaler, make_pipeline, make_shader,
    storage_texture_entry, texture_entry, uniform_buffer_entry,
};
use crate::{TemporalUpscaleInputs, TemporalUpscaler, UpscalerBackend};

type Scaler = Retained<ProtocolObject<dyn MTLFXTemporalScaler>>;

#[derive(Debug)]
pub(super) struct MetalFx {
    scaler: Scaler,
    params: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bindings: HistoryBindings<3>,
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
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC
                } else {
                    wgpu::TextureUsages::empty()
                },
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

impl MetalFx {
    // Metal can add native flags to support first-use clears. Require
    // explicit render-target usage as well as the scaler's actual flags.
    fn direct_output(
        &self,
        frame: &wgpu::Texture,
    ) -> Option<(wgpu::TextureView, Retained<ProtocolObject<dyn MTLTexture>>)> {
        let expected = self.output.texture();
        let required =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::STORAGE_BINDING;
        if !frame.usage().contains(required)
            || frame.size() != expected.size()
            || frame.format() != expected.format()
        {
            return None;
        }
        let view = frame.create_view(&wgpu::TextureViewDescriptor::default());
        let texture = metal_texture(&view);
        // SAFETY: The retained scaler owns this read-only requirement.
        let usage = unsafe { self.scaler.outputTextureUsage() };
        (texture.storageMode() == MTLStorageMode::Private && texture.usage().contains(usage))
            .then_some((view, texture))
    }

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
                // Declare the native write in the producer command buffer.
                // This schedules wgpu's first-use clear before MetalFX,
                // rather than on the subsequent UI load or readback.
                storage_texture_entry(3, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        Some(Self {
            scaler,
            params: params.clone(),
            pipeline: make_pipeline(device, "MetalFX depth", &layout, &shader),
            bindings: HistoryBindings::new("MetalFX depth inputs", layout),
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

// wgpu records passes at finish(). Its independent compute dispatches
// may complete while MetalFX is still writing. Read the GPU clock from
// each command buffer after the presentation submission has completed.
fn command_time(
    encoder: &mut wgpu::CommandEncoder,
    read: fn(&ProtocolObject<dyn MTLCommandBuffer>) -> f64,
) -> impl FnOnce() -> f64 + Send + use<> {
    // SAFETY: Clone the owned Metal handle under the HAL guard. wgpu
    // retains ownership of encoding and submission. The completion callback
    // only reads timestamps, and drops its copy after the read.
    let buffer = unsafe {
        encoder.as_hal_mut::<Metal, _, _>(|hal| {
            hal.and_then(|e| e.raw_command_buffer())
                .expect("open Metal command buffer")
                .clone()
        })
    };
    // SAFETY: The captured MTLCommandBuffer is retained through the read.
    move || read(unsafe { &*buffer.as_ptr().cast() })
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
        self.bindings.clear();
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
    fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &TemporalUpscaleInputs<'_>,
    ) {
        self.reconstruct(device, queue, encoder, inputs, None);
    }
}

impl PresentUpscaler for MetalFx {
    #[allow(clippy::cast_precision_loss)]
    fn reconstruct(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &TemporalUpscaleInputs<'_>,
        mut target: Option<LinearTarget<'_>>,
    ) -> bool {
        let direct = target.as_ref().and_then(|t| self.direct_output(t.frame));
        let (direct, output) = direct.map_or_else(
            || (None, metal_texture(&self.output)),
            |(view, texture)| (Some(view), texture),
        );
        let presented = direct.is_some() || target.as_ref().is_some_and(LinearTarget::can_copy);
        let destination = direct.as_ref().unwrap_or(&self.output);
        let (w, h) = inputs.render_extent;
        let bg = self.bindings.get(
            device,
            [inputs.pos_depth, &self.depth, destination],
            &self.params,
            |[positions, depth, target], params| {
                [(0, params), (1, positions), (2, depth), (3, target)]
            },
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("MetalFX depth"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        if direct.is_some() {
            // Drawable views must not survive into another frame.
            self.bindings.clear();
        }
        let textures = [inputs.color, inputs.motion, &self.depth];
        encoder.transition_resources(
            std::iter::empty(),
            textures.into_iter().map(|view| wgpu::TextureTransition {
                texture: view.texture(),
                selector: None,
                state: wgpu::TextureUses::RESOURCE,
            }),
        );
        // wgpu 27 defers pass recording until finish(), whereas as_hal_mut
        // records immediately. Submit the producers first on the same queue,
        // then start the output command buffer with the native consumer.
        let tail = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("MetalFX and presentation"),
        });
        let timing = target
            .as_mut()
            .filter(|_| presented)
            .and_then(|t| t.timer.native_completion())
            .map(|done| (done, command_time(encoder, MTLCommandBuffer::GPUStartTime)));
        queue.submit([std::mem::replace(encoder, tail).finish()]);
        let [color, motion, depth] = textures.map(metal_texture);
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
            if direct.is_some() {
                // The submission tracks this frame. Don't retain a drawable
                // in the scaler between presentations.
                scaler.setOutputTexture(None);
            }
        }
        if let Some(t) = target.filter(LinearTarget::can_copy) {
            t.copy_from(encoder, &self.output);
        }
        if let Some((done, start)) = timing {
            let end = command_time(encoder, MTLCommandBuffer::GPUEndTime);
            encoder.on_submitted_work_done(move || {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "single-frame duration in milliseconds"
                )]
                let ms = ((end() - start()) * 1000.0) as f32;
                done(ms);
            });
        }
        self.reset = false;
        presented
    }
}

#[cfg(test)]
#[path = "../../tests/common/block_on.rs"]
mod executor;

#[test]
fn a_fresh_metal_drawable_keeps_the_reconstruction_through_ui_load() {
    use super::{ComputePresenter, IN_GAME_PRESET, readback_rgba16f_texture};
    use crate::{RenderScale, gpu::WINDOW_USAGE, request_device_with_optional_features};
    use executor::block_on;
    use objc2::runtime::AnyObject;

    let instance = wgpu::Instance::default();
    // SAFETY: +new returns an owned CAMetalLayer. It remains unattached
    // and outlives the surface and every drawable acquired from it.
    let layer: Retained<AnyObject> = unsafe { objc2::msg_send![objc2::class!(CAMetalLayer), new] };
    let target =
        wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(Retained::as_ptr(&layer).cast_mut().cast());
    // SAFETY: target points to the live Metal layer above.
    let surface = unsafe { instance.create_surface_unsafe(target) }.unwrap();
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        compatible_surface: Some(&surface),
        ..Default::default()
    }))
    .unwrap();
    let (device, queue) = block_on(request_device_with_optional_features(
        &adapter,
        "window test",
    ))
    .unwrap();
    let (d, q) = (&device, &queue);
    let format = wgpu::TextureFormat::Rgba16Float;
    let (width, height) = (193, 109);
    surface.configure(
        d,
        &wgpu::SurfaceConfiguration {
            usage: WINDOW_USAGE | wgpu::TextureUsages::COPY_SRC,
            format,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        },
    );
    for backend in [UpscalerBackend::ComputeTAAU, UpscalerBackend::MetalFx] {
        let mut p = ComputePresenter::with_upscaler(d, format, width, height, backend);
        p.set_render_scale(d, RenderScale::new(0.5));
        p.set_sun_direction(0.1, 0.5, -1.0);
        for (index, hdr) in [(0, true), (1, false), (2, true)] {
            let frame = surface.get_current_texture().unwrap();
            p.set_hdr_output(hdr);
            p.set_frame_index(index);
            p.present_window(d, q, &frame.texture, IN_GAME_PRESET);
            let mut encoder = d.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let view = frame
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("HUD load"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            }));
            let read = |encoder, texture: &wgpu::Texture| {
                readback_rgba16f_texture(
                    d,
                    q,
                    encoder,
                    texture,
                    width,
                    height,
                    std::convert::identity,
                )
            };
            let image = read(encoder, &frame.texture);
            assert!(image.iter().flatten().all(|v| v.is_finite()));
            assert!(image.iter().any(|rgb| rgb[2] > 0.0));
            if hdr {
                let reconstruction = read(
                    d.create_command_encoder(&wgpu::CommandEncoderDescriptor::default()),
                    p.upscaler.output_view().texture(),
                );
                assert_eq!(image, reconstruction);
            } else {
                assert!(image.iter().all(|rgba| rgba[..3].iter().all(|&v| v <= 1.0)));
            }
            if p.supports_gpu_timestamps() {
                let ms = p.wait_gpu_frame_ms(d, q).expect("GPU duration");
                assert!(ms.is_finite() && ms > 0.0);
                assert_eq!(p.gpu_timer.take_drs_sample(d, q), Some(ms));
                assert_eq!(p.gpu_timer.take_drs_sample(d, q), None);
            }
        }
    }
}
