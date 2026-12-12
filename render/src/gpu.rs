use wgpu::{
    Backends, DeviceDescriptor, InstanceDescriptor, Limits, PowerPreference, RequestAdapterOptions,
};

use crate::context::{RenderContext, SurfaceConfig, select_present_mode};
use crate::error::RenderError;
use crate::platform::PlatformCapabilities;
use crate::present::ComputePresenter;
use crate::quality::{QualityTier, RenderScale};

#[derive(Debug)]
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub surface: wgpu::Surface<'static>,
    pub surface_window: std::sync::Arc<winit::window::Window>,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub surface_config: wgpu::SurfaceConfiguration,
    pub render_ctx: RenderContext,
    pub capabilities: PlatformCapabilities,
    pub presenter: ComputePresenter,
}

/// Negotiate optional pure-`wgpu` features supported by `adapter` without
/// failing on hardware that lacks them.
#[must_use]
pub fn optional_device_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features()
        & (wgpu::Features::SHADER_F16
            | wgpu::Features::MAPPABLE_PRIMARY_BUFFERS
            | wgpu::Features::TIMESTAMP_QUERY)
}

/// Request a device with negotiated optional features (`SHADER_F16`,
/// `MAPPABLE_PRIMARY_BUFFERS`, `TIMESTAMP_QUERY`), falling back cleanly to
/// `Features::empty()` if an adapter rejects the optional feature request.
pub async fn request_device_with_optional_features(
    adapter: &wgpu::Adapter,
    label: &str,
) -> Result<(wgpu::Device, wgpu::Queue), wgpu::RequestDeviceError> {
    let requested_features = optional_device_features(adapter);
    let descriptor = |required_features| DeviceDescriptor {
        label: Some(label),
        required_features,
        required_limits: Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::default(),
    };

    match adapter
        .request_device(&descriptor(requested_features))
        .await
    {
        Ok(pair) => Ok(pair),
        Err(_) if !requested_features.is_empty() => {
            adapter
                .request_device(&descriptor(wgpu::Features::empty()))
                .await
        }
        Err(err) => Err(err),
    }
}

impl GpuContext {
    pub async fn new(window: winit::window::Window) -> Result<Self, RenderError> {
        let instance = wgpu::Instance::new(&InstanceDescriptor {
            backends: Backends::all(),
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
        });

        let window = std::sync::Arc::new(window);
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Window(Box::new(window.clone())))
            .expect("failed to create surface");

        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .expect("no suitable adapter found");

        let capabilities = surface.get_capabilities(&adapter);
        let size = window.inner_size();
        let render_ctx =
            RenderContext::from_capabilities(size.width.max(1), size.height.max(1), &capabilities)?;

        let (device, queue) = request_device_with_optional_features(&adapter, "cosmos device")
            .await
            .expect("request_device failed");

        let detected_capabilities = PlatformCapabilities::detect(&adapter, device.features());

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST,
            format: render_ctx.surface.format,
            width: render_ctx.surface.width,
            height: render_ctx.surface.height,
            present_mode: render_ctx.surface.present_mode,
            alpha_mode: render_ctx.surface.alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let presenter = ComputePresenter::new(
            &device,
            surface_config.format,
            surface_config.width,
            surface_config.height,
        );

        Ok(Self {
            instance,
            surface,
            surface_window: window,
            adapter,
            device,
            queue,
            surface_config,
            render_ctx,
            capabilities: detected_capabilities,
            presenter,
        })
    }

    pub fn set_vsync_enabled(&mut self, vsync_enabled: bool) -> Result<(), RenderError> {
        let capabilities = self.surface.get_capabilities(&self.adapter);
        let present_mode = select_present_mode(&capabilities.present_modes, vsync_enabled)?;
        if self.surface_config.present_mode == present_mode {
            return Ok(());
        }
        self.surface_config.present_mode = present_mode;
        self.surface.configure(&self.device, &self.surface_config);
        self.render_ctx = RenderContext {
            surface: SurfaceConfig {
                width: self.surface_config.width,
                height: self.surface_config.height,
                present_mode,
                format: self.surface_config.format,
                alpha_mode: self.surface_config.alpha_mode,
            },
        };
        Ok(())
    }

    pub fn set_render_scale(&mut self, render_scale: RenderScale) {
        self.presenter
            .set_render_scale(&self.device, &self.queue, render_scale);
    }

    pub fn set_quality(&mut self, quality: QualityTier) {
        self.presenter.set_quality(quality, &self.queue);
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);
        self.presenter
            .resize(&self.device, &self.queue, width, height);
        self.render_ctx = RenderContext {
            surface: SurfaceConfig {
                width,
                height,
                present_mode: self.surface_config.present_mode,
                format: self.surface_config.format,
                alpha_mode: self.surface_config.alpha_mode,
            },
        };
    }
}
