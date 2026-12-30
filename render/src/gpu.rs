//! `wgpu` instance, adapter, device, and optional capability negotiation.

use wgpu::{
    Backends, DeviceDescriptor, InstanceDescriptor, Limits, PowerPreference, RequestAdapterOptions,
};

use crate::context::{RenderContext, SurfaceConfig, select_present_mode};
use crate::error::RenderError;
use crate::platform::PlatformCapabilities;
use crate::present::ComputePresenter;
use crate::quality::{QualityTier, RenderScale};

// wgpu 27 reports storage capability on Metal surfaces, but acquired
// views lack the storage-write format feature. The HUD loads the copy.
pub(crate) const WINDOW_USAGE: wgpu::TextureUsages =
    wgpu::TextureUsages::RENDER_ATTACHMENT.union(wgpu::TextureUsages::COPY_DST);

/// Live GPU instance, window surface, device, queue, and compute presenter.
#[derive(Debug)]
pub struct GpuContext {
    /// Active `wgpu` instance.
    pub instance: wgpu::Instance,
    /// Window presentation surface.
    pub surface: wgpu::Surface<'static>,
    /// Backing `winit` window kept alive for the surface lifetime.
    pub surface_window: std::sync::Arc<winit::window::Window>,
    /// Selected graphics adapter.
    pub adapter: wgpu::Adapter,
    /// Logical GPU device.
    pub device: wgpu::Device,
    /// Primary GPU command queue.
    pub queue: wgpu::Queue,
    /// Current swapchain surface configuration.
    pub surface_config: wgpu::SurfaceConfiguration,
    /// Negotiated surface context.
    pub render_ctx: RenderContext,
    /// Detected hardware and upload capabilities.
    pub capabilities: PlatformCapabilities,
    /// Compute-graph presenter and persistent scene arena.
    pub presenter: ComputePresenter,
    vsync_enabled: Option<bool>,
}

/// Negotiate optional pure-`wgpu` features supported by `adapter` without
/// failing on hardware that lacks them.
///
/// `MAPPABLE_PRIMARY_BUFFERS` is requested strictly on integrated/UMA adapters
/// (e.g. Apple Silicon) so discrete GPUs keep large storage buffers such as the
/// S64 scene arena in device-local VRAM instead of host-visible `PCIe` memory.
#[must_use]
pub fn optional_device_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    let mut desired = wgpu::Features::SHADER_F16 | wgpu::Features::TIMESTAMP_QUERY;
    let info = adapter.get_info();
    // Metal can allocate a single contiguous range for all active
    // lanes of a SIMD group in the crystal queues.
    if info.backend == wgpu::Backend::Metal {
        desired |= wgpu::Features::SUBGROUP;
    }
    if info.device_type == wgpu::DeviceType::IntegratedGpu {
        desired |= wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
    }
    adapter.features() & desired
}

/// Request a device with negotiated optional features, falling back cleanly
/// to `Features::empty()` if an adapter rejects them.
///
/// See [`optional_device_features`] for the features requested on each adapter.
///
/// # Errors
///
/// Returns [`wgpu::RequestDeviceError`] if the adapter fails to create even a
/// baseline device with `Features::empty()`.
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
    /// Initialise a [`GpuContext`] and configure the presentation surface for `window`.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError`] if surface capability negotiation fails.
    ///
    /// # Panics
    ///
    /// Panics if surface creation, adapter selection, or device creation fails.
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

        let mut detected_capabilities = PlatformCapabilities::detect(&adapter, device.features());

        let surface_config = wgpu::SurfaceConfiguration {
            usage: WINDOW_USAGE,
            format: render_ctx.surface.format,
            width: render_ctx.surface.width,
            height: render_ctx.surface.height,
            present_mode: render_ctx.surface.present_mode,
            alpha_mode: render_ctx.surface.alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let presenter = ComputePresenter::with_upscaler(
            &device,
            surface_config.format,
            surface_config.width,
            surface_config.height,
            detected_capabilities.upscaler,
        );
        detected_capabilities.upscaler = presenter.upscaler_backend();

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
            vsync_enabled: None,
        })
    }

    /// Reconfigure swapchain presentation mode for `vsync_enabled`.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::NoPresentModes`] if the surface reports no present modes.
    pub fn set_vsync_enabled(&mut self, vsync_enabled: bool) -> Result<(), RenderError> {
        if self.vsync_enabled == Some(vsync_enabled) {
            return Ok(());
        }
        let capabilities = self.surface.get_capabilities(&self.adapter);
        let present_mode = select_present_mode(&capabilities.present_modes, vsync_enabled)?;
        self.vsync_enabled = Some(vsync_enabled);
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

    /// Update the internal render scale used by the compute presenter.
    pub fn set_render_scale(&mut self, render_scale: RenderScale) {
        self.presenter.set_render_scale(&self.device, render_scale);
    }

    /// Update the sampling quality tier used by the compute presenter.
    pub const fn set_quality(&mut self, quality: QualityTier) {
        self.presenter.set_quality(quality);
    }

    /// Reconfigure the surface and presenter for a new window extent.
    pub fn resize(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);
        self.presenter.resize(&self.device, width, height);
        self.capabilities.upscaler = self.presenter.upscaler_backend();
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
