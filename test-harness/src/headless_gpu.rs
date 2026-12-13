use anyhow::Context;

/// Headless wgpu instance, adapter, device, and queue bundle for tests.
#[derive(Debug)]
pub struct HeadlessGpu {
    /// Active wgpu instance.
    pub instance: wgpu::Instance,
    /// Selected GPU adapter.
    pub adapter: wgpu::Adapter,
    /// Logical GPU device.
    pub device: wgpu::Device,
    /// Command submission queue.
    pub queue: wgpu::Queue,
}

impl HeadlessGpu {
    /// Initializes a headless high-performance wgpu device without a surface.
    ///
    /// # Errors
    ///
    /// Returns an error if no suitable adapter is found or device creation fails.
    pub async fn new() -> anyhow::Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .context("no suitable adapter found")?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("cosmos headless device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::default(),
            })
            .await
            .context("request_device failed")?;

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
        })
    }
}
