#![forbid(unsafe_code)]

pub mod chunk_gpu;
pub mod context;
pub mod error;
pub mod frame;
pub mod gpu;
pub mod pipeline;
pub mod platform;
pub mod present;
pub mod quality;
pub mod s64;
pub mod shader;

pub use chunk_gpu::{ChunkGpu, ChunkGpuManager, ChunkUpload};
pub use context::{RenderContext, SurfaceConfig};
pub use error::RenderError;
pub use gpu::GpuContext;
pub use pipeline::{
    ALL_COMPUTE_PIPELINES, ComputePassScale, ComputePipelineDesc, ComputeShaderKind,
    PHASE_FIVE_PIPELINES, PHASE_ONE_PIPELINES,
};
pub use platform::{
    BufferUploadPath, DenoiserBackend, FrameInterpolationBackend, InferenceBackend,
    PlatformCapabilities, RayTracingBackend, UpscalerBackend,
};
pub use present::{ComputePresenter, InteractionProbe, PresentedRgbFrame};
pub use quality::{DynamicResolutionController, QualityPreset, RenderScale};
pub use s64::{S64, S64Builder};
