#![forbid(unsafe_code)]

pub mod chunk_gpu;
pub mod context;
pub mod error;
pub mod frame;
pub mod gpu;
pub mod material_gpu;
pub mod pipeline;
pub mod platform;
pub mod present;
pub mod probe;
pub mod quality;
pub mod s64;
pub mod scene;
pub mod shader;

pub use chunk_gpu::{ChunkGpu, ChunkGpuManager, ChunkUpload};
pub use context::{RenderContext, SurfaceConfig};
pub use error::RenderError;
pub use gpu::GpuContext;
pub use material_gpu::{MaterialGpu, build_material_palette};
pub use pipeline::{ComputePassScale, ComputeShaderKind};
pub use platform::{
    BufferUploadPath, DenoiserBackend, FrameInterpolationBackend, InferenceBackend,
    PlatformCapabilities, RayTracingBackend, UpscalerBackend,
};
pub use present::{
    ComputePresenter, DEFAULT_CAMERA_FOV_DEGREES, MAX_CAMERA_FOV_DEGREES, MIN_CAMERA_FOV_DEGREES,
    PresentedRgbFrame,
};
pub use probe::{InteractionProbe, ProbeReadback};
pub use quality::{DynamicResolutionController, QualityPreset, RenderScale};
pub use s64::{S64, S64Builder};
pub use scene::{
    NO_CHUNK, SCENE_HASH_SLOT_WORDS, SCENE_HEADER_WORDS, SceneSample, SceneView, pack_scene_words,
};
