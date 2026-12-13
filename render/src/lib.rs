#![forbid(unsafe_code)]

pub mod arena;
pub mod atmosphere;
pub mod chunk_gpu;
pub mod context;
pub mod drs;
pub mod error;
pub mod frame;
pub mod gpu;
pub mod impostor;
pub mod material_gpu;
pub mod particles;
pub mod pipeline;
pub mod platform;
pub mod present;
pub mod probe;
pub mod quality;
pub mod s64;
pub mod scene;
pub mod shader;
pub mod stbn;
pub mod upscale;

pub use arena::{
    ArenaError, ArenaFlushStats, DEFAULT_INITIAL_HASH_CAPACITY, DEFAULT_INITIAL_PAYLOAD_WORDS,
    DEFAULT_RING_BUFFER_BYTES, DirtyWordRange, GPU_VOXEL_BUDGET_BYTES, GpuSceneArena,
    L0_MAX_DISTANCE_M, L1_MAX_DISTANCE_M, L2_MAX_DISTANCE_M, LodBandConfig, LodCounts, SceneArena,
};
pub use atmosphere::{
    AtmosphereComposition, AtmosphereGpu, AtmosphereSystem, CLOUD_BASE_NOISE_SIZE,
    CLOUD_DETAIL_NOISE_SIZE, DEFAULT_STARFIELD_SEED, DEFAULT_WEATHER_MAP_SIZE,
    EARTH_RAYLEIGH_BETA_M1, EARTH_SURFACE_PRESSURE_PA, FROXEL_DEPTH, FROXEL_HEIGHT, FROXEL_WIDTH,
    MULTISCATTER_LUT_SIZE, PlanetAtmosphereConfig, STARFIELD_FACE_SIZE, TRANSMITTANCE_LUT_HEIGHT,
    TRANSMITTANCE_LUT_WIDTH, WeatherTexel,
};
pub use chunk_gpu::{ChunkGpu, ChunkGpuManager, ChunkUpload};
pub use context::{RenderContext, SurfaceConfig};
pub use drs::{
    BodyMotionRegion, DrsFrameControl, FrameTimestampSpan, GpuFrameTimer, TimingSource,
    halton_base, halton_jitter, jitter_phase_count, sharpen_for_scale,
};
pub use error::RenderError;
pub use gpu::{GpuContext, optional_device_features, request_device_with_optional_features};
pub use impostor::{PlanetImpostorDesc, PlanetImpostorGpu};
pub use material_gpu::{MaterialGpu, build_material_palette};
pub use particles::{
    MAX_EMITTER_COMMANDS, MAX_PARTICLES, MAX_PARTICLES_PER_TILE, PARTICLE_TILE_SIZE,
    ParticleEmitterRequest, ParticleEmitterType, ParticleGpu, ParticleSystem,
};
pub use pipeline::{ComputePassScale, ComputeShaderKind};
pub use platform::{
    BufferUploadPath, DenoiserBackend, FrameInterpolationBackend, InferenceBackend,
    PlatformCapabilities, RayTracingBackend, UpscalerBackend,
};
pub use present::{
    ComputePresenter, DEFAULT_CAMERA_FOV_DEGREES, MAX_CAMERA_FOV_DEGREES, MIN_CAMERA_FOV_DEGREES,
    PresentedHdrFrame, PresentedRgbFrame, PresentedSurfaceBytes,
};
pub use probe::{InteractionProbe, ProbeReadback};
pub use quality::{DynamicResolutionController, QualityTier, RenderScale};
pub use s64::{
    ChunkRebuildInput, ChunkRebuildResult, L1_DIRTY_ALL, L1_DIRTY_EMPTY, L1DirtyMask,
    PartialRebuildStats, S64, S64Builder, S64Lod, l1_dirty_count, l1_leaf_index, l1_mark_dirty,
    l1_root_index, rebuild_chunks_parallel,
};
pub use scene::{
    NO_CHUNK, SCENE_HASH_SLOT_WORDS, SCENE_HEADER_WORDS, SceneSample, SceneView, pack_scene_words,
};
pub use stbn::{
    STBN_BYTE_LEN, STBN_CHANNELS, STBN_DEPTH, STBN_HEIGHT, STBN_TEXEL_COUNT, STBN_WIDTH,
    StbnTexture, StbnVolume,
};
pub use upscale::{ComputeTAAU, TemporalUpscaleInputs, TemporalUpscaler};
