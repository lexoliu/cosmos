//! Compute-driven 3D voxel renderer for Cosmos.
//!
//! Provides the Sparse 64-Tree (S64) hierarchy, persistent GPU scene arena,
//! and compute-only HDR/sRGB surface presentation pipeline.

#![forbid(unsafe_code)]

pub mod arena;
pub mod chunk_gpu;
pub mod context;
pub mod drs;
pub mod error;
pub mod frame;
pub mod gpu;
pub mod impostor;
pub mod kulla_conty;
pub mod material_gpu;
pub mod pipeline;
pub mod platform;
pub mod present;
pub mod probe;
pub mod quality;
pub mod reference;
pub mod restir;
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
pub use chunk_gpu::{ChunkGpu, ChunkGpuManager, ChunkUpload};
pub use context::{RenderContext, SurfaceConfig};
pub use drs::{
    BodyMotionRegion, DrsFrameControl, FrameTimestampSpan, GpuFrameTimer, TimingSource,
    halton_base, halton_jitter, jitter_phase_count, sharpen_for_scale,
};
pub use error::RenderError;
pub use gpu::{GpuContext, optional_device_features, request_device_with_optional_features};
pub use impostor::{PlanetImpostorDesc, PlanetImpostorGpu};
pub use kulla_conty::{
    KULLA_CONTY_LUT_SIZE, KULLA_CONTY_SAMPLES, KullaContyLut, KullaContyLutData,
};
pub use material_gpu::{MaterialGpu, build_material_palette};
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
pub use reference::{
    DEFAULT_REFERENCE_MAX_BOUNCES, DEFAULT_REFERENCE_SPP, DEFAULT_WARMUP_FRAMES, LinearHdrImage,
    LinearHdrMetrics, LinearHdrTolerance, ReferenceCamera, ReferenceConfig, ReferenceRenderer,
    ReferenceSceneBuffers, ReferenceSceneData, SnapshotTest, SnapshotVerdict, agx_tonemap_rgb,
    compare_linear_hdr, encode_diff_heatmap_png, encode_rgb8_png, luminance,
};
pub use restir::{
    DEFAULT_DI_INITIAL_CANDIDATES, DEFAULT_DI_MAX_TEMPORAL_M, DEFAULT_GI_MAX_TEMPORAL_M,
    DiReservoirGpu, EmissiveLightGpu, FACE_ALL, FACE_NEG_X, FACE_NEG_Y, FACE_NEG_Z, FACE_POS_X,
    FACE_POS_Y, FACE_POS_Z, GiReservoirGpu, GpuLightTable, LightTableHeader,
    MAX_GPU_EMISSIVE_LIGHTS, RawEmissiveVoxel, RestirParams, SUN_ANGULAR_RADIUS_RAD, SUN_RADIANCE,
    build_alias_table, extract_chunk_emissives, extract_scene_words_emissives,
    is_emissive_material, sample_alias_table, sun_strength_for_dir,
};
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
