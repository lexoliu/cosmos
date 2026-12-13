#![forbid(unsafe_code)]

pub mod arena;
pub mod chunk_gpu;
pub mod context;
pub mod dynamic_bodies;
pub mod error;
pub mod frame;
pub mod gpu;
pub mod impostor;
pub mod material_gpu;
pub mod pipeline;
pub mod platform;
pub mod present;
pub mod probe;
pub mod quality;
pub mod s64;
pub mod scene;
pub mod shader;

pub use arena::{
    ArenaError, ArenaFlushStats, DEFAULT_INITIAL_HASH_CAPACITY, DEFAULT_INITIAL_PAYLOAD_WORDS,
    DEFAULT_RING_BUFFER_BYTES, DirtyWordRange, GPU_VOXEL_BUDGET_BYTES, GpuSceneArena,
    L0_MAX_DISTANCE_M, L1_MAX_DISTANCE_M, L2_MAX_DISTANCE_M, LodBandConfig, LodCounts, SceneArena,
};
pub use chunk_gpu::{ChunkGpu, ChunkGpuManager, ChunkUpload};
pub use context::{RenderContext, SurfaceConfig};
pub use dynamic_bodies::{
    BVH_NODE_EMPTY, BVH_NODE_INTERIOR, BVH_NODE_LEAF, DEFAULT_DYNAMIC_S64_BUDGET_BYTES,
    DEFAULT_DYNAMIC_S64_WORDS, DYNAMIC_BODY_DEFAULT_FLAGS, DYNAMIC_BODY_FLAG_ACTIVE,
    DYNAMIC_BODY_FLAG_CAST_SHADOWS, DYNAMIC_BODY_FLAG_MULTI_CHUNK,
    DYNAMIC_BODY_FLAG_RECEIVE_SHADOWS, DynamicBodyError, DynamicBodyFlushStats, DynamicBodyGpu,
    DynamicBodyScene, DynamicBodySceneView, DynamicBodyTransform, DynamicBvhNodeGpu, DynamicRayHit,
    GpuDynamicBodyManager, MAX_DYNAMIC_BODIES, quat_conj, quat_from_axis_angle, quat_normalize,
    quat_rotate, rotated_world_aabb,
};
pub use error::RenderError;
pub use gpu::{GpuContext, optional_device_features, request_device_with_optional_features};
pub use impostor::{PlanetImpostorDesc, PlanetImpostorGpu};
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
pub use s64::{
    ChunkRebuildInput, ChunkRebuildResult, L1_DIRTY_ALL, L1_DIRTY_EMPTY, L1DirtyMask,
    PartialRebuildStats, S64, S64Builder, S64Lod, l1_dirty_count, l1_leaf_index, l1_mark_dirty,
    l1_root_index, rebuild_chunks_parallel,
};
pub use scene::{
    NO_CHUNK, SCENE_HASH_SLOT_WORDS, SCENE_HEADER_WORDS, SceneSample, SceneView, pack_scene_words,
};
