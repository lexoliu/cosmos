// Types shared by every compute pass.
//
// `Params` is the one uniform block the whole graph reads, and its layout must
// stay in step with `Params` in `render/src/present.rs`.
//
// Only the struct is declared here, not the binding: most passes bind it at 0
// but the present passes bind it at 1, so each shader declares its own
// `var<uniform> params: Params`.

struct Params {
    width: u32,
    height: u32,
    preset: u32,
    frame_index: u32,
    exposure: f32,
    /// Rays cast toward the sun's disc per pixel: spec 05's quality tier.
    shadow_taps: u32,
    /// Fraction of water tiles tracing a second pair of paths per quad.
    water_pair_fraction: f32,
    /// Stride in `u32` words per row of the packed `rg16float` motion buffer.
    motion_stride_words: u32,
    camera_x: i32,
    camera_y: i32,
    camera_z: i32,
    history_valid: u32,
    camera_frac_x: f32,
    camera_frac_y: f32,
    camera_frac_z: f32,
    /// Specular reflection bounce depth: 1 on Standard, 2 on High (spec 05).
    reflection_bounces: u32,
    camera_right: vec3<f32>,
    camera_fov_degrees: f32,
    camera_forward: vec3<f32>,
    /// Frame delta time in seconds for dt-scaled pupil adaptation and particles.
    delta_time_s: f32,
    sun_dir_x: f32,
    sun_dir_y: f32,
    sun_dir_z: f32,
    /// Accumulated simulation time in seconds for Gerstner waves, clouds, twinkle.
    time_s: f32,
    /// Sub-pixel camera jitter in internal render pixels (`[-0.5, 0.5)`).
    jitter_x: f32,
    jitter_y: f32,
    prev_jitter_x: f32,
    prev_jitter_y: f32,
    /// Previous frame camera state for exact camera-relative motion vectors and
    /// temporal reprojection across translation, rotation, FOV, and DRS shifts.
    prev_camera_x: i32,
    prev_camera_y: i32,
    prev_camera_z: i32,
    prev_width: u32,
    prev_camera_frac_x: f32,
    prev_camera_frac_y: f32,
    prev_camera_frac_z: f32,
    prev_height: u32,
    prev_camera_right: vec3<f32>,
    prev_camera_fov_degrees: f32,
    prev_camera_forward: vec3<f32>,
    /// Tier-driven cloud ray-march step count (32 Standard, 64 High).
    cloud_steps: u32,
    /// Material id treated as liquid water when opacity < 0.95 (default 5).
    water_material_id: u32,
    /// Horizontal planetary wind velocity X component (m/s, 0 in vacuum).
    wind_x: f32,
    /// Horizontal planetary wind velocity Z component (m/s, 0 in vacuum).
    wind_z: f32,
    /// Normalized foliage wind sway amplitude (`0.0` in vacuum or zero wind).
    wind_strength: f32,
    /// World voxel coordinates of the targeted block for depth-occluded selection
    /// outline rendering (`SCENE_SELECTION` when active).
    target_voxel_x: i32,
    target_voxel_y: i32,
    target_voxel_z: i32,
    scene_flags: u32,
    local_up: vec3<f32>,
    wind_y: f32,
    camera_voxel_from_center: vec3<f32>,
    radial_frame: u32,
    // The direct beam and diffuse scattering scale at the camera's altitude.
    solar: vec3<f32>,
    first_liquid_layer: u32,
    sky_filter: vec3<f32>,
    surface_gravity_m_s2: f32,
    // Linear straw reflectance and mean turf shading at the horizon.
    turf: vec4<f32>,
    // Separating normal and maximum occupied L1 height from the camera voxel.
    sky_plane: vec4<f32>,
}

// Shared with the host's Params.
const SCENE_SELECTION = 1u;
const SCENE_DYNAMIC_BODIES = 2u;
const SCENE_SUBMERGED = 4u;
const SCENE_LIGHTING_HISTORY = 8u;
const SCENE_INTERLEAVED_ROWS = 16u;
const SCENE_WIDE_INTERFACE = 32u;
const SCENE_MIN_LIGHT_SAMPLES = 64u;
const SCENE_SURFACE_MAP = 128u;
const SCENE_NEAR_FIELD = 256u;
const SCENE_NO_TURF = 512u;
const SCENE_COMPACT = 1024u;

/// Dynamic `VoxelBody` motion region for body-relative motion vector emission.
/// Mirrors `BodyMotionRegion` in `render/src/drs.rs`.
struct BodyMotionRegion {
    min_world_and_id: vec4<f32>,
    max_world_and_active: vec4<f32>,
    displacement_m: vec4<f32>,
}

/// Centre-pixel pick result, read back by the client to drive block targeting.
/// Mirrors `InteractionProbe` in `render/src/probe.rs`.
struct InteractionProbe {
    hit_x: i32,
    hit_y: i32,
    hit_z: i32,
    place_x: i32,
    place_y: i32,
    place_z: i32,
    face: u32,
    material: u32,
    has_hit: u32,
    hit_offset_x: f32,
    hit_offset_y: f32,
    hit_offset_z: f32,
    body_id_low: u32,
    body_id_high: u32,
}

/// Active half-resolution sub-viewport extent for the current DRS render size.
fn half_render_size(width: u32, height: u32) -> vec2<u32> {
    return vec2<u32>(max(width / 2u, 1u), max(height / 2u, 1u));
}

/// Encode an arbitrary unit world-space normal (supporting both axis-aligned
/// static voxels and arbitrarily rotated dynamic VoxelBody faces) as IEEE-754
/// `u32` bit patterns in the `rgba32uint` G-buffer.
fn encode_normal(normal: vec3<f32>) -> vec3<u32> {
    return vec3<u32>(
        bitcast<u32>(normal.x),
        bitcast<u32>(normal.y),
        bitcast<u32>(normal.z),
    );
}

fn decode_normal(encoded: vec3<u32>) -> vec3<f32> {
    return vec3<f32>(
        bitcast<f32>(encoded.x),
        bitcast<f32>(encoded.y),
        bitcast<f32>(encoded.z),
    );
}

/// Unpack the 16-bit material id from `normal_material.w`.
fn unpack_gbuffer_material(packed: u32) -> u32 {
    return packed & 0xFFFFu;
}

/// Unpack the 1-based dynamic body slot from `normal_material.w` (`0` = static world).
fn unpack_gbuffer_body_slot(packed: u32) -> u32 {
    return packed >> 16u;
}

/// Pack a 16-bit material id and 1-based dynamic body slot (`0` = static world).
fn pack_gbuffer_material_body(material: u32, body_slot: u32) -> u32 {
    return (material & 0xFFFFu) | ((body_slot & 0xFFFFu) << 16u);
}

// Solar angular radius in radians (0.53 degrees across), shared by
// visibility, the visible disc and the path tracer's light sampler.
const SUN_DISC_ANGULAR_RADIUS: f32 = 0.00465;
