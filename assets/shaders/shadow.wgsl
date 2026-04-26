// Shadow ray. Reads the G-buffer position, walks DDA from the hit point
// toward the sun, writes 0.0 (occluded) / 1.0 (lit) to the shadow mask.

struct Params {
    width: u32,
    height: u32,
    preset: u32,
    frame_index: u32,
    overlay_value: u32,
    overlay_max: u32,
    exposure: f32,
    _pad0: f32,
    camera_x: i32,
    camera_y: i32,
    camera_z: i32,
    _pad1: u32,
    camera_yaw: f32,
    camera_pitch: f32,
    camera_fov_degrees: f32,
    _pad2: u32,
    sun_dir_x: f32,
    sun_dir_y: f32,
    sun_dir_z: f32,
    _pad3: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> scene_words: array<u32>;
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var shadow_out: texture_storage_2d<r32float, write>;

const SHADOW_MAX_DISTANCE: f32 = 96.0;
const SHADOW_MAX_STEPS: u32 = 192u;

fn camera_origin() -> vec3<f32> {
    return vec3<f32>(
        f32(params.camera_x) + 0.5,
        f32(params.camera_y) + 1.62,
        f32(params.camera_z) + 0.5,
    );
}

fn sun_dir() -> vec3<f32> {
    return normalize(vec3<f32>(params.sun_dir_x, params.sun_dir_y, params.sun_dir_z));
}

fn scene_chunk_count() -> u32 { return scene_words[0]; }
fn chunk_base(index: u32) -> u32 { return 1u + index * 5u; }
fn payload_base() -> u32 { return 1u + scene_chunk_count() * 5u; }

fn div_floor_32(value: i32) -> i32 {
    let quotient = value / 32;
    let remainder = value % 32;
    if (remainder < 0) { return quotient - 1; }
    return quotient;
}
fn mod_floor_32(value: i32) -> u32 {
    return u32(value - div_floor_32(value) * 32);
}

fn chunk_payload(coord: vec3<i32>) -> vec2<u32> {
    let chunk_count = scene_chunk_count();
    for (var index = 0u; index < chunk_count; index += 1u) {
        let base = chunk_base(index);
        if (i32(scene_words[base + 0u]) == coord.x
            && i32(scene_words[base + 1u]) == coord.y
            && i32(scene_words[base + 2u]) == coord.z)
        {
            return vec2<u32>(scene_words[base + 3u], scene_words[base + 4u]);
        }
    }
    return vec2<u32>(0u, 0u);
}

fn voxel_occupied(world: vec3<i32>) -> bool {
    let chunk = vec3<i32>(div_floor_32(world.x), div_floor_32(world.y), div_floor_32(world.z));
    let payload = chunk_payload(chunk);
    let offset_words = payload.x;
    let word_count = payload.y;
    if (word_count == 0u) { return false; }
    let local_x = mod_floor_32(world.x);
    let local_y = mod_floor_32(world.y);
    let local_z = mod_floor_32(world.z);
    let voxel_index = local_x + local_y * 32u + local_z * 1024u;
    let pair_index = offset_words + (voxel_index / 64u) * 2u;
    let bit = voxel_index % 64u;
    if (pair_index + 1u >= offset_words + word_count) { return false; }
    let lo = scene_words[payload_base() + pair_index];
    let hi = scene_words[payload_base() + pair_index + 1u];
    if (bit < 32u) { return (lo & (1u << bit)) != 0u; }
    return (hi & (1u << (bit - 32u))) != 0u;
}

fn ray_step(c: f32) -> i32 {
    if (c > 0.0001) { return 1; }
    if (c < -0.0001) { return -1; }
    return 0;
}
fn ray_delta(c: f32) -> f32 {
    if (abs(c) < 0.0001) { return 1e20; }
    return abs(1.0 / c);
}
fn initial_side(origin: f32, voxel: i32, step: i32, delta: f32) -> f32 {
    if (step > 0) { return (f32(voxel) + 1.0 - origin) * delta; }
    if (step < 0) { return (origin - f32(voxel)) * delta; }
    return 1e20;
}

// Returns true if any voxel is hit between `origin` and `max_distance`.
fn shadow_ray(origin: vec3<f32>, dir: vec3<f32>) -> bool {
    var voxel = vec3<i32>(floor(origin));
    let step = vec3<i32>(ray_step(dir.x), ray_step(dir.y), ray_step(dir.z));
    let delta = vec3<f32>(ray_delta(dir.x), ray_delta(dir.y), ray_delta(dir.z));
    var side = vec3<f32>(
        initial_side(origin.x, voxel.x, step.x, delta.x),
        initial_side(origin.y, voxel.y, step.y, delta.y),
        initial_side(origin.z, voxel.z, step.z, delta.z),
    );
    var distance = 0.0;
    for (var i = 0u; i < SHADOW_MAX_STEPS; i += 1u) {
        if (side.x <= side.y && side.x <= side.z) {
            voxel.x += step.x; distance = side.x; side.x += delta.x;
        } else if (side.y <= side.z) {
            voxel.y += step.y; distance = side.y; side.y += delta.y;
        } else {
            voxel.z += step.z; distance = side.z; side.z += delta.z;
        }
        if (distance > SHADOW_MAX_DISTANCE) { return false; }
        if (voxel_occupied(voxel)) { return true; }
    }
    return false;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    if (pos_depth.w <= 0.0) {
        textureStore(shadow_out, coord, vec4<f32>(1.0, 0.0, 0.0, 0.0));
        return;
    }
    let world_pos = camera_origin() + pos_depth.xyz;
    // Offset slightly along the sun direction so we don't self-intersect the
    // hit voxel itself.
    let dir = sun_dir();
    let origin = world_pos + dir * 0.05;
    let occluded = shadow_ray(origin, dir);
    let lit = select(1.0, 0.0, occluded);
    textureStore(shadow_out, coord, vec4<f32>(lit, 0.0, 0.0, 0.0));
}
