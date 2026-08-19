// Volumetric light shafts ("god rays"). Half-res view-ray march. At each
// step we re-test sun visibility with a short shadow DDA and accumulate
// in-scattering proportional to the Henyey-Greenstein phase function. The
// composite stage reads the resulting volume buffer and adds it to HDR.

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
@group(0) @binding(3) var vol_out: texture_storage_2d<rgba16float, write>;

const VOL_STEPS: u32 = 24u;
const VOL_MAX_DISTANCE: f32 = 96.0;
const SHADOW_STEPS: u32 = 24u;
const SHADOW_DISTANCE: f32 = 64.0;
const HG_G: f32 = 0.78;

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
fn forward_dir() -> vec3<f32> {
    let cp = cos(params.camera_pitch);
    return normalize(vec3<f32>(
        sin(params.camera_yaw) * cp,
        sin(params.camera_pitch),
        -cos(params.camera_yaw) * cp,
    ));
}
fn view_ray(uv: vec2<f32>) -> vec3<f32> {
    let aspect = f32(params.width) / f32(params.height);
    let half_fov = 0.5 * radians(params.camera_fov_degrees);
    let screen = vec2<f32>(
        (uv.x * 2.0 - 1.0) * aspect * tan(half_fov),
        (1.0 - uv.y * 2.0) * tan(half_fov),
    );
    let forward = forward_dir();
    let world_up = vec3<f32>(0.0, 1.0, 0.0);
    let right = normalize(cross(forward, world_up));
    let up = normalize(cross(right, forward));
    return normalize(forward + right * screen.x + up * screen.y);
}

fn scene_chunk_count() -> u32 { return scene_words[0]; }
fn chunk_base(index: u32) -> u32 { return 1u + index * 5u; }
fn payload_base() -> u32 { return 1u + scene_chunk_count() * 5u; }

fn div_floor_32(value: i32) -> i32 {
    let q = value / 32;
    let r = value % 32;
    if (r < 0) { return q - 1; }
    return q;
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
fn initial_side(o: f32, v: i32, s: i32, d: f32) -> f32 {
    if (s > 0) { return (f32(v) + 1.0 - o) * d; }
    if (s < 0) { return (o - f32(v)) * d; }
    return 1e20;
}

fn shadow_ray(origin: vec3<f32>, dir: vec3<f32>) -> bool {
    var voxel = vec3<i32>(floor(origin));
    let step = vec3<i32>(ray_step(dir.x), ray_step(dir.y), ray_step(dir.z));
    let delta = vec3<f32>(ray_delta(dir.x), ray_delta(dir.y), ray_delta(dir.z));
    var side = vec3<f32>(
        initial_side(origin.x, voxel.x, step.x, delta.x),
        initial_side(origin.y, voxel.y, step.y, delta.y),
        initial_side(origin.z, voxel.z, step.z, delta.z),
    );
    var dist = 0.0;
    for (var i = 0u; i < SHADOW_STEPS; i += 1u) {
        if (side.x <= side.y && side.x <= side.z) {
            voxel.x += step.x; dist = side.x; side.x += delta.x;
        } else if (side.y <= side.z) {
            voxel.y += step.y; dist = side.y; side.y += delta.y;
        } else {
            voxel.z += step.z; dist = side.z; side.z += delta.z;
        }
        if (dist > SHADOW_DISTANCE) { return false; }
        if (voxel_occupied(voxel)) { return true; }
    }
    return false;
}

fn henyey_greenstein(cos_t: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = 1.0 + g2 - 2.0 * g * cos_t;
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(max(denom, 0.0001), 1.5));
}

fn hash1(p: vec2<u32>, t: u32) -> f32 {
    let h = (p.x * 374761393u) ^ (p.y * 668265263u) ^ (t * 1274126177u);
    let s = h ^ (h >> 13u);
    return f32(s & 0x00FFFFFFu) / 16777216.0;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_size = textureDimensions(vol_out);
    if (gid.x >= out_size.x || gid.y >= out_size.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let full_coord = vec2<i32>(coord.x * 2 + 1, coord.y * 2 + 1);
    let in_size = textureDimensions(pos_depth_in);
    let max_xy = vec2<i32>(i32(in_size.x) - 1, i32(in_size.y) - 1);
    let read = clamp(full_coord, vec2<i32>(0, 0), max_xy);

    let pos_depth = textureLoad(pos_depth_in, read, 0);
    var march_distance = VOL_MAX_DISTANCE;
    if (pos_depth.w > 0.0) {
        march_distance = min(pos_depth.w, VOL_MAX_DISTANCE);
    }
    if (march_distance < 0.5) {
        textureStore(vol_out, coord, vec4<f32>(0.0));
        return;
    }

    let uv = vec2<f32>(
        (f32(full_coord.x) + 0.5) / f32(in_size.x),
        (f32(full_coord.y) + 0.5) / f32(in_size.y),
    );
    let view = view_ray(uv);
    let sun = sun_dir();
    let cos_theta = clamp(dot(view, sun), -1.0, 1.0);
    let phase = henyey_greenstein(cos_theta, HG_G);

    // Day factor + sun above horizon: skip volumetrics at night.
    let day_factor = clamp(sun.y * 1.5 + 0.05, 0.0, 1.0);
    if (day_factor <= 0.05) {
        textureStore(vol_out, coord, vec4<f32>(0.0));
        return;
    }

    // Per-pixel jitter so the marching artefacts dither out instead of banding.
    let jitter = hash1(gid.xy, params.frame_index);
    let dt = march_distance / f32(VOL_STEPS);
    let origin = camera_origin();
    var accum = vec3<f32>(0.0);
    var t = (jitter - 0.5) * dt;
    if (t < 0.0) { t = 0.0; }

    let sun_color = vec3<f32>(1.85, 1.55, 1.10);
    let shadow_origin_offset = sun * 0.05;

    for (var i = 0u; i < VOL_STEPS; i += 1u) {
        t += dt;
        let p = origin + view * t;
        let in_shadow = shadow_ray(p + shadow_origin_offset, sun);
        if (!in_shadow) {
            let extinction = exp(-t * 0.018);
            accum += sun_color * phase * extinction * dt;
        }
    }
    accum *= day_factor * 0.045;
    textureStore(vol_out, coord, vec4<f32>(accum, 1.0));
}
