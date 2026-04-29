// Single-bounce diffuse global illumination at half resolution. For every
// surface pixel we cosine-sample the hemisphere around the shaded normal,
// fire one short DDA ray, and write the resulting irradiance contribution
// into gi_buffer. The shade pass mixes it into the indirect term.
//
// Noise budget: one sample per half-res pixel, no temporal or spatial
// reuse. The intent is to break the "shadows are pitch black" look — not
// to deliver clean ReSTIR-quality GI. We accept temporal jitter for now.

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
@group(0) @binding(3) var normal_material_in: texture_2d<u32>;
@group(0) @binding(4) var gi_out: texture_storage_2d<rgba16float, write>;

const GI_MAX_DISTANCE: f32 = 32.0;
const GI_MAX_STEPS: u32 = 48u;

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

fn decode_normal(encoded: vec3<u32>) -> vec3<f32> {
    return vec3<f32>(
        f32(i32(encoded.x) - 1),
        f32(i32(encoded.y) - 1),
        f32(i32(encoded.z) - 1),
    );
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

struct Hit {
    hit: bool,
    pos: vec3<i32>,
    normal: vec3<i32>,
    distance: f32,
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

fn trace(origin: vec3<f32>, dir: vec3<f32>) -> Hit {
    var voxel = vec3<i32>(floor(origin));
    let step = vec3<i32>(ray_step(dir.x), ray_step(dir.y), ray_step(dir.z));
    let delta = vec3<f32>(ray_delta(dir.x), ray_delta(dir.y), ray_delta(dir.z));
    var side = vec3<f32>(
        initial_side(origin.x, voxel.x, step.x, delta.x),
        initial_side(origin.y, voxel.y, step.y, delta.y),
        initial_side(origin.z, voxel.z, step.z, delta.z),
    );
    var normal = vec3<i32>(0, 0, 0);
    var distance = 0.0;
    for (var i = 0u; i < GI_MAX_STEPS; i += 1u) {
        if (side.x <= side.y && side.x <= side.z) {
            voxel.x += step.x; distance = side.x; side.x += delta.x;
            normal = vec3<i32>(-step.x, 0, 0);
        } else if (side.y <= side.z) {
            voxel.y += step.y; distance = side.y; side.y += delta.y;
            normal = vec3<i32>(0, -step.y, 0);
        } else {
            voxel.z += step.z; distance = side.z; side.z += delta.z;
            normal = vec3<i32>(0, 0, -step.z);
        }
        if (distance > GI_MAX_DISTANCE) { break; }
        if (voxel_occupied(voxel)) {
            return Hit(true, voxel, normal, distance);
        }
    }
    return Hit(false, vec3<i32>(0), vec3<i32>(0), 0.0);
}

fn hash3(p: vec3<u32>) -> vec3<f32> {
    let h = p.xyz ^ (p.yzx >> vec3<u32>(13u, 17u, 5u));
    let s = h * vec3<u32>(0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
    return vec3<f32>(s & vec3<u32>(0x00FFFFFFu)) / 16777216.0;
}

// Cosine-weighted hemisphere sample around `n`. Returns world-space dir.
fn sample_cosine_hemisphere(n: vec3<f32>, seed: vec2<f32>) -> vec3<f32> {
    let u1 = clamp(seed.x, 0.0001, 0.9999);
    let u2 = clamp(seed.y, 0.0001, 0.9999);
    let r = sqrt(u1);
    let phi = 6.28318530718 * u2;
    let local = vec3<f32>(r * cos(phi), r * sin(phi), sqrt(1.0 - u1));
    // Tangent-space basis from arbitrary n.
    let helper = select(
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(1.0, 0.0, 0.0),
        abs(n.y) > 0.95,
    );
    let t = normalize(cross(helper, n));
    let b = cross(n, t);
    return normalize(t * local.x + b * local.y + n * local.z);
}

// Cheap analytical sky in the same shape as atmosphere.wgsl. Kept inline
// because GI samples it many times per frame and a separate texture lookup
// per ray would be expensive.
fn sky_radiance(view_dir: vec3<f32>) -> vec3<f32> {
    let sun = sun_dir();
    let height = clamp(view_dir.y * 0.5 + 0.5, 0.0, 1.0);
    let horizon = vec3<f32>(0.85, 0.88, 0.92);
    let zenith = vec3<f32>(0.42, 0.62, 0.95);
    let cos_theta = clamp(dot(view_dir, sun), -1.0, 1.0);
    var color = mix(horizon, zenith, smoothstep(0.05, 0.85, height));
    color += vec3<f32>(0.0058, 0.0135, 0.0331)
        * (3.0 / 50.27) * (1.0 + cos_theta * cos_theta) * 12.0;
    if (view_dir.y < 0.0) {
        let depth = clamp(-view_dir.y, 0.0, 1.0);
        color = mix(color, vec3<f32>(0.10, 0.11, 0.13), depth * 0.85);
    }
    let day_factor = clamp(sun.y * 1.5 + 0.15, 0.04, 1.0);
    color = mix(vec3<f32>(0.012, 0.018, 0.04), color * day_factor, day_factor);
    return max(color, vec3<f32>(0.0));
}

fn material_albedo(material: u32) -> vec3<f32> {
    if (material == 1u) { return vec3<f32>(0.24, 0.46, 0.20); }
    if (material == 2u) { return vec3<f32>(0.64, 0.54, 0.36); }
    return vec3<f32>(0.40, 0.41, 0.44);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_size = textureDimensions(gi_out);
    if (gid.x >= out_size.x || gid.y >= out_size.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    // Half-res: each GI pixel covers 2x2 of the full-res G-buffer; sample
    // the centre of that quad.
    let full_coord = vec2<i32>(coord.x * 2 + 1, coord.y * 2 + 1);
    let in_size = textureDimensions(pos_depth_in);
    let max_xy = vec2<i32>(i32(in_size.x) - 1, i32(in_size.y) - 1);
    let read_coord = clamp(full_coord, vec2<i32>(0, 0), max_xy);

    let pos_depth = textureLoad(pos_depth_in, read_coord, 0);
    if (pos_depth.w <= 0.0) {
        textureStore(gi_out, coord, vec4<f32>(0.0));
        return;
    }
    let normal_material = textureLoad(normal_material_in, read_coord, 0);
    let normal = normalize(decode_normal(vec3<u32>(
        normal_material.x,
        normal_material.y,
        normal_material.z,
    )));
    let world = camera_origin() + pos_depth.xyz;
    let frame_seed = params.frame_index;
    let h = hash3(vec3<u32>(gid.x ^ frame_seed, gid.y ^ (frame_seed >> 1u), frame_seed));
    let dir = sample_cosine_hemisphere(normal, h.xy);

    // Offset slightly along the normal to avoid self-intersection.
    let origin = world + normal * 0.05;
    let hit = trace(origin, dir);
    var contribution: vec3<f32>;
    if (hit.hit) {
        let hit_world = vec3<f32>(
            f32(hit.pos.x) + 0.5,
            f32(hit.pos.y) + 0.5,
            f32(hit.pos.z) + 0.5,
        );
        var material: u32 = 3u;
        if (hit.pos.y >= 64) { material = 1u; }
        else if (hit.pos.y >= -8) { material = 2u; }
        // Cheap indirect: assume hit point sees half the sky on average.
        let hit_indirect = sky_radiance(vec3<f32>(0.0, 1.0, 0.0)) * 0.4;
        contribution = material_albedo(material) * hit_indirect;
    } else {
        contribution = sky_radiance(dir);
    }
    textureStore(gi_out, coord, vec4<f32>(contribution, 1.0));
}
