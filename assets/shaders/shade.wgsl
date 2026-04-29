// Direct lighting pass. Reads the G-buffer plus shadow mask, applies a
// material palette + simple Lambert + voxel-corner AO, writes HDR colour
// to hdr_a.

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
@group(0) @binding(4) var shadow_in: texture_2d<f32>;
@group(0) @binding(5) var gi_in: texture_2d<f32>;
@group(0) @binding(6) var reflect_in: texture_2d<f32>;
@group(0) @binding(7) var hdr_out: texture_storage_2d<rgba16float, write>;

const SUN_RADIANCE: vec3<f32> = vec3<f32>(2.7, 2.45, 2.05);
const SKY_RADIANCE: vec3<f32> = vec3<f32>(0.32, 0.42, 0.6);
const GROUND_RADIANCE: vec3<f32> = vec3<f32>(0.12, 0.10, 0.08);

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
    let quotient = value / 32;
    let remainder = value % 32;
    if (remainder < 0) { return quotient - 1; }
    return quotient;
}
fn mod_floor_32(value: i32) -> u32 { return u32(value - div_floor_32(value) * 32); }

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

// Simple voxel ambient occlusion: count occupied neighbours along the two
// axes of the hit face. More occupied neighbours -> darker corner.
fn voxel_ao(hit_voxel: vec3<i32>, normal: vec3<f32>) -> f32 {
    let face_axis = vec3<i32>(
        i32(round(normal.x)),
        i32(round(normal.y)),
        i32(round(normal.z)),
    );
    var tangent_a = vec3<i32>(0, 0, 0);
    var tangent_b = vec3<i32>(0, 0, 0);
    if (face_axis.y != 0) {
        tangent_a = vec3<i32>(1, 0, 0);
        tangent_b = vec3<i32>(0, 0, 1);
    } else if (face_axis.x != 0) {
        tangent_a = vec3<i32>(0, 1, 0);
        tangent_b = vec3<i32>(0, 0, 1);
    } else {
        tangent_a = vec3<i32>(1, 0, 0);
        tangent_b = vec3<i32>(0, 1, 0);
    }
    let neighbour_root = hit_voxel + face_axis;
    var occupied: i32 = 0;
    if (voxel_occupied(neighbour_root + tangent_a)) { occupied += 1; }
    if (voxel_occupied(neighbour_root - tangent_a)) { occupied += 1; }
    if (voxel_occupied(neighbour_root + tangent_b)) { occupied += 1; }
    if (voxel_occupied(neighbour_root - tangent_b)) { occupied += 1; }
    if (voxel_occupied(neighbour_root + tangent_a + tangent_b)) { occupied += 1; }
    if (voxel_occupied(neighbour_root + tangent_a - tangent_b)) { occupied += 1; }
    if (voxel_occupied(neighbour_root - tangent_a + tangent_b)) { occupied += 1; }
    if (voxel_occupied(neighbour_root - tangent_a - tangent_b)) { occupied += 1; }
    return mix(1.0, 0.55, f32(occupied) / 8.0);
}

fn hash2(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453);
}

fn value_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash2(i);
    let b = hash2(i + vec2<f32>(1.0, 0.0));
    let c = hash2(i + vec2<f32>(0.0, 1.0));
    let d = hash2(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 2.0 - 1.0;
}

fn surface_uv(world_pos: vec3<f32>, normal: vec3<f32>) -> vec2<f32> {
    let abs_n = abs(normal);
    if (abs_n.y >= abs_n.x && abs_n.y >= abs_n.z) {
        return world_pos.xz;
    }
    if (abs_n.x >= abs_n.z) {
        return world_pos.zy;
    }
    return world_pos.xy;
}

fn surface_detail(uv: vec2<f32>) -> f32 {
    // Two octaves of value noise gives the eye something to focus on without
    // being so busy it competes with the voxel silhouettes.
    let high = value_noise_2d(uv * 12.0);
    let mid = value_noise_2d(uv * 3.5);
    return high * 0.30 + mid * 0.70;
}

fn material_albedo(material: u32, world_pos: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let voxel = floor(world_pos);
    let voxel_hash = fract(
        sin(dot(voxel, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453,
    );
    let voxel_tint = mix(0.92, 1.06, voxel_hash);

    let uv = surface_uv(world_pos, normal);
    let detail = surface_detail(uv);

    var amplitude = 0.30;
    var base: vec3<f32>;
    if (material == 1u) {
        // Grass / canopy: green palette with stronger surface variation.
        amplitude = 0.36;
        base = mix(
            vec3<f32>(0.16, 0.36, 0.16),
            vec3<f32>(0.30, 0.55, 0.20),
            voxel_hash,
        );
    } else if (material == 2u) {
        // Sand / soil: warmer palette with mild noise; sand is fairly uniform.
        amplitude = 0.18;
        base = mix(
            vec3<f32>(0.55, 0.45, 0.30),
            vec3<f32>(0.74, 0.62, 0.43),
            voxel_hash,
        );
    } else {
        // Stone / underground: cool grey, strong surface noise (cracks, grain).
        amplitude = 0.42;
        base = mix(
            vec3<f32>(0.30, 0.31, 0.34),
            vec3<f32>(0.48, 0.49, 0.52),
            voxel_hash,
        );
    }
    let modulation = clamp(1.0 + detail * amplitude, 0.55, 1.45);
    return base * voxel_tint * modulation;
}

fn perturbed_normal(geometric: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    // Tiny normal perturbation using analytical gradient of the same noise.
    let uv = surface_uv(world_pos, geometric);
    let h = 0.04;
    let dx = (value_noise_2d(uv + vec2<f32>(h, 0.0))
        - value_noise_2d(uv - vec2<f32>(h, 0.0))) / (2.0 * h);
    let dy = (value_noise_2d(uv + vec2<f32>(0.0, h))
        - value_noise_2d(uv - vec2<f32>(0.0, h))) / (2.0 * h);
    var tangent = vec3<f32>(0.0, 0.0, 0.0);
    var bitangent = vec3<f32>(0.0, 0.0, 0.0);
    let abs_n = abs(geometric);
    if (abs_n.y >= abs_n.x && abs_n.y >= abs_n.z) {
        tangent = vec3<f32>(1.0, 0.0, 0.0);
        bitangent = vec3<f32>(0.0, 0.0, 1.0);
    } else if (abs_n.x >= abs_n.z) {
        tangent = vec3<f32>(0.0, 0.0, 1.0);
        bitangent = vec3<f32>(0.0, 1.0, 0.0);
    } else {
        tangent = vec3<f32>(1.0, 0.0, 0.0);
        bitangent = vec3<f32>(0.0, 1.0, 0.0);
    }
    let amplitude = 0.18;
    let perturbed = geometric + tangent * (-dx * amplitude) + bitangent * (-dy * amplitude);
    return normalize(perturbed);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    if (pos_depth.w <= 0.0) {
        // Sky pixel — leave transparent so the atmosphere pass can fill it in.
        textureStore(hdr_out, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }
    let normal_material = textureLoad(normal_material_in, coord, 0);
    let geometric = decode_normal(vec3<u32>(normal_material.x, normal_material.y, normal_material.z));
    let material = normal_material.w;
    let world_pos = camera_origin() + pos_depth.xyz;
    let voxel_pos = vec3<i32>(floor(world_pos - geometric * 0.5));

    let n = perturbed_normal(normalize(geometric), world_pos);
    let albedo = material_albedo(material, world_pos, normalize(geometric));
    let l = sun_dir();
    let n_dot_l = max(dot(n, l), 0.0);
    let lit = textureLoad(shadow_in, coord, 0).r;
    // Day/night: warm sun above horizon, no direct contribution at night.
    let sun_strength = clamp(l.y * 1.4 + 0.05, 0.0, 1.0);

    // Hemisphere ambient: top of normal sees more sky, bottom sees ground bounce.
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let sky_blend = clamp(0.5 + 0.5 * dot(n, up), 0.0, 1.0);
    let hemisphere = mix(GROUND_RADIANCE, SKY_RADIANCE, sky_blend);
    let ao = voxel_ao(voxel_pos, n);

    let direct = albedo * SUN_RADIANCE * sun_strength * n_dot_l * lit;
    // Hemisphere ambient also dims (and shifts toward moonlight) at night.
    let night_ambient_tint = vec3<f32>(0.05, 0.06, 0.10);
    let ambient_intensity = mix(0.18, 1.0, sun_strength);
    let ambient_tint = mix(night_ambient_tint, vec3<f32>(1.0), sun_strength);
    let indirect = albedo * hemisphere * ao * ambient_intensity * ambient_tint;

    // Single-bounce GI sample (half-res). 4-tap upsample so the per-pixel
    // noise blends across full-res neighbours.
    let gi_size = textureDimensions(gi_in);
    let gi_max = vec2<i32>(i32(gi_size.x) - 1, i32(gi_size.y) - 1);
    let gi_coord = vec2<i32>(min(coord.x / 2, gi_max.x), min(coord.y / 2, gi_max.y));
    let gi_coord_n = vec2<i32>(min(gi_coord.x + 1, gi_max.x), min(gi_coord.y + 1, gi_max.y));
    let g00 = textureLoad(gi_in, gi_coord, 0).rgb;
    let g10 = textureLoad(gi_in, vec2<i32>(gi_coord_n.x, gi_coord.y), 0).rgb;
    let g01 = textureLoad(gi_in, vec2<i32>(gi_coord.x, gi_coord_n.y), 0).rgb;
    let g11 = textureLoad(gi_in, gi_coord_n, 0).rgb;
    let gi_sample = (g00 + g10 + g01 + g11) * 0.25;
    let gi_term = albedo * gi_sample * ao * 0.85;

    // Reflections (also half-res). Schlick Fresnel against view direction
    // gives a grazing-angle weighting that fades reflections out when looking
    // straight down at a surface and enhances them at glancing angles.
    let r00 = textureLoad(reflect_in, gi_coord, 0).rgb;
    let r10 = textureLoad(reflect_in, vec2<i32>(gi_coord_n.x, gi_coord.y), 0).rgb;
    let r01 = textureLoad(reflect_in, vec2<i32>(gi_coord.x, gi_coord_n.y), 0).rgb;
    let r11 = textureLoad(reflect_in, gi_coord_n, 0).rgb;
    let refl_sample = (r00 + r10 + r01 + r11) * 0.25;
    let view_dir = normalize(pos_depth.xyz);
    let n_dot_v = max(dot(n, -view_dir), 0.0);
    let f0 = 0.04;
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - n_dot_v, 5.0);
    let refl_term = refl_sample * fresnel * 0.55;

    let lit_color = direct + indirect + gi_term + refl_term;

    textureStore(hdr_out, coord, vec4<f32>(lit_color, 1.0));
}
