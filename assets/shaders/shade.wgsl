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
@group(0) @binding(5) var hdr_out: texture_storage_2d<rgba16float, write>;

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

fn material_albedo(material: u32, world_pos: vec3<f32>) -> vec3<f32> {
    let p = floor(world_pos);
    // tiny per-voxel hash to avoid totally uniform terrain
    let h = fract(sin(dot(p, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);
    let tint = mix(0.92, 1.06, h);
    if (material == 1u) {
        // Grass / canopy
        return tint * mix(
            vec3<f32>(0.18, 0.40, 0.18),
            vec3<f32>(0.32, 0.55, 0.20),
            h,
        );
    }
    if (material == 2u) {
        // Soil / sand
        return tint * mix(
            vec3<f32>(0.55, 0.45, 0.30),
            vec3<f32>(0.74, 0.62, 0.43),
            h,
        );
    }
    // Stone / underground
    return tint * mix(
        vec3<f32>(0.30, 0.31, 0.34),
        vec3<f32>(0.46, 0.47, 0.50),
        h,
    );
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
    let normal = decode_normal(vec3<u32>(normal_material.x, normal_material.y, normal_material.z));
    let material = normal_material.w;
    let world_pos = camera_origin() + pos_depth.xyz;
    let voxel_pos = vec3<i32>(floor(world_pos - normal * 0.5));

    let albedo = material_albedo(material, world_pos);
    let n = normalize(normal);
    let l = sun_dir();
    let n_dot_l = max(dot(n, l), 0.0);
    let lit = textureLoad(shadow_in, coord, 0).r;

    // Hemisphere ambient: top of normal sees more sky, bottom sees ground bounce.
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let sky_blend = clamp(0.5 + 0.5 * dot(n, up), 0.0, 1.0);
    let hemisphere = mix(GROUND_RADIANCE, SKY_RADIANCE, sky_blend);
    let ao = voxel_ao(voxel_pos, n);

    let direct = albedo * SUN_RADIANCE * n_dot_l * lit;
    let indirect = albedo * hemisphere * ao;
    let lit_color = direct + indirect;

    textureStore(hdr_out, coord, vec4<f32>(lit_color, 1.0));
}
