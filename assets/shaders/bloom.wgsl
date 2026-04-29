// Bloom threshold + downsample. Reads hdr_b at full render resolution and
// produces a half-resolution bright-pass extract suitable for blurring.
//
// Soft knee threshold (Bungie's curve) so the transition into bloom is smooth
// rather than a hard step.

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
@group(0) @binding(1) var hdr_in: texture_2d<f32>;
@group(0) @binding(2) var bloom_out: texture_storage_2d<rgba16float, write>;

const BLOOM_THRESHOLD: f32 = 1.0;
const BLOOM_KNEE: f32 = 0.6;

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn soft_threshold(color: vec3<f32>) -> vec3<f32> {
    let lum = luminance(color);
    let knee = BLOOM_KNEE * BLOOM_THRESHOLD;
    let soft = clamp(lum - BLOOM_THRESHOLD + knee, 0.0, 2.0 * knee);
    let soft_factor = soft * soft / (4.0 * knee + 0.0001);
    let contribution = max(soft_factor, lum - BLOOM_THRESHOLD) / max(lum, 0.0001);
    return color * contribution;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_w = max(params.width / 2u, 1u);
    let half_h = max(params.height / 2u, 1u);
    if (gid.x >= half_w || gid.y >= half_h) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let src = vec2<i32>(i32(gid.x * 2u), i32(gid.y * 2u));
    let max_x = i32(params.width) - 1;
    let max_y = i32(params.height) - 1;

    let s00 = textureLoad(hdr_in, vec2<i32>(min(src.x, max_x), min(src.y, max_y)), 0).rgb;
    let s10 = textureLoad(hdr_in, vec2<i32>(min(src.x + 1, max_x), min(src.y, max_y)), 0).rgb;
    let s01 = textureLoad(hdr_in, vec2<i32>(min(src.x, max_x), min(src.y + 1, max_y)), 0).rgb;
    let s11 = textureLoad(hdr_in, vec2<i32>(min(src.x + 1, max_x), min(src.y + 1, max_y)), 0).rgb;
    let downsampled = (s00 + s10 + s01 + s11) * 0.25;
    let bloom = soft_threshold(downsampled);
    textureStore(bloom_out, coord, vec4<f32>(bloom, 1.0));
}
