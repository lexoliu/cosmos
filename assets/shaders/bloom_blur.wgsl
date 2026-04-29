// Separable-style Gaussian blur in a single pass: 13-tap kernel sampling a
// cross + diagonals around the centre. Operates at half resolution on the
// bright-pass extract; output feeds the composite stage.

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
@group(0) @binding(1) var bloom_in: texture_2d<f32>;
@group(0) @binding(2) var bloom_out: texture_storage_2d<rgba16float, write>;

fn fetch(coord: vec2<i32>, max_xy: vec2<i32>) -> vec3<f32> {
    let clamped = clamp(coord, vec2<i32>(0, 0), max_xy);
    return textureLoad(bloom_in, clamped, 0).rgb;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_w = max(params.width / 2u, 1u);
    let half_h = max(params.height / 2u, 1u);
    if (gid.x >= half_w || gid.y >= half_h) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let max_xy = vec2<i32>(i32(half_w) - 1, i32(half_h) - 1);

    // 13-tap kernel (centre + 4 axis + 4 diagonals + 4 distant)
    let center = fetch(coord, max_xy);
    let n = fetch(coord + vec2<i32>(0, -1), max_xy);
    let s = fetch(coord + vec2<i32>(0, 1), max_xy);
    let e = fetch(coord + vec2<i32>(1, 0), max_xy);
    let w = fetch(coord + vec2<i32>(-1, 0), max_xy);
    let ne = fetch(coord + vec2<i32>(1, -1), max_xy);
    let nw = fetch(coord + vec2<i32>(-1, -1), max_xy);
    let se = fetch(coord + vec2<i32>(1, 1), max_xy);
    let sw = fetch(coord + vec2<i32>(-1, 1), max_xy);
    let n2 = fetch(coord + vec2<i32>(0, -2), max_xy);
    let s2 = fetch(coord + vec2<i32>(0, 2), max_xy);
    let e2 = fetch(coord + vec2<i32>(2, 0), max_xy);
    let w2 = fetch(coord + vec2<i32>(-2, 0), max_xy);

    let blurred =
        center * 0.196 +
        (n + s + e + w) * 0.118 +
        (ne + nw + se + sw) * 0.058 +
        (n2 + s2 + e2 + w2) * 0.024;

    textureStore(bloom_out, coord, vec4<f32>(blurred, 1.0));
}
