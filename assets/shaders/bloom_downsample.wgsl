// 13-tap Jimenez bloom downsample across the active DRS sub-viewport.
//
// Evaluates the energy-conserving 13-tap diamond/box kernel clamped to
// `[0, src_width - 1] x [0, src_height - 1]` so zero-allocation DRS
// sub-viewports never leak stale texels from outside the active mip rectangle.

struct BloomMipParams {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
}

@group(0) @binding(0) var bloom_in: texture_2d<f32>;
@group(0) @binding(1) var bloom_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> mip: BloomMipParams;

fn fetch_clamped(c: vec2<i32>, max_xy: vec2<i32>) -> vec3<f32> {
    return max(textureLoad(bloom_in, clamp(c, vec2<i32>(0, 0), max_xy), 0).rgb, vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= mip.dst_width || gid.y >= mip.dst_height) {
        return;
    }
    let max_xy = vec2<i32>(max(i32(mip.src_width) - 1, 0), max(i32(mip.src_height) - 1, 0));
    let center = vec2<i32>(i32(gid.x * 2u), i32(gid.y * 2u));

    let a = fetch_clamped(center + vec2<i32>(-2, -2), max_xy);
    let b = fetch_clamped(center + vec2<i32>(0, -2), max_xy);
    let c = fetch_clamped(center + vec2<i32>(2, -2), max_xy);
    let d = fetch_clamped(center + vec2<i32>(-2, 0), max_xy);
    let e = fetch_clamped(center, max_xy);
    let f = fetch_clamped(center + vec2<i32>(2, 0), max_xy);
    let g = fetch_clamped(center + vec2<i32>(-2, 2), max_xy);
    let h = fetch_clamped(center + vec2<i32>(0, 2), max_xy);
    let i = fetch_clamped(center + vec2<i32>(2, 2), max_xy);
    let j = fetch_clamped(center + vec2<i32>(-1, -1), max_xy);
    let k = fetch_clamped(center + vec2<i32>(1, -1), max_xy);
    let l = fetch_clamped(center + vec2<i32>(-1, 1), max_xy);
    let m = fetch_clamped(center + vec2<i32>(1, 1), max_xy);

    // Exact normalized weights: 0.125 + 4*0.03125 + 4*0.0625 + 4*0.125 = 1.0.
    let down = e * 0.125
        + (a + c + g + i) * 0.03125
        + (b + d + f + h) * 0.0625
        + (j + k + l + m) * 0.125;

    textureStore(bloom_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(down, 1.0));
}
