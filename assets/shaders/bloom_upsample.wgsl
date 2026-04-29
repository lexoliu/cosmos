// Bloom upsample with additive blend. Reads a smaller mip (`small`),
// upsamples it via a 9-tap tent filter, and adds the result to a larger mip
// (`large`) — output is written to a separate same-sized texture so we
// don't need read/write storage texture access.
//
// out = large + tent_upsample(small) * scatter

const SCATTER: f32 = 0.85;

@group(0) @binding(0) var small: texture_2d<f32>;
@group(0) @binding(1) var large: texture_2d<f32>;
@group(0) @binding(2) var bloom_out: texture_storage_2d<rgba16float, write>;

fn fetch_small(coord: vec2<i32>, max_xy: vec2<i32>) -> vec3<f32> {
    let clamped = clamp(coord, vec2<i32>(0, 0), max_xy);
    return textureLoad(small, clamped, 0).rgb;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_size = textureDimensions(bloom_out);
    if (gid.x >= out_size.x || gid.y >= out_size.y) {
        return;
    }
    let small_size = textureDimensions(small);
    let max_xy = vec2<i32>(i32(small_size.x) - 1, i32(small_size.y) - 1);

    // Sampling position in the smaller mip: half of the destination coord.
    let src = vec2<i32>(i32(gid.x) / 2, i32(gid.y) / 2);

    // 3x3 tent kernel: corners 1, edges 2, centre 4 (sum 16).
    let c00 = fetch_small(src + vec2<i32>(-1, -1), max_xy);
    let c10 = fetch_small(src + vec2<i32>(0, -1), max_xy);
    let c20 = fetch_small(src + vec2<i32>(1, -1), max_xy);
    let c01 = fetch_small(src + vec2<i32>(-1, 0), max_xy);
    let c11 = fetch_small(src, max_xy);
    let c21 = fetch_small(src + vec2<i32>(1, 0), max_xy);
    let c02 = fetch_small(src + vec2<i32>(-1, 1), max_xy);
    let c12 = fetch_small(src + vec2<i32>(0, 1), max_xy);
    let c22 = fetch_small(src + vec2<i32>(1, 1), max_xy);

    let tent =
        (c00 + c20 + c02 + c22) * (1.0 / 16.0)
        + (c10 + c01 + c21 + c12) * (2.0 / 16.0)
        + c11 * (4.0 / 16.0);

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let large_size = textureDimensions(large);
    let large_max = vec2<i32>(i32(large_size.x) - 1, i32(large_size.y) - 1);
    let larger = textureLoad(large, clamp(coord, vec2<i32>(0, 0), large_max), 0).rgb;

    textureStore(bloom_out, coord, vec4<f32>(larger + tent * SCATTER, 1.0));
}
