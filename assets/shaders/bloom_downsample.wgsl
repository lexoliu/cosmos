// Generic bloom downsample: halves the active DRS input sub-viewport by
// averaging four source taps. Uses `BloomMipParams` rather than
// `textureDimensions` so zero-allocation DRS sub-viewports never sample outside
// the active mip rectangle.

struct BloomMipParams {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
}

@group(0) @binding(0) var bloom_in: texture_2d<f32>;
@group(0) @binding(1) var bloom_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> mip: BloomMipParams;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= mip.dst_width || gid.y >= mip.dst_height) {
        return;
    }
    let max_x = max(i32(mip.src_width) - 1, 0);
    let max_y = max(i32(mip.src_height) - 1, 0);
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let src = vec2<i32>(coord.x * 2, coord.y * 2);

    let s00 = textureLoad(bloom_in, vec2<i32>(min(src.x, max_x), min(src.y, max_y)), 0).rgb;
    let s10 = textureLoad(bloom_in, vec2<i32>(min(src.x + 1, max_x), min(src.y, max_y)), 0).rgb;
    let s01 = textureLoad(bloom_in, vec2<i32>(min(src.x, max_x), min(src.y + 1, max_y)), 0).rgb;
    let s11 = textureLoad(bloom_in, vec2<i32>(min(src.x + 1, max_x), min(src.y + 1, max_y)), 0).rgb;
    let avg = (s00 + s10 + s01 + s11) * 0.25;
    textureStore(bloom_out, coord, vec4<f32>(avg, 1.0));
}
