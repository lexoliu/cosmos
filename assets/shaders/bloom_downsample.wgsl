// Generic bloom downsample: halves the input resolution by averaging four
// source taps. Used to walk down the bloom pyramid (mip0 -> mip1 -> mip2).
// The shader queries the output storage texture's dimensions so a single
// pipeline can drive every downsample step.

@group(0) @binding(0) var bloom_in: texture_2d<f32>;
@group(0) @binding(1) var bloom_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_size = textureDimensions(bloom_out);
    if (gid.x >= out_size.x || gid.y >= out_size.y) {
        return;
    }
    let in_size = textureDimensions(bloom_in);
    let max_x = i32(in_size.x) - 1;
    let max_y = i32(in_size.y) - 1;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let src = vec2<i32>(coord.x * 2, coord.y * 2);

    let s00 = textureLoad(bloom_in, vec2<i32>(min(src.x, max_x), min(src.y, max_y)), 0).rgb;
    let s10 = textureLoad(bloom_in, vec2<i32>(min(src.x + 1, max_x), min(src.y, max_y)), 0).rgb;
    let s01 = textureLoad(bloom_in, vec2<i32>(min(src.x, max_x), min(src.y + 1, max_y)), 0).rgb;
    let s11 = textureLoad(bloom_in, vec2<i32>(min(src.x + 1, max_x), min(src.y + 1, max_y)), 0).rgb;
    let avg = (s00 + s10 + s01 + s11) * 0.25;
    textureStore(bloom_out, coord, vec4<f32>(avg, 1.0));
}
