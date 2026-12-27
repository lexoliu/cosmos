// Bloom upsample with additive blend. Reads a smaller mip (`small`),
// upsamples it via a 9-tap tent filter, and adds the result to a larger mip
// (`large`) within the active DRS sub-viewport (`BloomMipParams`).
//
// out = large + tent_upsample(small) * scatter

//!include "common/radiance.wgsl"
struct BloomMipParams {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
}

const SCATTER: f32 = 0.85;

@group(0) @binding(0) var small: texture_2d<f32>;
@group(0) @binding(1) var large: texture_2d<f32>;
@group(0) @binding(2) var bloom_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> mip: BloomMipParams;
@group(0) @binding(4) var linear_sampler: sampler;

fn sample_small_clamped(px: vec2<f32>, min_px: vec2<f32>, max_px: vec2<f32>, inv_dims: vec2<f32>) -> vec3<f32> {
    let clamped = clamp(px, min_px, max_px);
    return textureSampleLevel(small, linear_sampler, clamped * inv_dims, 0.0).rgb;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= mip.dst_width || gid.y >= mip.dst_height) {
        return;
    }
    let src_size = vec2<f32>(f32(max(mip.src_width, 1u)), f32(max(mip.src_height, 1u)));
    let dst_size = vec2<f32>(f32(max(mip.dst_width, 1u)), f32(max(mip.dst_height, 1u)));
    let inv_small_dims = vec2<f32>(1.0) / vec2<f32>(textureDimensions(small, 0));
    let min_px = vec2<f32>(0.5, 0.5);
    let max_px = max(src_size - vec2<f32>(0.5, 0.5), min_px);

    // Continuous-UV 4-tap hardware bilinear tent filter (smoothly reconstructs
    // all 4 sub-pixels without 2x2 integer block aliasing, clamped strictly
    // inside the active DRS sub-viewport).
    let src_px = (vec2<f32>(gid.xy) + vec2<f32>(0.5, 0.5)) / dst_size * src_size;
    let s0 = sample_small_clamped(src_px + vec2<f32>(-0.5, -0.5), min_px, max_px, inv_small_dims);
    let s1 = sample_small_clamped(src_px + vec2<f32>(0.5, -0.5), min_px, max_px, inv_small_dims);
    let s2 = sample_small_clamped(src_px + vec2<f32>(-0.5, 0.5), min_px, max_px, inv_small_dims);
    let s3 = sample_small_clamped(src_px + vec2<f32>(0.5, 0.5), min_px, max_px, inv_small_dims);
    let tent = (s0 + s1 + s2 + s3) * 0.25;

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let large_max = vec2<i32>(max(i32(mip.dst_width) - 1, 0), max(i32(mip.dst_height) - 1, 0));
    let larger = textureLoad(large, clamp(coord, vec2<i32>(0, 0), large_max), 0).rgb;

    textureStore(bloom_out, coord, vec4<f32>(half_radiance(larger + tent * SCATTER), 1.0));
}
