// Reduce the active rectangle, including odd edges and subpixel sources.
@group(0) @binding(0) var bloom_in: texture_2d<f32>;
@group(0) @binding(1) var bloom_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> mip: BloomMipParams;

@group(0) @binding(3) var linear_sampler: sampler;

//!include "common/bloom.wgsl"

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= mip.smaller)) {
        return;
    }
    let down = bloom_filter(gid.xy);
    textureStore(bloom_out, vec2<i32>(gid.xy), vec4<f32>(down.rgb, 1.0));
}
