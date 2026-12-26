//!include "common/types.wgsl"
@group(0) @binding(0) var<uniform> params: Params;
//!include "common/camera.wgsl"
@group(0) @binding(1) var positions: texture_2d<f32>;
@group(0) @binding(2) var depth: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) {
        return;
    }
    let p = textureLoad(positions, id.xy, 0);
    // Infinite far plane, reverse Z with a 1 mm near plane. Sky is at infinity.
    let near_m = 0.001;
    let z = dot(p.xyz, forward_dir());
    let reverse_z = select(0.0, near_m / max(z, near_m), p.w > 0.0);
    textureStore(depth, id.xy, vec4<f32>(reverse_z));
}
