// HDR variant of the backdrop shader. Same gradient as present_bgra8.wgsl,
// written linearly into an rgba16float surface with no transfer curve.

//!include "common/types.wgsl"

@group(0) @binding(0) var out_image: texture_storage_2d<rgba16float, write>;
@group(0) @binding(1) var<uniform> params: Params;

fn shell_gradient(y: f32) -> vec3<f32> {
    let top = vec3<f32>(0.03, 0.05, 0.10);
    let bottom = vec3<f32>(0.005, 0.008, 0.015);
    return mix(bottom, top, clamp(1.0 - y, 0.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let uv = vec2<f32>(f32(gid.x) / f32(params.width), f32(gid.y) / f32(params.height));
    let color = select(vec3<f32>(0.0), shell_gradient(uv.y), params.preset != 0u);
    textureStore(out_image, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(color, 1.0));
}
