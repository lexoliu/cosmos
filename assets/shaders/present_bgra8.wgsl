// Backdrop for the non-game screens (preset 0 clear, 3 start menu, 4 loading,
// 5 settings). The in-game preset renders through the compute graph instead.
//
// This shader used to draw a whole menu: a bordered panel and a selection band
// that moved with the highlighted entry, plus a spinner and progress bar for
// loading. All of it predates the egui interface, which now draws the real
// menu, loading screen and settings over the top — so those shapes only ever
// showed through as an empty bordered box and a stray band drifting behind the
// actual buttons. What is left is the backdrop, which is all this pass is for.
//
// Byte order is likewise not this shader's business any more. It used to emit
// BGR to compensate for the swap chain, while the composite path did not, so
// the two disagreed about what a colour was; the swizzle now happens once, in
// the present-upscale pass that writes the surface.

//!include "common/types.wgsl"

@group(0) @binding(0) var out_image: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<uniform> params: Params;

fn srgb_encode_approx(linear: vec3<f32>) -> vec3<f32> {
    return pow(linear, vec3<f32>(1.0 / 2.2));
}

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
    textureStore(
        out_image,
        vec2<i32>(i32(gid.x), i32(gid.y)),
        vec4<f32>(srgb_encode_approx(color), 1.0),
    );
}
