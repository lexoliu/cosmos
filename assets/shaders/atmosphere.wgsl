// Atmosphere + aerial perspective. For sky pixels (no G-buffer hit): write an
// analytical Rayleigh/Mie-flavoured sky with sun disk. For surface pixels:
// blend the shaded HDR colour toward the in-scattered sky colour as distance
// grows. Output is hdr_b.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(2) var hdr_in: texture_2d<f32>;
@group(0) @binding(3) var hdr_out: texture_storage_2d<rgba16float, write>;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    let uv = vec2<f32>(
        (f32(gid.x) + 0.5) / f32(params.width),
        (f32(gid.y) + 0.5) / f32(params.height),
    );
    let view = view_ray(uv);

    if (pos_depth.w <= 0.0) {
        textureStore(hdr_out, coord, vec4<f32>(sky_radiance(view), 1.0));
        return;
    }

    let surface = textureLoad(hdr_in, coord, 0).rgb;
    let distance = pos_depth.w;
    let attenuated = surface * extinction_factor(distance);
    let inscatter = aerial_perspective(distance, view);
    textureStore(hdr_out, coord, vec4<f32>(attenuated + inscatter, 1.0));
}
