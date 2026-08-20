// Sun visibility. Reads the G-buffer hit point, traces toward the sun, and
// writes 0.0 (occluded) / 1.0 (lit) to the shadow mask.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var shadow_out: texture_storage_2d<r32float, write>;
@group(0) @binding(4) var normal_material_in: texture_2d<u32>;

//!include "common/camera.wgsl"

const SHADOW_MAX_DISTANCE: f32 = 96.0;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    if (pos_depth.w <= 0.0) {
        // Sky is unshadowed.
        textureStore(shadow_out, coord, vec4<f32>(1.0, 0.0, 0.0, 0.0));
        return;
    }

    let dir = sun_dir();
    let normal_material = textureLoad(normal_material_in, coord, 0);
    let normal = decode_normal(normal_material.xyz);

    // Surfaces facing away from the sun are self-shadowed; skipping the trace
    // for them is both correct and about half the shadow rays in a typical
    // frame.
    if (dot(normal, dir) <= 0.0) {
        textureStore(shadow_out, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    // Start on the lit face rather than at the voxel centre: the position in
    // the G-buffer is the centre of the hit voxel, so a ray starting there is
    // already inside solid matter and would report itself as its own occluder.
    let world_pos = camera_origin() + pos_depth.xyz;
    let origin = world_pos + normal * 0.5001 + dir * 1e-3;

    let hit = trace_scene(origin, dir, SHADOW_MAX_DISTANCE);
    let lit = select(1.0, 0.0, hit.hit);
    textureStore(shadow_out, coord, vec4<f32>(lit, 0.0, 0.0, 0.0));
}
