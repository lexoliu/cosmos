// Volumetric sun shafts at half resolution.
//
// Marches the view ray through the air, testing sun visibility at each step, so
// dust catches light where the geometry lets it through. Half of the frame's
// ray budget used to go here: 24 shadow rays per half-res pixel, each a linear
// scan over every loaded chunk on every voxel step.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var vol_out: texture_storage_2d<rgba16float, write>;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
//!include "common/stbn.wgsl"

const VOL_STEPS: u32 = 24u;
const VOL_MAX_DISTANCE: f32 = 96.0;
const SHADOW_DISTANCE: f32 = 64.0;
const HG_G: f32 = 0.78;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_size = half_render_size(params.width, params.height);
    if (gid.x >= out_size.x || gid.y >= out_size.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let full_coord = vec2<i32>(coord.x * 2 + 1, coord.y * 2 + 1);
    let max_xy = vec2<i32>(max(i32(params.width) - 1, 0), max(i32(params.height) - 1, 0));
    let read = clamp(full_coord, vec2<i32>(0, 0), max_xy);

    // March only as far as the first surface, or the range limit for sky.
    let pos_depth = textureLoad(pos_depth_in, read, 0);
    var march_distance = VOL_MAX_DISTANCE;
    if (pos_depth.w > 0.0) {
        march_distance = min(pos_depth.w, VOL_MAX_DISTANCE);
    }
    if (march_distance < 0.5) {
        textureStore(vol_out, coord, vec4<f32>(0.0));
        return;
    }

    // No sun, no shafts — bail before spending any rays.
    let daylight = sun_strength();
    if (daylight <= 0.05) {
        textureStore(vol_out, coord, vec4<f32>(0.0));
        return;
    }

    let uv = vec2<f32>(
        (f32(read.x) + 0.5 + params.jitter_x) / f32(params.width),
        (f32(read.y) + 0.5 + params.jitter_y) / f32(params.height),
    );
    let view = view_ray(uv);
    let sun = sun_dir();
    let phase = henyey_greenstein(clamp(dot(view, sun), -1.0, 1.0), HG_G);

    // Per-pixel STBN blue-noise jitter so step artefacts dither instead of banding.
    let jitter = stbn_scalar(gid.xy, params.frame_index, 3u);
    let dt = march_distance / f32(VOL_STEPS);
    let origin = camera_origin();
    var accum = vec3<f32>(0.0);
    var t = max((jitter - 0.5) * dt, 0.0);

    for (var i = 0u; i < VOL_STEPS; i += 1u) {
        t += dt;
        let p = origin + view * t;
        // Sample points are in open air, so no surface offset is needed.
        if (!trace_scene(p, sun, SHADOW_DISTANCE).hit) {
            accum += SUN_TINT * phase * exp(-t * 0.018) * dt;
        }
    }
    accum *= daylight * 0.045;
    textureStore(vol_out, coord, vec4<f32>(accum, 1.0));
}
