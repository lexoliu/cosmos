// Volumetric sun shafts at quarter resolution.
//
// Marches the view ray through the air, testing sun visibility at each step
// via S64 traversal and modulating the shaft spectrum with the planet's
// Bruneton transmittance LUT so sunset god rays redden physically.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/material.wgsl"
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var vol_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> atmo: AtmosphereParams;
@group(0) @binding(5) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(6) var linear_sampler: sampler;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
//!include "common/stbn.wgsl"

const VOL_MAX_DISTANCE: f32 = 96.0;
const SHADOW_DISTANCE: f32 = 48.0;
const HG_G: f32 = 0.78;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_size = half_render_size(params.width, params.height);
    let out_size = vec2<u32>(max(half_size.x / 2u, 1u), max(half_size.y / 2u, 1u));
    if (gid.x >= out_size.x || gid.y >= out_size.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));

    // Vacuum / airless worlds have no atmospheric medium to scatter god rays,
    // and underwater cameras render refracted underwater shafts inside `water.wgsl`.
    if (atmo.wind_and_flags.w < 0.5 || atmo.rayleigh_scattering.w <= 1e-6) {
        textureStore(vol_out, coord, vec4<f32>(0.0));
        return;
    }

    let full_coord = vec2<i32>(coord.x * 4 + 2, coord.y * 4 + 2);
    let max_xy = vec2<i32>(max(i32(params.width) - 1, 0), max(i32(params.height) - 1, 0));
    let read = clamp(full_coord, vec2<i32>(0, 0), max_xy);

    let sun = sun_dir();
    let origin_p = -atmo.planet_center_radius.xyz;
    let bottom_r = max(atmo.planet_center_radius.w, 1.0);
    let top_r = max(atmo.atmo_radii_scales.x, bottom_r + 1.0);
    let cam_r = max(length(origin_p), bottom_r);
    let up = origin_p / max(cam_r, 1.0);
    let sun_mu = dot(up, sun);
    let daylight = smoothstep(-0.08, 0.12, sun_mu);
    if (daylight <= 0.02) {
        textureStore(vol_out, coord, vec4<f32>(0.0));
        return;
    }

    let uv = vec2<f32>(
        (f32(read.x) + 0.5 + params.jitter_x) / f32(params.width),
        (f32(read.y) + 0.5 + params.jitter_y) / f32(params.height),
    );
    let view = view_ray(uv);
    let phase = henyey_greenstein(clamp(dot(view, sun), -1.0, 1.0), HG_G);
    // Fade over one stop at the off-axis cutoff to avoid a visible cone
    // boundary across the sky as the camera turns.
    let contribution = smoothstep(0.012, 0.024, phase * daylight);
    if (contribution == 0.0) {
        textureStore(vol_out, coord, vec4<f32>(0.0));
        return;
    }

    let origin = camera_origin();
    let cam_mat = sample_scene(vec3<i32>(floor(origin))).material;
    if (is_liquid_water(cam_mat)) {
        textureStore(vol_out, coord, vec4<f32>(0.0));
        return;
    }

    let pos_depth = textureLoad(pos_depth_in, read, 0);
    var march_distance = VOL_MAX_DISTANCE;
    if (pos_depth.w > 0.0) {
        march_distance = min(pos_depth.w, VOL_MAX_DISTANCE);
    }
    if (march_distance < 0.5) {
        textureStore(vol_out, coord, vec4<f32>(0.0));
        return;
    }

    let t_uv = transmittance_lut_uv(cam_r, sun_mu, bottom_r, top_r);
    let sun_trans = textureSampleLevel(transmittance_lut, linear_sampler, t_uv, 0.0).rgb;
    let shaft_tint = atmo.solar_irradiance_alt.rgb * sun_trans * 0.12;

    // Adaptive step budget: 10 STBN-jittered steps toward the solar aureole,
    // scaling down smoothly to 5 steps off-axis where phase intensity is low.
    let steps = u32(clamp(round(5.0 + phase * 6.0), 5.0, 10.0));
    let jitter = stbn_scalar(gid.xy, params.frame_index, 3u);
    // Importance sample optical distance. Integrating the exponential
    // exactly removes temporal noise in unoccluded air. Only occlusion varies.
    let extinction = 0.018; // inverse metres, local haze
    let mass = 1.0 - exp(-march_distance * extinction);
    let stride = mass / f32(steps);
    var accum = vec3<f32>(0.0);

    for (var i = 0u; i < steps; i += 1u) {
        // Stratify inside each segment, including the segment at the wall.
        let t = -log(1.0 - (f32(i) + jitter) * stride) / extinction;
        let p = origin + view * t;
        // Sample points are in open air, so no surface offset is needed.
        // Quarter-resolution shafts use porosity-calibrated volumetric canopy extinction.
        let sun_vis = trace_shadow_transmittance_volumetric(p, sun, SHADOW_DISTANCE);
        accum += sun_vis;
    }
    accum *= shaft_tint * (phase * stride / extinction * daylight * contribution * 0.045);
    textureStore(vol_out, coord, vec4<f32>(accum, 1.0));
}
