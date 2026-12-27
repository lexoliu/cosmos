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
//!include "common/noise.wgsl"
//!include "common/cloud_projection.wgsl"
//!include "common/cloud_light.wgsl"
//!include "common/sky.wgsl"
//!include "common/stbn.wgsl"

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
    let uv = vec2<f32>(
        (f32(read.x) + 0.5 + params.jitter_x) / f32(params.width),
        (f32(read.y) + 0.5 + params.jitter_y) / f32(params.height),
    );
    let view = view_ray(uv);
    let cosine = clamp(dot(view, sun), -1.0, 1.0);
    let phase = henyey_greenstein(cosine, atmo.atmo_radii_scales.w);
    let contribution = shaft_share(phase, sun_mu);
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
    var march_distance = SHAFT_RANGE_M;
    if (pos_depth.w > 0.0) {
        march_distance = min(pos_depth.w, SHAFT_RANGE_M);
    }
    if (march_distance < 0.5) {
        textureStore(vol_out, coord, vec4<f32>(0.0));
        return;
    }

    // Evaluate this short segment at its midpoint. The same density
    // profile and phase functions feed the longer aerial paths.
    let mid = origin_p + view * (0.5 * march_distance);
    let r = max(length(mid), bottom_r);
    let mu = dot(mid / r, sun);
    let horizon = -sqrt(max(1.0 - (bottom_r / r) * (bottom_r / r), 0.0));
    let visible = smoothstep(horizon - 0.04, horizon + 0.04, mu);
    let t_uv = transmittance_lut_uv(r, mu, bottom_r, top_r);
    let sun_trans = textureSampleLevel(transmittance_lut, linear_sampler, t_uv, 0.0).rgb;
    let density = atmo_density_at(r - bottom_r, atmo);
    let sigma = max(atmo_extinction_from_density(density, atmo), vec3<f32>(1e-7));
    let rayleigh = atmo.rayleigh_scattering.rgb * density.x * rayleigh_phase(cosine);
    let mie = atmo.mie_scattering_extinction.rgb * density.y * phase;
    let integral = (vec3<f32>(1.0) - exp(-march_distance * sigma)) / sigma;
    let shaft_tint = atmo.solar_irradiance_alt.rgb * sun_trans * (rayleigh + mie)
        * integral * (visible * contribution);

    // Adaptive step budget: 10 STBN-jittered steps toward the solar aureole,
    // scaling down smoothly to 5 steps off-axis where phase intensity is low.
    let steps = u32(clamp(round(5.0 + phase * 6.0), 5.0, 10.0));
    let jitter = stbn_scalar(gid.xy, params.frame_index, 3u);
    // Importance sample optical distance. Integrating the exponential
    // exactly removes temporal noise in unoccluded air. Only occlusion varies.
    let extinction = dot(sigma, vec3<f32>(0.2126, 0.7152, 0.0722));
    let mass = 1.0 - exp(-march_distance * extinction);
    let stride = mass / f32(steps);
    var accum = vec3<f32>(0.0);

    for (var i = 0u; i < steps; i += 1u) {
        // Stratify inside each segment, including the segment at the wall.
        let t = -log(1.0 - (f32(i) + jitter) * stride) / extinction;
        let p = origin + view * t;
        // Sample points are in open air, so no surface offset is needed.
        // Quarter-resolution shafts use porosity-calibrated volumetric canopy extinction.
        let sun_vis = trace_shadow_transmittance_volumetric(p, sun, SHAFT_SHADOW_M) * cloud_visibility(p, sun);
        accum += sun_vis;
    }
    accum *= shaft_tint / f32(steps);
    textureStore(vol_out, coord, vec4<f32>(accum, 1.0));
}
