// 160x90x64 `rgba16float` temporal froxel aerial-perspective volume.
//
// Marches front-to-back across 64 non-linear depth slices covering
// `[FROXEL_NEAR_M, FROXEL_FAR_M]` (1 m .. 4096 m) for every `(x, y)` froxel
// column, accumulating Rayleigh + Mie + multi-scattered inscatter in `.rgb`
// and mean transmittance in `.a`, then blends temporally with the reprojected
// previous-frame froxel volume for smooth, flicker-free aerial haze.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<uniform> atmo: AtmosphereParams;
@group(0) @binding(2) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(3) var multiscatter_lut: texture_2d<f32>;
@group(0) @binding(4) var prev_froxels: texture_3d<f32>;
@group(0) @binding(5) var linear_sampler: sampler;
@group(0) @binding(6) var froxels_out: texture_storage_3d<rgba16float, write>;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
//!include "common/air.wgsl"

const FROXEL_W: u32 = 160u;
const FROXEL_H: u32 = 90u;
const FROXEL_D: u32 = 64u;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= FROXEL_W || gid.y >= FROXEL_H) {
        return;
    }

    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5, 0.5))
        / vec2<f32>(f32(FROXEL_W), f32(FROXEL_H));

    // Airless planet or space: zero inscatter, unit transmittance.
    if (atmo.wind_and_flags.w < 0.5 || atmo.rayleigh_scattering.w <= 1e-6) {
        for (var z = 0u; z < FROXEL_D; z += 1u) {
            textureStore(
                froxels_out,
                vec3<i32>(i32(gid.x), i32(gid.y), i32(z)),
                vec4<f32>(0.0, 0.0, 0.0, 1.0),
            );
        }
        return;
    }

    let view = view_ray(uv);
    let sun = sun_dir();
    let cos_theta = clamp(dot(view, sun), -1.0, 1.0);
    let phase_r = rayleigh_phase(cos_theta);
    let phase_m = henyey_greenstein(cos_theta, atmo.atmo_radii_scales.w);

    let planet_center = atmo.planet_center_radius.xyz;
    let bottom_r = max(atmo.planet_center_radius.w, 1.0);
    let top_r = max(atmo.atmo_radii_scales.x, bottom_r + 1.0);
    let phase = vec2<f32>(phase_r, phase_m);
    let shaft = shaft_share(phase_m, dot(params.local_up, sun));
    let cam_delta = camera_delta_from_prev();
    let prev_basis = prev_camera_basis();

    var accum_inscatter = vec3<f32>(0.0);
    var accum_trans = vec3<f32>(1.0);
    var prev_depth = 0.0;

    for (var z = 0u; z < FROXEL_D; z += 1u) {
        let slice_frac = (f32(z) + 1.0) / f32(FROXEL_D);
        let depth = froxel_slice_to_depth(slice_frac);
        let dt = max(depth - prev_depth, 0.05);
        let mid_t = prev_depth + 0.5 * dt;
        prev_depth = depth;

        // Camera-relative position `p_rel` converted to planet-centered coordinates.
        let p_rel = view * mid_t;
        let p_planet = p_rel - planet_center;
        let r = length(p_planet);
        // Integrate above the local relief envelope, including low coasts.
        if (r >= bottom_r - max(atmo.cloud_drift.w, 1.0) && r <= top_r) {
            let layer = air_segment(p_planet, dt, sun, phase, unshadowed_share(mid_t, dt, shaft));
            accum_inscatter += accum_trans * layer.scatter;
            accum_trans *= layer.transmission;
        }

        let mean_trans = clamp(dot(accum_trans, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
        var current_val = vec4<f32>(accum_inscatter, mean_trans);

        // Temporal stabilization against previous frame's froxel grid.
        if (params.history_valid != 0u) {
            let rel_prev = view * depth + cam_delta;
            let prev_uv = project_to_prev_uv(rel_prev);
            // Each slice records distance along a unit view ray, not
            // camera-space z. Using z pulls fog inward at the screen edges.
            let prev_distance = length(rel_prev);
            if (prev_uv.x >= 0.0 && prev_uv.x <= 1.0
                && prev_uv.y >= 0.0 && prev_uv.y <= 1.0
                && dot(rel_prev, prev_basis[2]) > 0.0
                && prev_distance >= FROXEL_NEAR_M && prev_distance <= FROXEL_FAR_M)
            {
                let prev_slice = froxel_depth_to_slice(prev_distance);
                let hist = textureSampleLevel(
                    prev_froxels,
                    linear_sampler,
                    vec3<f32>(prev_uv.x, prev_uv.y, prev_slice),
                    0.0,
                );
                // Blend 25% current + 75% reprojected history for crisp temporal stability.
                current_val = mix(hist, current_val, 0.25);
            }
        }

        textureStore(
            froxels_out,
            vec3<i32>(i32(gid.x), i32(gid.y), i32(z)),
            current_val,
        );
    }
}
