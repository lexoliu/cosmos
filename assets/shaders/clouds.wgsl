// Spherical-shell multi-scattered volumetric clouds driven by the CPU
// authoritative weather cloud-water map (`weather_map`), tileable 128^3
// Perlin-Worley base shape noise, and 32^3 Worley erosion detail noise.
//
// Lighting uses 6-step sun-march optical depth, Wrenninge/Hillaire 3-octave
// multi-scattering with Beer-powder extinction, dual-lobe Henyey-Greenstein
// forward/backward scattering (silver lining), and the Bruneton transmittance
// LUT for physically reddened sunset clouds. Steps are STBN-jittered.

//!include "common/types.wgsl"
//!include "common/radiance.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(2) var hdr_in: texture_2d<f32>;
@group(0) @binding(3) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> atmo: AtmosphereParams;
@group(0) @binding(5) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(6) var weather_map: texture_2d<f32>;
@group(0) @binding(7) var cloud_base_noise: texture_3d<f32>;
@group(0) @binding(8) var cloud_detail_noise: texture_3d<f32>;
@group(0) @binding(9) var linear_sampler: sampler;
@group(0) @binding(10) var repeat_sampler: sampler;
@group(0) @binding(11) var multiscatter_lut: texture_2d<f32>;

//!include "common/camera.wgsl"
//!include "common/noise.wgsl"
//!include "common/cloud_projection.wgsl"
//!include "common/sky.wgsl"
//!include "common/stbn.wgsl"

const CLOUD_SKIP_EMPTY = true;
//!include "common/air.wgsl"
//!include "common/cloud.wgsl"

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(gid.xy);
    let hdr = textureLoad(hdr_in, coord, 0);
    var color = hdr;
    if (atmo.cloud_shell.w > 1e-4) {
        let depth = textureLoad(pos_depth_in, coord, 0).w;
        let view = view_ray(jittered_screen_uv(gid.xy));
        // Stochastic extinction of the direct solar beam modulates every
        // bloom octave. Integrate this small cone at fixed midpoints with
        // the reference path's 128 steps. Other rays retain temporal jitter.
        var ray = view;
        var steps = clamp(params.cloud_steps, 16u, 64u);
        var jitter = stbn_scalar(gid.xy, params.frame_index, 7u);
        if (depth <= 0.0 && dot(view, sun_dir()) > CLOUD_SOLAR_COS) {
            ray = solar_sample(view, sun_dir()).direction;
            steps = 128u;
            jitter = 0.5;
        }
        color = pack_scene(cloud_view(ray, scene_light(hdr), depth, steps, jitter));
    }
    textureStore(hdr_out, coord, color);
}

// Shared directional illumination for secondary rays. The primary view
// still resolves the full cloud field over its own pixel footprints.
@compute @workgroup_size(8, 8, 1)
fn cloud_light(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(hdr_out);
    if (any(gid.xy >= size)) {
        return;
    }
    let xy = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * (2.0 / vec2<f32>(size)) - vec2<f32>(1.0);
    var layer = vec4<f32>(0.0);
    if (dot(xy, xy) < 1.0 && atmo.cloud_shell.w > 1e-4) {
        let dir = cloud_direction(xy);
        // A fixed midpoint keeps stationary receivers stable under camera jitter.
        layer = cloud_transport(dir, 0.0, clamp(params.cloud_steps, 16u, 64u), 0.5);
    }
    textureStore(hdr_out, vec2<i32>(gid.xy), layer);
}
