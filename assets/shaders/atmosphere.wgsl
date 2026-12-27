// Bruneton/Hillaire atmosphere, temporal 3D froxel aerial perspective,
// deterministic 1024^2 starfield cubemap with scintillation, and distant
// planet/moon spheres with lunar maria/craters, phase illumination, star
// occultation, atmospheric moonlight halo, and planetary rim glow.
//
// For sky pixels (`pos_depth.w <= 0.0`):
//   1. Samples the seeded 1024^2 starfield cubemap with altitude-dependent
//      atmospheric scintillation and transmittance extinction.
//   2. Composites distant planets and moons with phase illumination, lunar
//      surface relief, dark-limb star occultation, and atmospheric rim/halo.
//   3. Evaluates the limb-darkened sun disc attenuated by the transmittance LUT.
//   4. Integrates single + multi-scattered atmospheric radiance along the view
//      ray using the 256x64 transmittance and 32x32 multi-scattering LUTs.
//
// For surface pixels (`pos_depth.w > 0.0`):
//   Trilinearly samples the 160x90x64 temporal froxel volume to apply exact
//   transmittance and inscattered aerial perspective across the 4 km horizon.

//!include "common/radiance.wgsl"
//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(2) var hdr_in: texture_2d<f32>;
@group(0) @binding(3) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<storage, read> planet_impostors: array<PlanetImpostor>;
@group(0) @binding(5) var<uniform> atmo: AtmosphereParams;
@group(0) @binding(6) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(7) var multiscatter_lut: texture_2d<f32>;
@group(0) @binding(8) var aerial_froxels: texture_3d<f32>;
@group(0) @binding(10) var linear_sampler: sampler;
@group(0) @binding(12) var aerial_transmission: texture_3d<f32>;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"

const SKY_MARCH_STEPS: u32 = 24u;

const HORIZON_STEPS: u32 = 12u;
const SEPARATE_SHAFTS = true;
//!include "common/air.wgsl"
//!include "common/celestial.wgsl"

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let hdr_sample = textureLoad(hdr_in, coord, 0);
    // Preserve pixels already shaded in underwater camera mode.
    if (hdr_sample.a > 1.5) {
        textureStore(hdr_out, coord, hdr_sample);
        return;
    }
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    let uv = jittered_screen_uv(gid.xy);
    let view = view_ray(uv);

    if (pos_depth.w <= 0.0) {
        let stars = sample_stars(view);
        let sun_disc = solar_disc(view, sun_dir(), atmo.solar_irradiance_alt.rgb);
        let celestials = composite_planet_impostors(view, sun_disc);
        let color = evaluate_atmosphere_sky(view, stars, celestials);
        textureStore(hdr_out, coord, vec4<f32>(half_radiance(color), 1.0));
        return;
    }

    let surface = hdr_sample.rgb;
    if (atmo.wind_and_flags.w < 0.5 || atmo.rayleigh_scattering.w <= 1e-6) {
        textureStore(hdr_out, coord, vec4<f32>(surface, 1.0));
        return;
    }

    let slice = froxel_depth_to_slice(pos_depth.w, textureDimensions(aerial_froxels).z);
    let point = vec3<f32>(uv, slice);
    let scatter = textureSampleLevel(aerial_froxels, linear_sampler, point, 0.0).rgb;
    let transmission = textureSampleLevel(aerial_transmission, linear_sampler, point, 0.0).rgb;
    // Between the eye and the nearest slice interpolate from vacuum.
    let fraction = min(pos_depth.w / FROXEL_NEAR_M, 1.0);
    let result = mix(surface, surface * transmission + scatter, fraction);
    textureStore(hdr_out, coord, vec4<f32>(result, 1.0));
}
