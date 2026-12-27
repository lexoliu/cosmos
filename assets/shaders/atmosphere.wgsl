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
@group(0) @binding(9) var starfield_cube: texture_cube<f32>;
@group(0) @binding(10) var linear_sampler: sampler;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"

const SKY_MARCH_STEPS: u32 = 24u;

const HORIZON_STEPS: u32 = 12u;
const SEPARATE_SHAFTS = true;
//!include "common/air.wgsl"
//!include "common/celestial.wgsl"

/// Evaluate seeded starfield cubemap with altitude-dependent scintillation
/// applied only to prominent stars so dim Milky Way dust stays smooth.
fn sample_stars(view: vec3<f32>) -> vec3<f32> {
    // Surface observers adapt to daylight. Bright stars emerge through
    // civil and astronomical twilight (solar elevation -6 to -18 degrees).
    // Above the atmosphere the local daylight veil disappears.
    let up = normalize(-atmo.planet_center_radius.xyz);
    let sun_height = dot(up, sun_dir());
    let density = atmo_density_at(atmo.solar_irradiance_alt.w, atmo).x;
    let daylight = smoothstep(-0.309017, -0.104528, sun_height);
    let veil = daylight * smoothstep(0.0, 0.1, density) * atmo.wind_and_flags.w;
    if (veil >= 1.0) {
        return vec3<f32>(0.0);
    }
    let raw = textureSampleLevel(starfield_cube, linear_sampler, view, 0.0).rgb * (1.0 - veil);
    let star_lum = dot(raw, vec3<f32>(0.2126, 0.7152, 0.0722));
    let scint_mask = smoothstep(0.08, 0.35, star_lum);
    // Scintillation amplitude decays exponentially with altitude (zero in space).
    let has_atmo = atmo.wind_and_flags.w;
    let h_r = max(atmo.atmo_radii_scales.y, 1.0);
    let alt = max(atmo.solar_irradiance_alt.w, 0.0);
    let scint_amp = 0.28 * has_atmo * exp(-alt / h_r) * scint_mask;
    let phase = dot(floor(view * 1024.0), vec3<f32>(12.9898, 78.233, 37.719));
    let twinkle = 1.0 + scint_amp * sin(params.time_s * 5.5 + phase);
    return raw * max(twinkle, 0.25);
}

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
        textureStore(hdr_out, coord, vec4<f32>(color, 1.0));
        return;
    }

    let surface = hdr_sample.rgb;
    if (atmo.wind_and_flags.w < 0.5 || atmo.rayleigh_scattering.w <= 1e-6) {
        textureStore(hdr_out, coord, vec4<f32>(surface, 1.0));
        return;
    }

    let near_w = smoothstep(0.0, 3.0, pos_depth.w);
    let slice = froxel_depth_to_slice(pos_depth.w);
    let froxel = textureSampleLevel(
        aerial_froxels,
        linear_sampler,
        vec3<f32>(clamp(uv.x, 0.0, 1.0), clamp(uv.y, 0.0, 1.0), slice),
        0.0,
    );
    let eff_trans = mix(1.0, clamp(froxel.a, 0.0, 1.0), near_w);
    let attenuated = surface * eff_trans;
    let result = max(attenuated + froxel.rgb * near_w, vec3<f32>(0.0));
    textureStore(hdr_out, coord, vec4<f32>(result, 1.0));
}
