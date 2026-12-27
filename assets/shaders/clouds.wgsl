// Spherical-shell multi-scattered volumetric clouds driven by the CPU
// authoritative weather cloud-water map (`weather_map`), tileable 128^3
// Perlin-Worley base shape noise, and 32^3 Worley erosion detail noise.
//
// Lighting uses 6-step sun-march optical depth, Wrenninge/Hillaire 3-octave
// multi-scattering with Beer-powder extinction, dual-lobe Henyey-Greenstein
// forward/backward scattering (silver lining), and the Bruneton transmittance
// LUT for physically reddened sunset clouds. Steps are STBN-jittered.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(2) var hdr_in: texture_2d<f32>;
@group(0) @binding(3) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> atmo: AtmosphereParams;
@group(0) @binding(5) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(6) var weather_map: texture_2d<f32>;
@group(0) @binding(7) var cloud_base_noise: texture_3d<f32>;
@group(0) @binding(8) var cloud_detail_noise: texture_3d<f32>;
@group(0) @binding(9) var clamp_sampler: sampler;
@group(0) @binding(10) var repeat_sampler: sampler;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
//!include "common/stbn.wgsl"

const SUN_MARCH_STEPS: u32 = 6u;
const CLOUD_EXTINCTION: f32 = 0.045;
const MAX_CLOUD_MARCH_DIST: f32 = 16000.0;

fn remap_cloud(val: f32, lo: f32, hi: f32) -> f32 {
    return clamp((val - lo) / max(hi - lo, 1e-4), 0.0, 1.0);
}

/// Height shaping profile for cumulus/stratocumulus clouds (`h` in `[0, 1]`).
fn cloud_height_gradient(h: f32, cloud_type: f32) -> f32 {
    let bottom = smoothstep(0.0, 0.14, h);
    let top_cut = mix(0.45, 0.98, clamp(cloud_type, 0.0, 1.0));
    let top = 1.0 - smoothstep(top_cut * 0.65, top_cut, h);
    return bottom * top;
}

/// Sample cloud extinction density at planet-centered position `p_planet` (m).
/// Uses the CPU circulation grid's spherical axes and skips 32^3 detail
/// erosion during secondary sun-shadow marching (`include_detail = false`).
fn sample_cloud_density_ex(
    p_planet: vec3<f32>,
    bottom_r: f32,
    cloud_base: f32,
    cloud_top: f32,
    include_detail: bool,
) -> f32 {
    let r = length(p_planet);
    let alt = r - bottom_r;
    if (alt < cloud_base || alt > cloud_top) {
        return 0.0;
    }
    let h = clamp((alt - cloud_base) / max(cloud_top - cloud_base, 1.0), 0.0, 1.0);

    // Coarse columns already advect on the CPU. Only unresolved detail
    // travels with the integrated wind between weather updates.
    let p_advected = p_planet - atmo.cloud_drift.xyz;
    let pole = atmo.spin_gravity.xyz;
    let meridian = normalize(cross(pole, vec3<f32>(1.0, 0.0, 0.0)));
    let east = cross(pole, meridian);
    let dir = p_planet / r;
    let xy = vec2<f32>(dot(dir, meridian), dot(dir, east));
    let lon = atan2(xy.y, select(1.0, xy.x, dot(xy, xy) > 1e-12));
    let lat = asin(clamp(dot(dir, pole), -1.0, 1.0));
    // Repeat in longitude, clamp to the polar row centres in latitude.
    let edge = 0.5 / f32(textureDimensions(weather_map).y);
    let weather_uv = vec2<f32>(0.5 + lon / 6.283185307,
        clamp(0.5 + lat / 3.141592654, edge, 1.0 - edge));
    let weather = textureSampleLevel(weather_map, repeat_sampler, weather_uv, 0.0);
    let coverage = clamp(weather.r + atmo.cloud_shell.z, 0.0, 1.0);
    let water_density = max(weather.g, coverage * 0.6) * (1.0 + weather.a);
    let cloud_type = weather.b;

    if (coverage <= 0.01 || water_density <= 0.01) {
        return 0.0;
    }

    let height_grad = cloud_height_gradient(h, cloud_type);
    if (height_grad <= 0.001) {
        return 0.0;
    }

    let base_uvw = p_advected * 0.00038 + dir * (h * 0.12);
    let base_sample = textureSampleLevel(cloud_base_noise, repeat_sampler, base_uvw, 0.0);
    let low_freq_fbm = base_sample.g * 0.625 + base_sample.b * 0.25 + base_sample.a * 0.125;
    let base_shape = remap_cloud(base_sample.r, -(1.0 - low_freq_fbm) * 0.35, 1.0) * height_grad;

    let shaped = remap_cloud(base_shape, 1.0 - coverage, 1.0);
    if (shaped <= 0.001) {
        return 0.0;
    }

    var final_density = shaped;
    if (include_detail) {
        // High-frequency 32^3 Worley detail erosion at cloud edges.
        let detail_uvw = p_advected * 0.0024 - dir * (params.time_s * 0.004);
        let detail_sample = textureSampleLevel(cloud_detail_noise, repeat_sampler, detail_uvw, 0.0);
        let detail_fbm = detail_sample.r * 0.625 + detail_sample.g * 0.25 + detail_sample.b * 0.125;
        let detail_mod = mix(detail_fbm, 1.0 - detail_fbm, clamp(h * 4.0, 0.0, 1.0));
        final_density = remap_cloud(shaped, detail_mod * 0.22, 1.0);
    }

    return final_density * water_density * atmo.cloud_shell.w;
}

/// Wrenninge/Hillaire 3-octave multi-scattering approximation with Beer-powder
/// silver-lining edge brightening and dual-lobe Henyey-Greenstein phase.
fn cloud_multi_scatter(optical_depth: f32, cos_theta: f32) -> f32 {
    var accum = 0.0;
    var atten = 1.0;
    var contrib = 1.0;
    var ecc = 1.0;

    // Powder term brightens forward-lit cloud billow edges.
    let powder = 1.0 - exp(-optical_depth * 2.0);
    let powder_mix = mix(1.0, 0.65 + 0.70 * powder, clamp(-cos_theta * 0.5 + 0.5, 0.0, 1.0));

    for (var octave = 0u; octave < 3u; octave += 1u) {
        let phase = dual_lobe_henyey_greenstein(cos_theta, 0.78 * ecc, -0.35 * ecc, 0.72);
        let beer = exp(-optical_depth * atten);
        accum += contrib * beer * phase;
        atten *= 0.50;
        contrib *= 0.52;
        ecc *= 0.50;
    }
    return accum * powder_mix;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let hdr_sample = textureLoad(hdr_in, coord, 0);
    let bg = hdr_sample.rgb;

    // Pass underwater pixels and airless/zero-cloud scenes through untouched.
    if (hdr_sample.a > 1.5 || atmo.wind_and_flags.w < 0.5 || atmo.cloud_shell.w <= 1e-4) {
        textureStore(hdr_out, coord, vec4<f32>(bg, 1.0));
        return;
    }

    let bottom_r = max(atmo.planet_center_radius.w, 1.0);
    let top_r = max(atmo.atmo_radii_scales.x, bottom_r + 1.0);
    let cloud_base = atmo.cloud_shell.x;
    let cloud_top = atmo.cloud_shell.y;
    if (cloud_top <= cloud_base) {
        textureStore(hdr_out, coord, vec4<f32>(bg, 1.0));
        return;
    }

    let uv = jittered_screen_uv(gid.xy);
    let view = view_ray(uv);
    let origin_p = -atmo.planet_center_radius.xyz;
    let cam_r = length(origin_p);

    let r_inner = bottom_r + cloud_base;
    let r_outer = bottom_r + cloud_top;
    let hit_outer = atmo_intersect_sphere(origin_p, view, vec3<f32>(0.0), r_outer);
    if (hit_outer.y <= 0.0) {
        textureStore(hdr_out, coord, vec4<f32>(bg, 1.0));
        return;
    }

    let hit_inner = atmo_intersect_sphere(origin_p, view, vec3<f32>(0.0), r_inner);
    var t_start = max(hit_outer.x, 0.0);
    var t_end = hit_outer.y;

    if (cam_r < r_inner) {
        // Below cloud deck: enter at inner shell exit, leave at outer shell exit.
        t_start = max(hit_inner.y, 0.0);
        t_end = hit_outer.y;
    } else if (cam_r > r_outer) {
        // Above cloud deck (orbit): enter at outer shell near hit.
        t_start = max(hit_outer.x, 0.0);
        t_end = select(hit_outer.y, hit_inner.x, hit_inner.x > 0.0);
    } else {
        // Inside cloud shell.
        t_start = 0.0;
        t_end = select(hit_outer.y, min(hit_outer.y, hit_inner.x), hit_inner.x > 0.0);
    }

    // A below-horizon ray can otherwise reach the far cloud deck through
    // the planet where streamed terrain ends.
    let ground = atmo_intersect_sphere(origin_p, view, vec3<f32>(0.0), bottom_r);
    if (ground.x > 0.0 || (cam_r <= bottom_r && dot(origin_p,view) < 0.0)) {
        t_end = min(t_end, max(ground.x, 0.0));
    }

    // Terrain occlusion: never draw clouds in front of closer voxel geometry.
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    if (pos_depth.w > 0.0) {
        t_end = min(t_end, pos_depth.w);
    }
    t_end = min(t_end, t_start + MAX_CLOUD_MARCH_DIST);

    if (t_end <= t_start + 1.0) {
        textureStore(hdr_out, coord, vec4<f32>(bg, 1.0));
        return;
    }

    let steps = clamp(params.cloud_steps, 16u, 64u);
    let dt = (t_end - t_start) / f32(steps);
    let jitter = stbn_scalar(gid.xy, params.frame_index, 7u);
    let sun = sun_dir();
    let cos_theta = clamp(dot(view, sun), -1.0, 1.0);
    let solar = atmo.solar_irradiance_alt.rgb;
    let sun_step_len = (cloud_top - cloud_base) / (f32(SUN_MARCH_STEPS) * 1.6);

    var transmittance = 1.0;
    var light_accum = vec3<f32>(0.0);
    var t = t_start + jitter * dt;
    var empty_streak = 0u;

    for (var i = 0u; i < steps; i += 1u) {
        if (transmittance < 0.02 || t >= t_end) {
            break;
        }
        let step_mul = select(1.0, 2.5, empty_streak >= 3u);
        let p = origin_p + view * t;
        let density = sample_cloud_density_ex(p, bottom_r, cloud_base, cloud_top, empty_streak < 3u);
        if (density <= 1e-4) {
            empty_streak += 1u;
            t += dt * step_mul;
            continue;
        }
        // Entering a cloud from coarse empty-space march: step back onto exact edge.
        if (empty_streak >= 3u) {
            empty_streak = 0u;
            t = max(t - dt * 1.5, t_start);
            continue;
        }
        empty_streak = 0u;

        // 5-step coarse shadow march toward the sun (detail erosion omitted for speed).
        var sun_tau = 0.0;
        for (var s = 0u; s < 5u; s += 1u) {
            let sp = p + sun * (sun_step_len * (f32(s) + 0.5));
            sun_tau += sample_cloud_density_ex(sp, bottom_r, cloud_base, cloud_top, false)
                * sun_step_len * CLOUD_EXTINCTION;
        }

        let p_r = length(p);
        let up = p / max(p_r, 1.0);
        let sun_mu = dot(up, sun);
        let t_uv = transmittance_lut_uv(p_r, sun_mu, bottom_r, top_r);
        let sun_trans = textureSampleLevel(transmittance_lut, clamp_sampler, t_uv, 0.0).rgb;
        let sun_vis = smoothstep(-0.08, 0.06, sun_mu);

        let scatter_l = cloud_multi_scatter(sun_tau, cos_theta);
        let h_frac = clamp((p_r - r_inner) / max(r_outer - r_inner, 1.0), 0.0, 1.0);
        // Physically tinted ambient sky + warm ground-bounce lighting on cloud undersides.
        let horizon_glow = mix(vec3<f32>(0.06, 0.07, 0.11), sun_trans * 0.22, 0.45);
        let ambient_sky = mix(horizon_glow, vec3<f32>(0.22, 0.28, 0.40) * sun_trans + vec3<f32>(0.04, 0.06, 0.10), h_frac)
            * max(sun_vis, 0.08);

        let sample_sigma = density * CLOUD_EXTINCTION;
        let step_trans = exp(-sample_sigma * dt);
        let direct_light = solar * sun_trans * sun_vis * scatter_l * 2.2;
        let step_radiance = (direct_light + ambient_sky) * (1.0 - step_trans);

        light_accum += transmittance * step_radiance;
        transmittance *= step_trans;
        t += dt;
    }

    // Softly blend distant cloud edges into the horizon sky via atmospheric distance fade.
    let dist_fade = 1.0 - smoothstep(MAX_CLOUD_MARCH_DIST * 0.55, MAX_CLOUD_MARCH_DIST, t_start);
    let final_trans = mix(1.0, transmittance, dist_fade);
    let composite = bg * final_trans + light_accum * dist_fade;
    textureStore(hdr_out, coord, vec4<f32>(max(composite, vec3<f32>(0.0)), 1.0));
}
