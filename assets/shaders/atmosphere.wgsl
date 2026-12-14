// Bruneton/Hillaire atmosphere, temporal 3D froxel aerial perspective,
// deterministic 1024^2 starfield cubemap with scintillation, and distant
// planet/moon spheres with phase illumination and atmosphere rim glow.
//
// For sky pixels (`pos_depth.w <= 0.0`):
//   1. Samples the seeded 1024^2 starfield cubemap with altitude-dependent
//      atmospheric scintillation and transmittance extinction.
//   2. Composites distant planets and moons with phase illumination and rim glow.
//   3. Evaluates the limb-darkened sun disc attenuated by the transmittance LUT.
//   4. Integrates single + multi-scattered atmospheric radiance along the view
//      ray using the 256x64 transmittance and 32x32 multi-scattering LUTs.
//
// For surface pixels (`pos_depth.w > 0.0`):
//   Trilinearly samples the 160x90x64 temporal froxel volume to apply exact
//   transmittance and inscattered aerial perspective across the 4 km horizon.

//!include "common/types.wgsl"

struct PlanetImpostor {
    rel_center_radius: vec4<f32>,
    albedo_atmosphere: vec4<f32>,
    atmo_tint_density: vec4<f32>,
}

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

/// Evaluate distant planet and moon spheres beyond the 4 km voxel horizon.
fn composite_planet_impostors(view: vec3<f32>, bg_celestial: vec3<f32>) -> vec3<f32> {
    let count = arrayLength(&planet_impostors);
    let sun = sun_dir();
    let solar = atmo.solar_irradiance_alt.rgb;

    var nearest_t = 1e30;
    var planet_color = bg_celestial;
    var hit_planet = false;
    var halo_accum = vec3<f32>(0.0);

    for (var i = 0u; i < count; i += 1u) {
        let impostor = planet_impostors[i];
        let radius = impostor.rel_center_radius.w;
        if (radius <= 0.0) {
            continue;
        }
        let center = impostor.rel_center_radius.xyz;
        let atmo_height = impostor.albedo_atmosphere.w;
        let outer_radius = radius + atmo_height;

        let outer_hit = atmo_intersect_sphere(vec3<f32>(0.0), view, center, outer_radius);
        if (outer_hit.y <= 0.0) {
            continue;
        }

        let solid_hit = atmo_intersect_sphere(vec3<f32>(0.0), view, center, radius);
        if (solid_hit.x > 0.0 && solid_hit.x < nearest_t) {
            nearest_t = solid_hit.x;
            hit_planet = true;

            let hit_pos = view * solid_hit.x;
            let normal = normalize(hit_pos - center);
            let sun_cos = dot(normal, sun);
            // Crescent / gibbous phase illumination with soft terminator.
            let phase = max(sun_cos, 0.0);
            let terminator = smoothstep(-0.12, 0.22, sun_cos);

            let albedo = impostor.albedo_atmosphere.rgb;
            let lit_surface = albedo * (solar * 0.45 * phase + vec3<f32>(0.004));

            let view_cos = max(dot(normal, -view), 0.0);
            let fresnel = pow(1.0 - view_cos, 3.2);
            let atmo_tint = impostor.atmo_tint_density.rgb;
            let atmo_intensity = impostor.atmo_tint_density.w;
            let rim = atmo_tint * atmo_intensity * fresnel * (0.10 + 0.90 * terminator);

            planet_color = lit_surface + rim;
        } else if (atmo_height > 0.0 && outer_hit.y > 0.0) {
            let t_closest = max(dot(view, center), 0.0);
            let closest = view * t_closest - center;
            let dist = length(closest);
            if (dist >= radius && dist < outer_radius && t_closest < nearest_t) {
                let norm = normalize(closest);
                let frac = 1.0 - clamp((dist - radius) / atmo_height, 0.0, 1.0);
                let sun_phase = smoothstep(-0.30, 0.40, dot(norm, sun));
                let atmo_tint = impostor.atmo_tint_density.rgb;
                let atmo_intensity = impostor.atmo_tint_density.w;
                halo_accum += atmo_tint * atmo_intensity * (frac * frac) * (0.12 + 0.88 * sun_phase);
            }
        }
    }

    if (hit_planet) {
        return planet_color + halo_accum;
    }
    return bg_celestial + halo_accum;
}

/// Limb-darkened sun disc radiance before atmospheric transmittance.
fn evaluate_sun_disc(view: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let cos_theta = clamp(dot(view, sun), -1.0, 1.0);
    // Physical solar angular radius ~0.53 deg (expanded slightly for crisp sampling).
    let cos_outer = 0.9985;
    let cos_inner = 0.9994;
    if (cos_theta <= cos_outer) {
        return vec3<f32>(0.0);
    }
    let solar = atmo.solar_irradiance_alt.rgb;
    if (cos_theta >= cos_inner) {
        // Eddington limb darkening across the solar disc.
        let r_frac = sqrt(clamp((1.0 - cos_theta) / (1.0 - cos_inner), 0.0, 1.0));
        let mu_limb = sqrt(max(1.0 - r_frac * r_frac, 0.0));
        let limb = 0.4 + 0.6 * mu_limb;
        return solar * (18.0 * limb);
    }
    let t = (cos_theta - cos_outer) / (cos_inner - cos_outer);
    return solar * (t * t * 4.5);
}

/// Evaluate seeded starfield cubemap with altitude-dependent scintillation.
fn sample_stars(view: vec3<f32>) -> vec3<f32> {
    let raw = textureSampleLevel(starfield_cube, linear_sampler, view, 0.0).rgb;
    // Scintillation amplitude decays exponentially with altitude (zero in space).
    let has_atmo = atmo.wind_and_flags.w;
    let h_r = max(atmo.atmo_radii_scales.y, 1.0);
    let alt = max(atmo.solar_irradiance_alt.w, 0.0);
    let scint_amp = 0.28 * has_atmo * exp(-alt / h_r);
    let phase = dot(floor(view * 512.0), vec3<f32>(12.9898, 78.233, 37.719));
    let twinkle = 1.0 + scint_amp * sin(params.time_s * 6.0 + phase);
    return raw * max(twinkle, 0.25);
}

/// Integrate Bruneton/Hillaire atmosphere along `view` using the precomputed
/// 256x64 transmittance LUT and 32x32 multi-scattering LUT.
fn evaluate_atmosphere_sky(
    view: vec3<f32>,
    stars: vec3<f32>,
    bright_celestials: vec3<f32>,
) -> vec3<f32> {
    if (atmo.wind_and_flags.w < 0.5 || atmo.rayleigh_scattering.w <= 1e-6) {
        return stars + bright_celestials;
    }

    let planet_center = atmo.planet_center_radius.xyz;
    let bottom_r = max(atmo.planet_center_radius.w, 1.0);
    let top_r = max(atmo.atmo_radii_scales.x, bottom_r + 1.0);
    var origin_p = -planet_center;
    let raw_r = length(origin_p);
    let cam_up = select(vec3<f32>(0.0, 1.0, 0.0), origin_p / raw_r, raw_r > 1e-4);
    let cam_r = max(raw_r, bottom_r + 1.0);
    origin_p = cam_up * cam_r;

    let atmo_hit = atmo_intersect_sphere(origin_p, view, vec3<f32>(0.0), top_r);
    if (atmo_hit.y <= 0.0) {
        return stars + bright_celestials;
    }

    let t_start = max(atmo_hit.x, 0.0);
    let ground_hit = atmo_intersect_sphere(origin_p, view, vec3<f32>(0.0), bottom_r);
    let hits_ground = ground_hit.x > 0.0;
    let t_end = select(atmo_hit.y, min(atmo_hit.y, ground_hit.x), hits_ground);
    if (t_end <= t_start) {
        return stars + bright_celestials;
    }

    let sun = sun_dir();
    let cos_theta = clamp(dot(view, sun), -1.0, 1.0);
    let phase_r = rayleigh_phase(cos_theta);
    let phase_m = henyey_greenstein(cos_theta, atmo.atmo_radii_scales.w);
    let solar = atmo.solar_irradiance_alt.rgb;

    let dt = (t_end - t_start) / f32(SKY_MARCH_STEPS);
    var inscatter = vec3<f32>(0.0);
    var transmittance = vec3<f32>(1.0);

    for (var i = 0u; i < SKY_MARCH_STEPS; i += 1u) {
        let t = t_start + (f32(i) + 0.5) * dt;
        let p = origin_p + view * t;
        let r = length(p);
        let alt = max(r - bottom_r, 0.0);
        let up = p / max(r, 1e-4);
        let sun_mu = dot(up, sun);

        let dens = atmo_density_at(alt, atmo);
        let sigma_r = atmo.rayleigh_scattering.rgb * dens.x;
        let sigma_m = atmo.mie_scattering_extinction.rgb * dens.y;
        let sigma_t = max(atmo_extinction_at(alt, atmo), vec3<f32>(1e-7));

        let t_uv = transmittance_lut_uv(r, sun_mu, bottom_r, top_r);
        let sun_trans = textureSampleLevel(transmittance_lut, linear_sampler, t_uv, 0.0).rgb;
        let sun_ground = atmo_intersect_sphere(p, sun, vec3<f32>(0.0), bottom_r);
        let sun_vis = select(1.0, 0.0, sun_ground.x > 0.0);

        let ms_uv = multiscatter_lut_uv(r, sun_mu, bottom_r, top_r);
        let psi_ms = textureSampleLevel(multiscatter_lut, linear_sampler, ms_uv, 0.0).rgb;

        let scatter = (sigma_r * phase_r + sigma_m * phase_m) * sun_trans * sun_vis
            + (sigma_r + sigma_m) * psi_ms;
        let step_trans = exp(-sigma_t * dt);
        let integ = (vec3<f32>(1.0) - step_trans) / sigma_t;

        inscatter += transmittance * scatter * solar * integ;
        transmittance *= step_trans;
    }

    // If the view ray misses the planet surface, attenuate celestial background
    // (stars, planets, limb-darkened sun disc) by path transmittance, and
    // suppress faint stars against daytime atmospheric scattering luminance so
    // stars vanish naturally in broad daylight and emerge at twilight/night/orbit.
    var bg_contrib = vec3<f32>(0.0);
    if (!hits_ground) {
        let sky_lum = dot(inscatter, vec3<f32>(0.2126, 0.7152, 0.0722));
        let star_visibility = exp(-sky_lum * 45.0);
        bg_contrib = (stars * star_visibility + bright_celestials) * transmittance;
    } else {
        let hit_p = origin_p + view * t_end;
        let hit_up = normalize(hit_p);
        let sun_mu = dot(hit_up, sun);
        let t_uv = transmittance_lut_uv(bottom_r, sun_mu, bottom_r, top_r);
        let sun_trans = textureSampleLevel(transmittance_lut, linear_sampler, t_uv, 0.0).rgb;
        let ground_bounce = vec3<f32>(atmo.ozone_absorption_ground.w / SKY_PI)
            * max(sun_mu, 0.0)
            * sun_trans
            * solar
            * 0.25;
        bg_contrib = ground_bounce * transmittance;
    }

    // Gentle astronomical twilight floor when on a planet with atmosphere.
    let night_airglow = select(vec3<f32>(0.0), vec3<f32>(0.002, 0.003, 0.006), cam_r < top_r);
    return max(inscatter + bg_contrib + night_airglow, vec3<f32>(0.0));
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
        let sun_disc = evaluate_sun_disc(view, sun_dir());
        let bright_celestials = composite_planet_impostors(view, sun_disc);
        let color = evaluate_atmosphere_sky(view, stars, bright_celestials);
        textureStore(hdr_out, coord, vec4<f32>(color, 1.0));
        return;
    }

    let surface = hdr_sample.rgb;
    if (atmo.wind_and_flags.w < 0.5 || atmo.rayleigh_scattering.w <= 1e-6) {
        textureStore(hdr_out, coord, vec4<f32>(surface, 1.0));
        return;
    }

    // Sample the 160x90x64 temporal froxel volume for distance-accurate
    // aerial perspective and transmittance across the 4 km voxel horizon,
    // smoothly ramping in over 0..3 m so close-up blocks stay razor crisp.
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
