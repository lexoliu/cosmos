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

struct PlanetImpostor {
    rel_center_radius: vec4<f32>,
    albedo_atmosphere: vec4<f32>,
    atmo_tint_density: vec4<f32>,
}

struct CelestialComposite {
    color: vec3<f32>,
    /// `1.0` when a solid moon/planet disc occults background stars.
    occluded: f32,
    /// Soft atmospheric moonlight aureole visible at twilight/night.
    moon_halo: vec3<f32>,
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

/// Fast bit-mixed 3D integer hash in `[0, 1)` for procedural lunar surface relief.
fn atmo_hash3(cell: vec3<i32>) -> f32 {
    var h = (u32(cell.x) * 0x9E3779B1u)
        ^ (u32(cell.y) * 0x85EBCA77u)
        ^ (u32(cell.z) * 0xC2B2AE3Du);
    h = (h ^ (h >> 16u)) * 0x45D9F3Bu;
    h = h ^ (h >> 16u);
    return f32(h & 0x00FFFFFFu) / 16777216.0;
}

fn atmo_noise3(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);

    let n000 = atmo_hash3(i + vec3<i32>(0, 0, 0));
    let n100 = atmo_hash3(i + vec3<i32>(1, 0, 0));
    let n010 = atmo_hash3(i + vec3<i32>(0, 1, 0));
    let n110 = atmo_hash3(i + vec3<i32>(1, 1, 0));
    let n001 = atmo_hash3(i + vec3<i32>(0, 0, 1));
    let n101 = atmo_hash3(i + vec3<i32>(1, 0, 1));
    let n011 = atmo_hash3(i + vec3<i32>(0, 1, 1));
    let n111 = atmo_hash3(i + vec3<i32>(1, 1, 1));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

/// Procedural 3D lunar surface reflectance: dark basaltic maria (seas), bright
/// anorthositic highlands, and multi-scale impact craters with ejecta rims.
fn lunar_surface_albedo(base_albedo: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let maria_field = atmo_noise3(normal * 2.4 + vec3<f32>(3.7, 1.9, 5.1)) * 0.60
        + atmo_noise3(normal * 5.2 + vec3<f32>(11.3, 7.1, 2.9)) * 0.40;
    let is_mare = 1.0 - smoothstep(0.42, 0.58, maria_field);

    // Impact craters: sharp circular-like dark basins with bright raised rims.
    let c1 = abs(atmo_noise3(normal * 9.5 + vec3<f32>(17.1, 4.3, 8.9)) * 2.0 - 1.0);
    let c2 = abs(atmo_noise3(normal * 22.0 + vec3<f32>(29.3, 13.7, 6.1)) * 2.0 - 1.0);
    let crater_floor = (1.0 - smoothstep(0.06, 0.22, c1)) * 0.22
        + (1.0 - smoothstep(0.05, 0.18, c2)) * 0.14;
    let crater_rim = smoothstep(0.18, 0.28, c1) * (1.0 - smoothstep(0.28, 0.42, c1)) * 0.22;

    let fine_regolith = atmo_noise3(normal * 36.0 + vec3<f32>(5.3, 19.7, 11.1));
    let mare_col = base_albedo * vec3<f32>(0.32, 0.34, 0.38);
    let highland_col = base_albedo * vec3<f32>(1.10, 1.11, 1.12);
    let surface = mix(highland_col, mare_col, is_mare);
    let mod_v = (1.0 - crater_floor + crater_rim) * mix(0.86, 1.14, fine_regolith);
    return surface * clamp(mod_v, 0.28, 1.32);
}

/// Evaluate distant planet and moon spheres beyond the 4 km voxel horizon.
fn composite_planet_impostors(view: vec3<f32>, bg_celestial: vec3<f32>) -> CelestialComposite {
    let count = arrayLength(&planet_impostors);
    let sun = sun_dir();
    let solar = atmo.solar_irradiance_alt.rgb;
    let has_atmo = atmo.wind_and_flags.w >= 0.5;

    var nearest_t = 1e30;
    var planet_color = bg_celestial;
    var hit_planet = false;
    var halo_accum = vec3<f32>(0.0);
    var moon_halo = vec3<f32>(0.0);

    for (var i = 0u; i < count; i += 1u) {
        let impostor = planet_impostors[i];
        let radius = impostor.rel_center_radius.w;
        if (radius <= 0.0) {
            continue;
        }
        let center = impostor.rel_center_radius.xyz;
        let atmo_height = impostor.albedo_atmosphere.w;
        let atmo_intensity = impostor.atmo_tint_density.w;
        let is_airless_moon = atmo_height <= 0.0 && atmo_intensity <= 0.01;
        let outer_radius = radius + atmo_height;

        // Atmospheric moonlight aureole around an illuminated airless moon at night.
        if (is_airless_moon && has_atmo) {
            let center_len = length(center);
            if (center_len > 1.0) {
                let moon_dir = center / center_len;
                let cos_m = max(dot(view, moon_dir), 0.0);
                // Illuminated phase fraction (0 = New Moon, 0.5 = Quarter, 1 = Full Moon).
                let lit_fraction = clamp(0.5 * (1.0 - dot(moon_dir, sun)), 0.0, 1.0);
                // Soft inner corona + subtle atmospheric night glow scaled by lunar phase.
                let inner_corona = pow(cos_m, 220.0) * 0.055;
                let wide_glow = pow(cos_m, 18.0) * 0.0065;
                moon_halo += vec3<f32>(0.68, 0.78, 0.98) * (inner_corona + wide_glow) * lit_fraction;
            }
        }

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
            let view_cos = max(dot(normal, -view), 0.0);
            let albedo = impostor.albedo_atmosphere.rgb;

            if (is_airless_moon) {
                // Airless lunar surface: maria/highlands/craters + Lommel-Seeliger
                // regolith scattering (scaled cleanly by solar elevation to avoid
                // over-brightening crescent rims) + subtle blue-grey earthshine.
                let regolith = lunar_surface_albedo(albedo, normal);
                let mu0 = max(sun_cos, 0.0);
                let lommel_seeliger = select(0.0, mu0 / max(mu0 + 0.65 * view_cos, 0.25), mu0 > 0.0);
                let terminator = smoothstep(-0.03, 0.14, sun_cos);
                let lit_phase = mix(mu0, lommel_seeliger * sqrt(mu0), 0.60) * terminator;
                let lunar_silver = vec3<f32>(0.92, 0.96, 1.04);
                let earthshine = regolith * vec3<f32>(0.005, 0.008, 0.013);
                planet_color = regolith * lunar_silver * (solar * 0.22 * lit_phase) + earthshine;
            } else {
                // Atmospheric planet sphere: Lambertian terminator + Fresnel atmosphere rim.
                let phase = max(sun_cos, 0.0);
                let terminator = smoothstep(-0.12, 0.22, sun_cos);
                let lit_surface = albedo * (solar * 0.45 * phase + vec3<f32>(0.004));
                let fresnel = pow(1.0 - view_cos, 3.2);
                let atmo_tint = impostor.atmo_tint_density.rgb;
                let rim = atmo_tint * atmo_intensity * fresnel * (0.10 + 0.90 * terminator);
                planet_color = lit_surface + rim;
            }
        } else if (atmo_height > 0.0 && outer_hit.y > 0.0) {
            let t_closest = max(dot(view, center), 0.0);
            let closest = view * t_closest - center;
            let dist = length(closest);
            if (dist >= radius && dist < outer_radius && t_closest < nearest_t) {
                let norm = normalize(closest);
                let frac = 1.0 - clamp((dist - radius) / atmo_height, 0.0, 1.0);
                let sun_phase = smoothstep(-0.30, 0.40, dot(norm, sun));
                let atmo_tint = impostor.atmo_tint_density.rgb;
                halo_accum += atmo_tint * atmo_intensity * (frac * frac) * (0.12 + 0.88 * sun_phase);
            }
        }
    }

    if (hit_planet) {
        return CelestialComposite(planet_color + halo_accum, 1.0, moon_halo);
    }
    return CelestialComposite(bg_celestial + halo_accum, 0.0, moon_halo);
}

/// Limb-darkened sun disc radiance before atmospheric transmittance.
fn evaluate_sun_disc(view: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let cos_theta = clamp(dot(view, sun), -1.0, 1.0);
    let cos_outer = 0.9985;
    let cos_inner = 0.9994;
    if (cos_theta <= cos_outer) {
        return vec3<f32>(0.0);
    }
    let solar = atmo.solar_irradiance_alt.rgb;
    if (cos_theta >= cos_inner) {
        let r_frac = sqrt(clamp((1.0 - cos_theta) / (1.0 - cos_inner), 0.0, 1.0));
        let mu_limb = sqrt(max(1.0 - r_frac * r_frac, 0.0));
        let limb = 0.4 + 0.6 * mu_limb;
        return solar * (18.0 * limb);
    }
    let t = (cos_theta - cos_outer) / (cos_inner - cos_outer);
    return solar * (t * t * 4.5);
}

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

/// Integrate Bruneton/Hillaire atmosphere along `view` using the precomputed
/// 256x64 transmittance LUT and 32x32 multi-scattering LUT.
fn evaluate_atmosphere_sky(
    view: vec3<f32>,
    stars: vec3<f32>,
    celestials: CelestialComposite,
) -> vec3<f32> {
    let visible_stars = stars * (1.0 - celestials.occluded);
    if (atmo.wind_and_flags.w < 0.5 || atmo.rayleigh_scattering.w <= 1e-6) {
        return visible_stars + celestials.color;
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
        return visible_stars + celestials.color;
    }

    let t_start = max(atmo_hit.x, 0.0);
    let ground_hit = atmo_intersect_sphere(origin_p, view, vec3<f32>(0.0), bottom_r);
    let hits_ground = ground_hit.x > 0.0;
    let t_end = select(atmo_hit.y, min(atmo_hit.y, ground_hit.x), hits_ground);
    if (t_end <= t_start) {
        return visible_stars + celestials.color;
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
        let sigma_t = max(atmo_extinction_from_density(dens, atmo), vec3<f32>(1e-7));

        let t_uv = transmittance_lut_uv(r, sun_mu, bottom_r, top_r);
        let sun_trans = textureSampleLevel(transmittance_lut, linear_sampler, t_uv, 0.0).rgb;
        // Smooth geometric planet-shadow terminator eliminates discrete 24-step
        // concentric rings in the twilight and night sky.
        let r_ratio = min(bottom_r / max(r, bottom_r), 1.0);
        let horizon_mu = -sqrt(max(1.0 - r_ratio * r_ratio, 0.0));
        let sun_vis = smoothstep(horizon_mu - 0.04, horizon_mu + 0.04, sun_mu);
        let ms_vis = smoothstep(horizon_mu - 0.14, horizon_mu + 0.06, sun_mu);

        let ms_uv = multiscatter_lut_uv(r, sun_mu, bottom_r, top_r);
        let psi_ms = textureSampleLevel(multiscatter_lut, linear_sampler, ms_uv, 0.0).rgb * ms_vis;

        let scatter = (sigma_r * phase_r + sigma_m * phase_m) * sun_trans * sun_vis
            + (sigma_r + sigma_m) * psi_ms;
        let step_trans = exp(-sigma_t * dt);
        let integ = (vec3<f32>(1.0) - step_trans) / sigma_t;

        inscatter += transmittance * scatter * solar * integ;
        transmittance *= step_trans;
    }

    var bg_contrib = vec3<f32>(0.0);
    if (!hits_ground) {
        let sky_lum = dot(inscatter, vec3<f32>(0.2126, 0.7152, 0.0722));
        // Stars fade smoothly against bright daylight and emerge richly at twilight & night.
        let star_visibility = exp(-sky_lum * 42.0);
        // Illuminated moons remain subtly visible even in bright twilight, while
        // lunar atmospheric halo emerges naturally after dusk.
        bg_contrib = (visible_stars * star_visibility + celestials.color) * transmittance
            + celestials.moon_halo * star_visibility;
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

    // Deep astronomical midnight airglow floor on planets with atmospheres.
    let night_airglow = select(vec3<f32>(0.0), vec3<f32>(0.0008, 0.0014, 0.0036), cam_r < top_r);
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
