// Built-in REFERENCE_MODE compute path tracer.
//
// Shares the real-time S64 scene traversal (`common/scene.wgsl`), material
// optical palette (`common/material.wgsl`), Cook-Torrance GGX BRDF
// (`common/brdf.wgsl`), camera basis (`common/camera.wgsl`), procedural
// surface detail (`common/noise.wgsl`), and analytical sky/aerial perspective
// (`common/sky.wgsl`).
//
// Bypasses all real-time approximations (no half-resolution GI/reflection, no
// spatial denoiser, no temporal reprojection, no DRS/upscaling, no bloom or
// stateful eye adaptation). Evaluates unbiased multi-bounce path transport
// using Next Event Estimation (NEE) toward the solar disc combined with BSDF
// importance sampling via Veach Multiple Importance Sampling (MIS) and
// progressive f32 linear-HDR radiance accumulation.

//!include "common/types.wgsl"

/// Compile-time specialization toggle for reference path-tracing mode (spec 05).
override REFERENCE_MODE: bool = true;

struct ReferenceParams {
    /// Maximum indirect bounce depth (0 = direct + emission only, default 8).
    max_bounces: u32,
    /// First sample index accumulated in this dispatch.
    sample_index: u32,
    /// Number of samples traced per pixel in this dispatch.
    samples_per_dispatch: u32,
    /// Total target sample count across all dispatches (used for stratification).
    total_samples: u32,
    /// Deterministic base seed.
    seed: u32,
    /// Non-zero applies aerial perspective extinction + in-scatter on primary hits.
    enable_aerial_perspective: u32,
    _pad0: u32,
    _pad1: u32,
}

struct PlanetImpostor {
    rel_center_radius: vec4<f32>,
    albedo_atmosphere: vec4<f32>,
    atmo_tint_density: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var<uniform> ref_params: ReferenceParams;
/// Progressive linear-HDR accumulation buffer: rgb = radiance sum, a = sample count.
@group(0) @binding(3) var<storage, read_write> accum_radiance: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> planet_impostors: array<PlanetImpostor>;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
@group(0) @binding(5) var<uniform> atmo: AtmosphereParams;
@group(0) @binding(6) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(7) var multiscatter_lut: texture_2d<f32>;
@group(0) @binding(8) var linear_sampler: sampler;
//!include "common/material.wgsl"
//!include "common/noise.wgsl"
//!include "common/brdf.wgsl"
//!include "common/sss.wgsl"
//!include "common/water.wgsl"
//!include "procedural_tex.wgsl"

const PRIMARY_MAX_DISTANCE: f32 = 4096.0;
const SECONDARY_MAX_DISTANCE: f32 = 256.0;

/// PCG-XSH-RR step for deterministic, artifact-free per-sample randomness.
fn pcg_next(state: ptr<function, u32>) -> u32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand_f32(state: ptr<function, u32>) -> f32 {
    return f32(pcg_next(state) >> 8u) * (1.0 / 16777216.0);
}

fn rand_vec2(state: ptr<function, u32>) -> vec2<f32> {
    return vec2<f32>(rand_f32(state), rand_f32(state));
}

fn seed_rng(pixel: vec2<u32>, sample_idx: u32, user_seed: u32) -> u32 {
    var s = pixel.x * 1973u ^ pixel.y * 9277u ^ sample_idx * 26699u ^ user_seed * 911u ^ 0xA511E9B3u;
    let _warm = pcg_next(&s);
    return s;
}

fn intersect_sphere_ref(dir: vec3<f32>, center: vec3<f32>, radius: f32) -> vec2<f32> {
    let b = dot(dir, center);
    let c = dot(center, center) - radius * radius;
    let disc = b * b - c;
    if (disc < 0.0) {
        return vec2<f32>(-1.0, -1.0);
    }
    let root = sqrt(disc);
    return vec2<f32>(b - root, b + root);
}

fn composite_planet_impostors_ref(view: vec3<f32>, bg_sky: vec3<f32>) -> vec3<f32> {
    let count = arrayLength(&planet_impostors);
    let sun = sun_dir();

    var nearest_t = 1e30;
    var planet_color = bg_sky;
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

        let outer_hit = intersect_sphere_ref(view, center, outer_radius);
        if (outer_hit.y <= 0.0) {
            continue;
        }

        let solid_hit = intersect_sphere_ref(view, center, radius);
        if (solid_hit.x > 0.0 && solid_hit.x < nearest_t) {
            nearest_t = solid_hit.x;
            hit_planet = true;

            let hit_pos = view * solid_hit.x;
            let normal = normalize(hit_pos - center);
            let sun_cos = dot(normal, sun);
            let phase = max(sun_cos, 0.0);
            let terminator = smoothstep(-0.15, 0.25, sun_cos);

            let albedo = impostor.albedo_atmosphere.rgb;
            let lit_surface = albedo * (SUN_TINT * 0.9 * phase + vec3<f32>(0.015));

            let view_cos = max(dot(normal, -view), 0.0);
            let fresnel = pow(1.0 - view_cos, 3.0);
            let atmo_tint = impostor.atmo_tint_density.rgb;
            let atmo_intensity = impostor.atmo_tint_density.w;
            let rim = atmo_tint * atmo_intensity * fresnel * (0.15 + 0.85 * terminator);

            planet_color = lit_surface + rim;
        } else if (atmo_height > 0.0 && outer_hit.y > 0.0) {
            let t_closest = max(dot(view, center), 0.0);
            let closest = view * t_closest - center;
            let dist = length(closest);
            if (dist >= radius && dist < outer_radius && t_closest < nearest_t) {
                let norm = normalize(closest);
                let frac = 1.0 - clamp((dist - radius) / atmo_height, 0.0, 1.0);
                let sun_phase = smoothstep(-0.3, 0.4, dot(norm, sun));
                let atmo_tint = impostor.atmo_tint_density.rgb;
                let atmo_intensity = impostor.atmo_tint_density.w;
                halo_accum += atmo_tint * atmo_intensity * (frac * frac) * (0.15 + 0.85 * sun_phase);
            }
        }
    }

    if (hit_planet) {
        return planet_color + halo_accum;
    }
    return bg_sky + halo_accum;
}

/// Uniform direction sample inside the solar disc cone around `sun`.
fn sample_sun_cone(sun: vec3<f32>, cos_theta_max: f32, u: vec2<f32>) -> vec3<f32> {
    let cos_theta = mix(cos_theta_max, 1.0, u.x);
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let phi = TAU_BRDF * u.y;
    let basis = basis_around(sun);
    return normalize(
        basis[0] * (sin_theta * cos(phi))
        + basis[1] * (sin_theta * sin(phi))
        + sun * cos_theta,
    );
}

/// Specular lobe selection probability for mixed GGX + Lambert importance sampling.
fn specular_lobe_probability(
    n: vec3<f32>,
    v: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    f0: vec3<f32>,
) -> f32 {
    if (metallic >= 0.999) {
        return 1.0;
    }
    let f_view = F_Schlick(max(dot(n, v), 0.0), f0);
    let spec_weight = max(max(f_view.r, f_view.g), f_view.b);
    let diff_weight = (1.0 - metallic) * max(max(albedo.r, albedo.g), albedo.b);
    return clamp(spec_weight / max(spec_weight + diff_weight, 1e-4), 0.1, 0.95);
}

/// Combined directional PDF for the two-lobe GGX + cosine-hemisphere BSDF sampler.
fn eval_bsdf_pdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    roughness: f32,
    spec_prob: f32,
) -> f32 {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return 0.0;
    }
    let pdf_diff = n_dot_l * INV_PI;
    let pdf_spec = pdf_ggx_reflection(n, v, l, roughness);
    return spec_prob * pdf_spec + (1.0 - spec_prob) * pdf_diff;
}

fn sanitize_radiance(c: vec3<f32>) -> vec3<f32> {
    let rx = select(0.0, max(c.x, 0.0), c.x >= 0.0 && c.x < 1e6);
    let ry = select(0.0, max(c.y, 0.0), c.y >= 0.0 && c.y < 1e6);
    let rz = select(0.0, max(c.z, 0.0), c.z >= 0.0 && c.z < 1e6);
    return vec3<f32>(rx, ry, rz);
}

const REF_SKY_MARCH_STEPS: u32 = 24u;

fn evaluate_sun_disc_ref(view: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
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

fn evaluate_atmosphere_sky_ref(view: vec3<f32>, bright_celestials: vec3<f32>) -> vec3<f32> {
    if (atmo.wind_and_flags.w < 0.5 || atmo.rayleigh_scattering.w <= 1e-6) {
        return bright_celestials;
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
        return bright_celestials;
    }

    let t_start = max(atmo_hit.x, 0.0);
    let ground_hit = atmo_intersect_sphere(origin_p, view, vec3<f32>(0.0), bottom_r);
    let hits_ground = ground_hit.x > 0.0;
    let t_end = select(atmo_hit.y, min(atmo_hit.y, ground_hit.x), hits_ground);
    if (t_end <= t_start) {
        return bright_celestials;
    }

    let sun = sun_dir();
    let cos_theta = clamp(dot(view, sun), -1.0, 1.0);
    let phase_r = rayleigh_phase(cos_theta);
    let phase_m = henyey_greenstein(cos_theta, atmo.atmo_radii_scales.w);
    let solar = atmo.solar_irradiance_alt.rgb;

    let dt = (t_end - t_start) / f32(REF_SKY_MARCH_STEPS);
    var inscatter = vec3<f32>(0.0);
    var transmittance = vec3<f32>(1.0);

    for (var i = 0u; i < REF_SKY_MARCH_STEPS; i += 1u) {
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

    var bg_contrib = vec3<f32>(0.0);
    if (!hits_ground) {
        bg_contrib = bright_celestials * transmittance;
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

    let night_airglow = select(vec3<f32>(0.0), vec3<f32>(0.002, 0.003, 0.006), cam_r < top_r);
    return max(inscatter + bg_contrib + night_airglow, vec3<f32>(0.0));
}

fn trace_path(pixel: vec2<u32>, sample_idx: u32) -> vec3<f32> {
    var rng = seed_rng(pixel, sample_idx, ref_params.seed);

    // Sub-pixel jitter for multi-spp anti-aliasing; exact pixel centre for 1-spp probes.
    let jitter = select(vec2<f32>(0.5, 0.5), rand_vec2(&rng), ref_params.total_samples > 1u);
    let uv = vec2<f32>(
        (f32(pixel.x) + jitter.x) / f32(params.width),
        (f32(pixel.y) + jitter.y) / f32(params.height),
    );

    let sun = sun_dir();
    let sun_irradiance = params.solar;
    let cos_sun_max = cos(SUN_DISC_ANGULAR_RADIUS);
    let sun_solid_angle = max(TAU_BRDF * (1.0 - cos_sun_max), 1e-6);
    let pdf_sun = 1.0 / sun_solid_angle;

    var ray_origin = camera_origin();
    var ray_dir = view_ray(uv);
    let primary_dir = ray_dir;

    var throughput = vec3<f32>(1.0);
    var radiance = vec3<f32>(0.0);
    var primary_distance = -1.0;
    var prev_bsdf_pdf = 0.0;
    let submerged_camera = is_liquid_water(sample_scene(scene_camera_voxel()).material);
    var submerged = submerged_camera;
    var beam_visibility = vec3<f32>(0.0);
    if (submerged_camera) {
        beam_visibility = trace_shadow_transmittance(ray_origin, sun, MAX_WATER_TRACE_DIST);
    }

    let max_bounces = select(0u, ref_params.max_bounces, REFERENCE_MODE);

    for (var bounce = 0u; bounce <= max_bounces; bounce += 1u) {
        let max_dist = select(SECONDARY_MAX_DISTANCE, PRIMARY_MAX_DISTANCE, bounce == 0u);
        var hit: RayHit;
        if (submerged) {
            hit = trace_water_medium(ray_origin, ray_dir, min(MAX_WATER_TRACE_DIST, max_dist));
            let up = radial_up_at(ray_origin);
            let segment = water_segment(hit.distance, ray_dir, up, refracted_sun(up, sun), beam_visibility);
            radiance += throughput * segment.scatter;
            throughput *= segment.transmission;
            if (!hit.hit) {
                break;
            }
        } else {
            hit = trace_scene(ray_origin, ray_dir, max_dist);
        }

        if (!hit.hit) {
            if (bounce == 0u) {
                if (atmo.planet_center_radius.w > 0.0) {
                    let sun_disc = evaluate_sun_disc_ref(ray_dir, sun);
                    let bright_celestials = composite_planet_impostors_ref(ray_dir, sun_disc);
                    radiance += throughput * evaluate_atmosphere_sky_ref(ray_dir, bright_celestials);
                } else {
                    let sky = sky_radiance(ray_dir);
                    radiance += throughput * composite_planet_impostors_ref(ray_dir, sky);
                }
            } else {
                // Diffuse/Rayleigh/Mie sky dome is sampled via BSDF directly.
                radiance += throughput * sky_radiance_indirect(ray_dir);
                // If the BSDF-sampled ray lands inside the solar disc, combine with
                // NEE using Veach MIS to keep glossy sun reflections unbiased and
                // free of double-counting.
                if (dot(ray_dir, sun) >= cos_sun_max && prev_bsdf_pdf > 0.0) {
                    let mis_bsdf = power_heuristic(prev_bsdf_pdf, pdf_sun);
                    let sun_disc_radiance = sun_irradiance / sun_solid_angle;
                    radiance += throughput * sun_disc_radiance * mis_bsdf;
                }
            }
            break;
        }

        // Guard against rays originating inside solid matter (zero hit normal).
        let raw_normal = vec3<f32>(hit.normal.x, hit.normal.y, hit.normal.z);
        if (dot(raw_normal, raw_normal) < 0.5) {
            break;
        }
        let geometric = normalize(raw_normal);

        if (bounce == 0u) {
            primary_distance = hit.distance;
        }

        let hit_pos = ray_origin + ray_dir * hit.distance;
        let material = hit.material;
        if (is_liquid_water(material) || (submerged && material == 0u)) {
            // Sample the two delta lobes in proportion to their Fresnel weights.
            // Total internal reflection leaves the medium unchanged.
            let up = radial_up_at(hit_pos);
            let face = water_normal(hit_pos, geometric, up, ray_dir);
            let n1 = select(IOR_AIR, IOR_WATER, submerged);
            let n2 = select(IOR_WATER, IOR_AIR, submerged);
            let f = fresnel_dielectric_exact(dot(-ray_dir, face), n1, n2);
            let transmit = f < 1.0 && rand_f32(&rng) >= f;
            var outgoing = reflect(ray_dir, face);
            if (transmit) {
                outgoing = refract(ray_dir, face, n1 / n2);
                if (!submerged) {
                    beam_visibility = trace_shadow_transmittance(hit_pos + geometric * 0.02, sun, MAX_WATER_TRACE_DIST);
                }
                submerged = !submerged;
            }
            // The geometric face locates the boundary even when the wave slope
            // differs from the grid normal. Never start in the previous cell.
            ray_origin = hit_pos + geometric * select(0.02, -0.02, transmit);
            ray_dir = normalize(outgoing);
            prev_bsdf_pdf = 0.0;
            continue;
        }
        let metallic = material_metallic_of(material);
        let v = -ray_dir;
        let surface = evaluate_hit(material, hit_pos - scene_camera_origin(), geometric, v, hit.distance, hit.body_index, true);
        let albedo = surface.albedo;
        let roughness = surface.roughness;
        let n = surface.normal;
        let f0 = surface_f0(material, albedo);

        // Self-emission at every bounce illuminates neighbouring voxels via path transport.
        let emission = albedo * material_emission_of(material);
        radiance += throughput * emission;

        // Shared inward S64 subsurface scattering on primary translucent hits
        // (matching `sss.wgsl` per Spec 05).
        if (bounce == 0u && material_subsurface_of(material) > 1e-4) {
            radiance += throughput * evaluate_sss(hit_pos, geometric, v, material);
        }

        // Next Event Estimation (NEE) toward the solar disc with Veach MIS.
        let spec_prob = specular_lobe_probability(n, v, albedo, metallic, f0);
        let air_sun = sample_sun_cone(sun, cos_sun_max, rand_vec2(&rng));
        var sun_sample_dir = air_sun;
        var irradiance = sun_irradiance;
        if (submerged) {
            let beam = refracted_sun(radial_up_at(hit_pos), air_sun);
            sun_sample_dir = beam.direction;
            irradiance = beam.irradiance;
        }
        let n_dot_sun = max(dot(n, sun_sample_dir), 0.0);
        if (n_dot_sun > 0.0 && dot(geometric, sun_sample_dir) > 0.0 && any(sun_irradiance > vec3<f32>(0.0))) {
            let shadow_origin = hit_pos + geometric * 2e-3;
            var sun_vis: vec3<f32>;
            if (submerged) {
                sun_vis = bed_sun_visibility(shadow_origin, sun_sample_dir, air_sun);
            } else {
                sun_vis = trace_shadow_transmittance_impl(
                    shadow_origin, sun_sample_dir, SECONDARY_MAX_DISTANCE, bounce == 0u, bounce > 0u,
                );
            }
            if (any(sun_vis > vec3<f32>(0.0))) {
                let brdf = cook_torrance_brdf(n, v, sun_sample_dir, albedo, roughness, metallic, f0);
                let pdf_bsdf_sun = eval_bsdf_pdf(n, v, sun_sample_dir, roughness, spec_prob);
                let mis_nee = power_heuristic(pdf_sun, pdf_bsdf_sun);
                // sun_irradiance = L_sun * sun_solid_angle = L_sun / pdf_sun.
                radiance += throughput * brdf * irradiance * sun_vis * n_dot_sun * mis_nee;
            }
        }

        if (bounce == max_bounces) {
            break;
        }

        // Russian roulette termination for deeper bounces to keep variance bounded.
        if (bounce >= 3u) {
            let max_c = max(max(throughput.r, throughput.g), throughput.b);
            let p_continue = clamp(max_c, 0.05, 0.95);
            if (rand_f32(&rng) > p_continue) {
                break;
            }
            throughput /= p_continue;
        }

        // Sample next bounce direction from the two-lobe GGX + cosine-hemisphere BSDF.
        let u_lobe = rand_f32(&rng);
        let u_dir = rand_vec2(&rng);
        var next_dir: vec3<f32>;
        if (u_lobe < spec_prob) {
            let h = sample_ggx_half_vector(n, roughness, u_dir);
            next_dir = reflect(-v, h);
        } else {
            next_dir = sample_cosine_hemisphere_brdf(n, u_dir);
        }

        if (dot(next_dir, geometric) <= 0.0 || dot(next_dir, n) <= 0.0) {
            break;
        }

        let pdf = eval_bsdf_pdf(n, v, next_dir, roughness, spec_prob);
        if (pdf <= 1e-6) {
            break;
        }

        let brdf = cook_torrance_brdf(n, v, next_dir, albedo, roughness, metallic, f0);
        let n_dot_l = max(dot(n, next_dir), 0.0);
        throughput *= brdf * (n_dot_l / pdf);
        if (max(max(throughput.r, throughput.g), throughput.b) <= 1e-6) {
            break;
        }

        ray_origin = hit_pos + geometric * 2e-3;
        ray_dir = next_dir;
        prev_bsdf_pdf = pdf;
    }

    var result = sanitize_radiance(radiance);
    if (!submerged_camera && ref_params.enable_aerial_perspective != 0u && primary_distance > 0.0) {
        let attenuated = result * extinction_factor(primary_distance);
        let inscatter = aerial_perspective(primary_distance, primary_dir);
        result = sanitize_radiance(attenuated + inscatter);
    }
    return result;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let pixel_idx = gid.y * params.width + gid.x;
    var acc = select(accum_radiance[pixel_idx], vec4<f32>(0.0), ref_params.sample_index == 0u);

    let count = max(ref_params.samples_per_dispatch, 1u);
    for (var s = 0u; s < count; s += 1u) {
        let sample_radiance = trace_path(gid.xy, ref_params.sample_index + s);
        acc = vec4<f32>(acc.rgb + sample_radiance, acc.a + 1.0);
    }

    accum_radiance[pixel_idx] = acc;
}
