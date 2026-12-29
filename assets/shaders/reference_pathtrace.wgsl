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
    first_group: u32,
    groups_per_row: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var<uniform> ref_params: ReferenceParams;
struct PixelSum {
    radiance: vec3<f32>,
    samples: u32,
}

@group(0) @binding(3) var<storage, read_write> accum_radiance: array<PixelSum>;
@group(0) @binding(4) var<storage, read> planet_impostors: array<PlanetImpostor>;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
@group(0) @binding(5) var<uniform> atmo: AtmosphereParams;
@group(0) @binding(6) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(7) var multiscatter_lut: texture_2d<f32>;
@group(0) @binding(8) var linear_sampler: sampler;
@group(0) @binding(10) var weather_map: texture_2d<f32>;
@group(0) @binding(12) var cloud_base_noise: texture_3d<f32>;
@group(0) @binding(13) var cloud_detail_noise: texture_3d<f32>;
@group(0) @binding(14) var repeat_sampler: sampler;
//!include "common/material.wgsl"
//!include "common/noise.wgsl"
//!include "common/brdf.wgsl"
//!include "common/sss.wgsl"
//!include "common/water.wgsl"
//!include "procedural_tex.wgsl"

const PRIMARY_MAX_DISTANCE: f32 = 4096.0;
const SECONDARY_MAX_DISTANCE: f32 = SCENE_L2_MAX_DISTANCE;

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

// Integrate the same scene at finer angular and aerial resolution.
const SKY_MARCH_STEPS: u32 = 48u;
const HORIZON_STEPS: u32 = 48u;
const SEPARATE_SHAFTS = false;
//!include "common/air.wgsl"
//!include "common/celestial.wgsl"
const CLOUD_SKIP_EMPTY = false;
//!include "common/cloud.wgsl"

// Independent shadow integral from the actual receiver. Unlike the live
// directional cache this resolves parallax and fine erosion at every step.
fn cloud_visibility(world: vec3<f32>, sun: vec3<f32>) -> f32 {
    if (atmo.cloud_shell.w <= 1e-4 || atmo.wind_and_flags.w < 0.5) {
        return 1.0;
    }
    let origin = (world - camera_origin()) - atmo.planet_center_radius.xyz;
    let path = cloud_interval(origin, sun, 0.0);
    if (path.y <= path.x) {
        return 1.0;
    }
    let dt = (path.y - path.x) / 64.0;
    var tau = 0.0;
    for (var i = 0u; i < 64u; i++) {
        let t = path.x + (f32(i) + 0.5) * dt;
        tau += sample_cloud_density_ex(origin + sun * t, true) * dt;
    }
    return exp(-tau * CLOUD_EXTINCTION);
}

// March the primary ray independently from the temporal perspective volume.
// Additional visibility rays integrate local shadows through the atmosphere.
fn reference_surface_air(view: vec3<f32>, distance: f32, surface: vec3<f32>) -> vec3<f32> {
    if (atmo.wind_and_flags.w < 0.5 || atmo.rayleigh_scattering.w <= 1e-6) {
        return surface;
    }
    let origin = -atmo.planet_center_radius.xyz;
    let shell = atmo_intersect_sphere(origin, view, vec3<f32>(0.0), atmo.atmo_radii_scales.x);
    let start = max(0.0, shell.x);
    let end = min(shell.y, distance);
    if (end <= start) {
        return surface;
    }
    let sun = sun_dir();
    let mu = clamp(dot(view, sun), -1.0, 1.0);
    let phase = vec2<f32>(rayleigh_phase(mu), henyey_greenstein(mu, atmo.atmo_radii_scales.w));
    // Resolve at most 8 m per sample near the camera. Longer segments
    // use the same integration budget as the sky.
    let steps = min(u32(ceil((end - start) / 8.0)), SKY_MARCH_STEPS);
    let dt = (end - start) / f32(steps);
    var light = vec3<f32>(0.0);
    var transmission = vec3<f32>(1.0);
    for (var i = 0u; i < steps; i++) {
        let t = start + (f32(i) + 0.5) * dt;
        let offset = view * t;
        var visibility = vec3<f32>(1.0);
        if (t < SHAFT_RANGE_M) {
            let receiver = camera_origin() + offset;
            visibility = trace_shadow_transmittance(receiver, sun, SHAFT_SHADOW_M) * cloud_visibility(receiver, sun);
        }
        let layer = air_segment(origin + offset, dt, sun, phase, visibility);
        light += transmission * layer.scatter;
        transmission *= layer.transmission;
    }
    return surface * transmission + light;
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
    // Along a chain of ideal boundaries there is no continuous BSDF
    // density or competing light sample for the transmitted solar disc.
    var eye_delta = true;
    let submerged_camera = is_liquid_water(material_at_point(ray_origin));
    var medium = select(0u, params.water_material_id, submerged_camera);
    var footprint_distance = 0.0;
    var spread = 1.0;
    var water_access: WaterLightAccess;
    var ice_outward: vec3<f32>;
    var ice_layer: vec4<f32>;
    if (submerged_camera) {
        water_access = water_light_access(ray_origin, radial_up_at(ray_origin), sun);
    }

    let max_bounces = select(0u, ref_params.max_bounces, REFERENCE_MODE);

    for (var bounce = 0u; bounce <= max_bounces; bounce += 1u) {
        let max_dist = select(SECONDARY_MAX_DISTANCE, PRIMARY_MAX_DISTANCE, bounce == 0u);
        let submerged = is_liquid_water(medium);
        var hit: RayHit;
        if (submerged) {
            hit = trace_water_medium(ray_origin, ray_dir, min(MAX_WATER_TRACE_DIST, max_dist));
            let up = radial_up_at(ray_origin);
            let segment = water_segment(hit.distance, ray_dir, up, refracted_sun(up, sun), water_access);
            radiance += throughput * segment.scatter;
            throughput *= segment.transmission;
            if (!hit.hit) {
                break;
            }
        } else if (medium != 0u) {
            hit = trace_medium(ray_origin, ray_dir, max_dist, medium);
            let up = radial_up_at(ray_origin);
            let access = medium_light_access(medium, ray_origin, up, ice_outward);
            let segment = crystal_segment(medium, hit.distance, ice_illumination(up, access), ice_layer);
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
                    let sun_disc = solar_disc(ray_dir, sun, atmo.solar_irradiance_alt.rgb);
                    let bright_celestials = composite_planet_impostors(ray_dir, sun_disc);
                    radiance += throughput * evaluate_atmosphere_sky(ray_dir, sample_stars(ray_dir), bright_celestials, hit.distance);
                } else {
                    let sky = sky_radiance_indirect(ray_dir) + solar_disc(ray_dir, sun, params.solar);
                    radiance += throughput * composite_planet_impostors(ray_dir, sky).color;
                }
            } else {
                // Diffuse/Rayleigh/Mie sky dome is sampled via BSDF directly.
                let sky = sky_radiance_indirect(ray_dir);
                var cloud = vec4<f32>(0.0);
                if (atmo.cloud_shell.w > 1e-4) {
                    cloud = cloud_transport(ray_dir, 0.0, 64u, rand_f32(&rng));
                }
                radiance += throughput * (sky * (1.0 - cloud.a) + cloud.rgb);
                // If the BSDF-sampled ray lands inside the solar disc, combine with
                // NEE using Veach MIS to keep glossy sun reflections unbiased and
                // free of double-counting.
                if (eye_delta) {
                    radiance += throughput * solar_disc(ray_dir, sun, sun_irradiance) * (1.0 - cloud.a);
                } else if (dot(ray_dir, sun) >= cos_sun_max && prev_bsdf_pdf > 0.0) {
                    let mis_bsdf = power_heuristic(prev_bsdf_pdf, pdf_sun);
                    let sun_disc_radiance = sun_irradiance / sun_solid_angle;
                    radiance += throughput * sun_disc_radiance * mis_bsdf * (1.0 - cloud.a);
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

        footprint_distance += spread * hit.distance;
        let hit_pos = ray_origin + ray_dir * hit.distance;
        let material = hit.material;
        let entering_crystal = terrain_crystal(hit);
        let entering_water = is_liquid_water(material);
        let v = -ray_dir;
        let fluid_boundary = entering_water || (medium != 0u && material == 0u);
        // All solid hits, including crystal interfaces, share one material
        // evaluation site. Inlining the entire surface model twice is costly.
        var surface: ProceduralSurface;
        if (!fluid_boundary) {
            surface = evaluate_hit(material, hit_pos - camera_origin(), geometric, v,
                                   footprint_distance, hit.body_index, submerged);
        }
        if (entering_crystal || fluid_boundary) {
            // Sample the two delta lobes in proportion to their Fresnel weights.
            // A solid boundary constrains the water underneath it to that face.
            let up = radial_up_at(hit_pos);
            var face = geometric;
            if (entering_crystal) {
                face = dielectric_normal(ray_dir, geometric, surface.normal);
                ice_layer = ice_frost(material, surface.albedo, surface.roughness);
            } else if (submerged || medium == 0u) {
                let wave = water_interface(hit_pos - camera_origin(), geometric, up, ray_dir, submerged);
                face = wave.normal;
                if (entering_water) {
                    water_access = water_light_access(offset_interface(hit_pos, geometric), up, sun);
                    let disc = sample_sun_cone(sun, cos_sun_max, rand_vec2(&rng));
                    radiance += throughput * water_glint(wave, ray_dir, disc, water_access.sun);
                }
            } else if (entering_water) {
                water_access = water_light_access(offset_interface(hit_pos, -geometric), up, sun);
            }
            let n1 = medium_ior(medium);
            let n2 = medium_ior(material);
            let f = fresnel_dielectric_exact(dot(-ray_dir, face), n1, n2);
            let transmit = f < 1.0 && rand_f32(&rng) >= f;
            // Only reflection from the free surface already sampled
            // the solar disc in water_glint. Refraction did not.
            if (!transmit && entering_water && medium == 0u) {
                eye_delta = false;
            }
            var outgoing = reflect(ray_dir, face);
            if (transmit) {
                outgoing = refract(ray_dir, face, n1 / n2);
                spread *= n1 / n2;
                medium = material;
            }
            // The geometric face locates the boundary even when the wave slope
            // differs from the grid normal. Never start in the previous cell.
            ice_outward = select(-geometric, geometric, transmit);
            if (!transmit) {
                ice_layer = vec4<f32>(0.0);
            }
            ray_origin = offset_interface(hit_pos, -ice_outward);
            ray_dir = normalize(outgoing);
            prev_bsdf_pdf = 0.0;
            continue;
        }
        let metallic = material_metallic_of(material);
        let albedo = surface.albedo;
        let roughness = surface.roughness;
        let n = surface.normal;
        let f0 = interface_f0(material, albedo, medium_ior(medium));

        // Self-emission at every bounce illuminates neighbouring voxels via path transport.
        let emission = albedo * material_emission_of(material);
        radiance += throughput * emission;

        // Shared inward S64 subsurface scattering on primary translucent hits
        // (matching `sss.wgsl` per Spec 05).
        if (bounce == 0u && material_subsurface_of(material) > 1e-4) {
            radiance += throughput * evaluate_sss(hit_pos, geometric, v, material, hit.body_index);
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
                let sunlight = bed_sun_visibility(shadow_origin, sun_sample_dir, air_sun);
                sun_vis = sunlight.rgb;
                if (any(sun_vis > vec3<f32>(0.0))) {
                    sun_vis *= caustic_gain(hit_pos, radial_up_at(hit_pos), sun_sample_dir, sunlight.w);
                }
            } else {
                sun_vis = trace_shadow_transmittance_impl(
                    shadow_origin, sun_sample_dir, SECONDARY_MAX_DISTANCE, bounce == 0u, bounce > 0u,
                ) * cloud_visibility(shadow_origin, sun_sample_dir);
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
        eye_delta = false;
        prev_bsdf_pdf = pdf;
    }

    var result = sanitize_radiance(radiance);
    if (!submerged_camera && ref_params.enable_aerial_perspective != 0u && primary_distance > 0.0) {
        result = sanitize_radiance(reference_surface_air(primary_dir, primary_distance, result));
    }
    if (!submerged_camera && atmo.cloud_shell.w > 1e-4) {
        // Twice the finest live sampling rate with no empty-space skipping.
        result = cloud_view(primary_dir, result, primary_distance, 128u, rand_f32(&rng));
    }
    return result;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(workgroup_id) group_id: vec3<u32>,
        @builtin(local_invocation_id) lane: vec3<u32>) {
    // The RNG, projection and accumulation always use absolute pixel coordinates.
    let index = ref_params.first_group + group_id.x;
    let tile = vec2<u32>(index % ref_params.groups_per_row, index / ref_params.groups_per_row);
    let pixel = 8u * tile + lane.xy;
    if (pixel.x >= params.width || pixel.y >= params.height) {
        return;
    }

    let pixel_idx = pixel.y * params.width + pixel.x;
    var acc: PixelSum;
    if (ref_params.sample_index != 0u) {
        acc = accum_radiance[pixel_idx];
    }
    let count = max(ref_params.samples_per_dispatch, 1u);
    for (var s = 0u; s < count; s += 1u) {
        let sample_radiance = trace_path(pixel, ref_params.sample_index + s);
        acc.radiance += sample_radiance;
        acc.samples += 1u;
    }

    accum_radiance[pixel_idx] = acc;
}
