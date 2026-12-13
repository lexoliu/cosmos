// Physically-based water rendering:
//   - Wind-modulated radial Gerstner waves oriented tangent to planetary `r_hat`
//     (zero hardcoded Cartesian up axis, curving cleanly across planetary oceans)
//   - Exact unpolarized dielectric Fresnel reflection (IOR = 1.333)
//   - Secondary Snell refraction ray march through S64 voxels to submerged seabed
//   - Beer-Lambert spectral depth absorption (red absorbed faster than blue-green)
//   - Animated underwater sunlight caustics on submerged geometry
//   - Henyey-Greenstein forward-scattering underwater haze & volumetric shafts
//   - Underwater camera mode with Snell's window and Total Internal Reflection (TIR)
//     at steep angles when viewing the water surface from below.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var normal_material_in: texture_2d<u32>;
@group(0) @binding(4) var hdr_in: texture_2d<f32>;
@group(0) @binding(5) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var<uniform> atmo: AtmosphereParams;
@group(0) @binding(7) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(8) var linear_sampler: sampler;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
//!include "common/material.wgsl"

const IOR_AIR: f32 = 1.0;
const IOR_WATER: f32 = 1.333;
/// Beer-Lambert spectral absorption coefficient (m^-1): red attenuates rapidly
/// while blue-green penetrates metres deeper.
const WATER_ABSORPTION: vec3<f32> = vec3<f32>(0.38, 0.13, 0.055);
/// Deep underwater forward-scattered radiance tint.
const WATER_SCATTER_TINT: vec3<f32> = vec3<f32>(0.025, 0.16, 0.26);
const MAX_WATER_TRACE_DIST: f32 = 64.0;
const MAX_WATER_STEPS: u32 = 128u;

/// Result of marching through a liquid water medium.
/// `kind`: 0 = max range inside water, 1 = hit submerged solid voxel, 2 = exited water into air.
struct WaterTraceHit {
    kind: u32,
    voxel: vec3<i32>,
    normal: vec3<i32>,
    distance: f32,
    material: u32,
}

fn is_liquid_water(material: u32) -> bool {
    return material != 0u
        && material == params.water_material_id
        && material_opacity_of(material) < 0.95;
}

/// Local planetary radial up vector `r_hat` at `world_pos`.
fn radial_up_at(world_pos: vec3<f32>) -> vec3<f32> {
    let planet_center_world = camera_origin() + atmo.planet_center_radius.xyz;
    let delta = world_pos - planet_center_world;
    let len = length(delta);
    if (len < 1e-3) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    return delta / len;
}

/// Orthonormal tangent frame `(T, B)` perpendicular to radial up `r_hat`.
fn radial_tangent_frame(r_hat: vec3<f32>) -> mat2x3<f32> {
    let ref_axis = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(r_hat.y) > 0.92);
    let t = normalize(cross(ref_axis, r_hat));
    let b = normalize(cross(r_hat, t));
    return mat2x3<f32>(t, b);
}

/// Four-octave wind-modulated radial Gerstner wave normal on the planetary equipotential.
fn radial_gerstner_normal(world_pos: vec3<f32>, r_hat: vec3<f32>) -> vec3<f32> {
    let frame = radial_tangent_frame(r_hat);
    let t_axis = frame[0];
    let b_axis = frame[1];
    let uv = vec2<f32>(dot(world_pos, t_axis), dot(world_pos, b_axis));

    let wind_vec = atmo.wind_and_flags.xyz;
    let wind_speed = length(wind_vec);
    let amp_scale = clamp(0.10 + wind_speed * 0.075, 0.04, 1.35);

    var wind_2d = vec2<f32>(dot(wind_vec, t_axis), dot(wind_vec, b_axis));
    if (length(wind_2d) < 1e-3) {
        wind_2d = vec2<f32>(0.8, 0.6);
    } else {
        wind_2d = normalize(wind_2d);
    }
    let wind_perp = vec2<f32>(-wind_2d.y, wind_2d.x);

    let dirs = array<vec2<f32>, 4>(
        wind_2d,
        normalize(wind_2d * 0.82 + wind_perp * 0.57),
        normalize(wind_2d * 0.65 - wind_perp * 0.76),
        normalize(-wind_2d * 0.30 + wind_perp * 0.95),
    );
    let freqs = array<f32, 4>(0.62, 1.15, 2.05, 3.40);
    let amps = array<f32, 4>(0.065, 0.042, 0.024, 0.013);
    let speeds = array<f32, 4>(1.65, 2.10, 2.85, 3.60);

    var grad = vec2<f32>(0.0, 0.0);
    for (var i = 0u; i < 4u; i += 1u) {
        let d = dirs[i];
        let k = freqs[i];
        let a = amps[i] * amp_scale;
        let phase = dot(uv, d) * k + params.time_s * speeds[i];
        // Analytic Gerstner slope derivative.
        let slope = k * a * cos(phase);
        grad += d * slope;
    }

    return normalize(r_hat - t_axis * grad.x - b_axis * grad.y);
}

/// Exact unpolarized dielectric Fresnel reflectance for `n1 -> n2`.
/// Returns `1.0` automatically when `sin^2(theta_t) >= 1.0` (Total Internal Reflection).
fn fresnel_dielectric_exact(cos_i_raw: f32, n1: f32, n2: f32) -> f32 {
    let cos_i = clamp(abs(cos_i_raw), 0.0, 1.0);
    let sin_i2 = max(1.0 - cos_i * cos_i, 0.0);
    let eta = n1 / n2;
    let sin_t2 = eta * eta * sin_i2;
    if (sin_t2 >= 1.0) {
        return 1.0;
    }
    let cos_t = sqrt(max(1.0 - sin_t2, 0.0));
    let rs = (n1 * cos_i - n2 * cos_t) / max(n1 * cos_i + n2 * cos_t, 1e-5);
    let rp = (n2 * cos_i - n1 * cos_t) / max(n2 * cos_i + n1 * cos_t, 1e-5);
    return clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
}

/// March through liquid water voxels via S64 until hitting submerged solid
/// geometry (`kind = 1`) or exiting water into air (`kind = 2`).
fn trace_water_medium(origin: vec3<f32>, dir: vec3<f32>, max_dist: f32) -> WaterTraceHit {
    if (scene_is_empty()) {
        return WaterTraceHit(2u, vec3<i32>(0), vec3<i32>(0), 0.0, 0u);
    }

    let step_sign = vec3<i32>(axis_sign(dir.x), axis_sign(dir.y), axis_sign(dir.z));
    var t = 0.0;
    var normal = vec3<i32>(0, 1, 0);
    var cache = empty_chunk_cache();

    for (var i = 0u; i < MAX_WATER_STEPS; i += 1u) {
        let probe = origin + dir * (t + 1e-3);
        let voxel = vec3<i32>(floor(probe));
        let sample = sample_scene_cached_lod(voxel, &cache, SCENE_LOD_L2);

        if (sample.material == 0u) {
            return WaterTraceHit(2u, voxel, normal, t, 0u);
        }
        if (!is_liquid_water(sample.material)) {
            return WaterTraceHit(1u, voxel, normal, t, sample.material);
        }

        // Advance one voxel along DDA inside water.
        let cell = voxel;
        var t_axis = vec3<f32>(1e30, 1e30, 1e30);
        if (abs(dir.x) > 1e-6) {
            let bound = select(f32(cell.x), f32(cell.x + 1), dir.x > 0.0);
            t_axis.x = (bound - origin.x) / dir.x;
        }
        if (abs(dir.y) > 1e-6) {
            let bound = select(f32(cell.y), f32(cell.y + 1), dir.y > 0.0);
            t_axis.y = (bound - origin.y) / dir.y;
        }
        if (abs(dir.z) > 1e-6) {
            let bound = select(f32(cell.z), f32(cell.z + 1), dir.z > 0.0);
            t_axis.z = (bound - origin.z) / dir.z;
        }

        var t_next = 0.0;
        if (t_axis.x <= t_axis.y && t_axis.x <= t_axis.z) {
            normal = vec3<i32>(-step_sign.x, 0, 0);
            t_next = t_axis.x;
        } else if (t_axis.y <= t_axis.z) {
            normal = vec3<i32>(0, -step_sign.y, 0);
            t_next = t_axis.y;
        } else {
            normal = vec3<i32>(0, 0, -step_sign.z);
            t_next = t_axis.z;
        }

        t = max(t_next, t + 1e-4);
        if (t > max_dist) {
            break;
        }
    }

    return WaterTraceHit(0u, vec3<i32>(0), vec3<i32>(0), max_dist, 0u);
}

/// Procedural dual-octave underwater sunlight caustics driven by wave refraction.
fn underwater_caustics(world_pos: vec3<f32>, r_hat: vec3<f32>, sun: vec3<f32>, depth_m: f32) -> f32 {
    let sun_up = max(dot(sun, r_hat), 0.0);
    if (sun_up <= 0.02) {
        return 0.0;
    }
    let frame = radial_tangent_frame(r_hat);
    // Project along sunlight direction so caustics slant with solar angle.
    let projected = world_pos - sun * (depth_m / max(sun_up, 0.25));
    let uv = vec2<f32>(dot(projected, frame[0]), dot(projected, frame[1]));
    let t = params.time_s * 1.4;
    let w1 = sin(uv.x * 2.3 + t) * cos(uv.y * 2.1 - t * 0.8);
    let w2 = sin((uv.x * 1.6 - uv.y * 1.9) * 1.7 + t * 1.15)
        * cos((uv.x * 1.4 + uv.y * 1.5) * 2.2 - t * 0.9);
    let ridge = pow(clamp(1.0 - abs(w1 + w2) * 0.65, 0.0, 1.0), 4.0);
    return ridge * exp(-depth_m * 0.075) * sun_up;
}

/// Evaluate sky radiance for water reflection and Snell's window refraction,
/// modulated by the planet's Bruneton transmittance LUT.
fn water_sky_sample(dir: vec3<f32>) -> vec3<f32> {
    let sun = sun_dir();
    let base_sky = sky_radiance_ex(dir, true);
    if (atmo.wind_and_flags.w < 0.5) {
        return base_sky * 0.05;
    }
    let bottom_r = max(atmo.planet_center_radius.w, 1.0);
    let top_r = max(atmo.atmo_radii_scales.x, bottom_r + 1.0);
    let origin_p = -atmo.planet_center_radius.xyz;
    let r = max(length(origin_p), bottom_r);
    let up = origin_p / max(r, 1.0);
    let sun_mu = dot(up, sun);
    let t_uv = transmittance_lut_uv(r, sun_mu, bottom_r, top_r);
    let sun_trans = textureSampleLevel(transmittance_lut, linear_sampler, t_uv, 0.0).rgb;
    let tint = mix(vec3<f32>(0.55, 0.65, 0.85), sun_trans * 1.35, 0.55);
    return max(base_sky * tint, vec3<f32>(0.0));
}

fn water_absorption_coeff() -> vec3<f32> {
    let mat_abs = material_absorption_of(params.water_material_id);
    if (dot(mat_abs, mat_abs) > 1e-6) {
        return mat_abs;
    }
    return WATER_ABSORPTION;
}

/// Shade a submerged solid voxel hit with Beer-Lambert depth absorption,
/// underwater caustics, and Henyey-Greenstein forward-scattering fog.
fn shade_submerged(
    hit: WaterTraceHit,
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    r_hat: vec3<f32>,
) -> vec3<f32> {
    let sun = sun_dir();
    let daylight = max(dot(sun, r_hat), 0.0);
    let cos_theta = clamp(dot(ray_dir, sun), -1.0, 1.0);
    let hg = henyey_greenstein(cos_theta, 0.72);
    let fog_radiance = WATER_SCATTER_TINT * (0.25 + 1.85 * daylight) * (0.65 + 2.2 * hg);

    let d = max(hit.distance, 0.0);
    let absorption = water_absorption_coeff();
    let beer = exp(-d * absorption);

    if (hit.kind != 1u) {
        return fog_radiance * (vec3<f32>(1.0) - beer) + WATER_SCATTER_TINT * 0.25 * beer;
    }

    let hit_pos = ray_origin + ray_dir * d;
    let n = normalize(vec3<f32>(hit.normal));
    let albedo = material_albedo_of(hit.material);
    let emission = albedo * material_emission_of(hit.material);
    let n_dot_l = max(dot(n, sun), 0.0);

    // Estimate vertical water column above the seabed point for solar attenuation + caustics.
    let caustics = underwater_caustics(hit_pos, r_hat, sun, d);
    let sun_atten = exp(-d * absorption * 0.5);
    let direct = (albedo / SKY_PI) * atmo.solar_irradiance_alt.rgb * sun_atten * daylight
        * (n_dot_l * (0.75 + 1.45 * caustics) + 0.12);
    let ambient = albedo * WATER_SCATTER_TINT * (0.35 + 0.65 * daylight);
    let seabed = direct + ambient + emission;

    return seabed * beer + fog_radiance * (vec3<f32>(1.0) - beer);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let origin = camera_origin();
    let uv = jittered_screen_uv(gid.xy);
    let view = view_ray(uv);

    // Detect whether the camera itself is submerged inside liquid water.
    let cam_voxel = vec3<i32>(floor(origin));
    let cam_mat = sample_scene(cam_voxel).material;
    let camera_underwater = is_liquid_water(cam_mat);

    if (camera_underwater) {
        let r_hat = radial_up_at(origin);
        let hit = trace_water_medium(origin, view, MAX_WATER_TRACE_DIST);
        let sun = sun_dir();
        let daylight = max(dot(sun, r_hat), 0.0);
        let cos_theta = clamp(dot(view, sun), -1.0, 1.0);
        let hg = henyey_greenstein(cos_theta, 0.72);
        let fog_radiance = WATER_SCATTER_TINT * (0.25 + 1.85 * daylight) * (0.65 + 2.2 * hg);

        if (hit.kind == 2u) {
            // Ray exited water into air — evaluate water surface seen from below:
            // Snell's window at shallow angles, Total Internal Reflection (TIR) at steep angles.
            let exit_pos = origin + view * hit.distance;
            let surf_up = radial_up_at(exit_pos);
            let n_wave = radial_gerstner_normal(exit_pos, surf_up);
            let n_down = -n_wave;

            let cos_i = max(dot(-view, n_down), 0.0);
            let eta = IOR_WATER / IOR_AIR;
            let sin2_t = eta * eta * max(1.0 - cos_i * cos_i, 0.0);
            let fresnel = fresnel_dielectric_exact(cos_i, IOR_WATER, IOR_AIR);

            // Internal reflection ray bouncing back down into the underwater volume.
            let r_tir = reflect(view, n_down);
            let tir_hit = trace_water_medium(exit_pos + r_tir * 0.08, r_tir, MAX_WATER_TRACE_DIST);
            let internal_col = shade_submerged(tir_hit, exit_pos + r_tir * 0.08, r_tir, surf_up);

            var surf_col = internal_col;
            if (sin2_t < 1.0) {
                // Inside Snell's window: refract into sky above and blend via Fresnel.
                let refr_sky = normalize(refract(view, n_down, eta));
                let sky_col = water_sky_sample(refr_sky);
                surf_col = mix(sky_col, internal_col, fresnel);
            }

            let beer = exp(-hit.distance * water_absorption_coeff());
            // Underwater light-shaft glow near the sun direction.
            let shaft = atmo.solar_irradiance_alt.rgb * 0.06 * daylight * hg * (1.0 - beer.b);
            let final_col = surf_col * beer + fog_radiance * (vec3<f32>(1.0) - beer) + shaft;
            // Alpha = 2.0 marks an underwater pixel so atmosphere & clouds pass it through untouched.
            textureStore(hdr_out, coord, vec4<f32>(max(final_col, vec3<f32>(0.0)), 2.0));
            return;
        }

        // Submerged view of seabed or deep underwater fog.
        let sub_col = shade_submerged(hit, origin, view, r_hat);
        let shaft = atmo.solar_irradiance_alt.rgb * 0.05 * daylight * hg;
        textureStore(hdr_out, coord, vec4<f32>(max(sub_col + shaft, vec3<f32>(0.0)), 2.0));
        return;
    }

    // Above-water pixel: check if G-buffer hit liquid water.
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    let normal_material = textureLoad(normal_material_in, coord, 0);
    let material = unpack_gbuffer_material(normal_material.w);

    if (pos_depth.w <= 0.0 || !is_liquid_water(material)) {
        let passthrough = textureLoad(hdr_in, coord, 0);
        textureStore(hdr_out, coord, passthrough);
        return;
    }

    let entry_pos = origin + view * pos_depth.w;
    let r_hat = radial_up_at(entry_pos);
    let n_wave = radial_gerstner_normal(entry_pos, r_hat);

    // Ensure wave normal faces the viewer on the air side.
    let n = select(n_wave, -n_wave, dot(n_wave, -view) < 0.0);
    let cos_v = max(dot(-view, n), 0.001);
    let fresnel = fresnel_dielectric_exact(cos_v, IOR_AIR, IOR_WATER);

    // Reflection: sky + sharp GGX-style solar glint on wave facets.
    let refl_dir = reflect(view, n);
    let reflected_sky = water_sky_sample(refl_dir);
    let sun = sun_dir();
    let half_vec = normalize(sun - view);
    let n_dot_h = max(dot(n, half_vec), 0.0);
    let sun_glint = atmo.solar_irradiance_alt.rgb
        * pow(n_dot_h, 256.0)
        * max(dot(sun, r_hat), 0.0)
        * 4.0;

    // Secondary Snell refraction ray from water entry into submerged S64 geometry.
    let refr_dir = normalize(refract(view, n, IOR_AIR / IOR_WATER));
    let refr_origin = entry_pos + refr_dir * 0.06;
    let refr_hit = trace_water_medium(refr_origin, refr_dir, MAX_WATER_TRACE_DIST);
    let refracted_col = shade_submerged(refr_hit, refr_origin, refr_dir, r_hat);

    let water_col = mix(refracted_col, reflected_sky, fresnel) + sun_glint * (0.25 + 0.75 * fresnel);
    textureStore(hdr_out, coord, vec4<f32>(max(water_col, vec3<f32>(0.0)), 1.0));
}
