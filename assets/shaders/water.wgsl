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
//!include "common/noise.wgsl"
//!include "common/sky.wgsl"
//!include "common/material.wgsl"
//!include "common/brdf.wgsl"

const IOR_AIR: f32 = 1.0;
const IOR_WATER: f32 = 1.333;
/// Physical refractive indices of liquid water across R (656 nm), G (532 nm),
/// and B (450 nm) for chromatic dispersion along the Snell's window critical rim.
const IOR_WATER_RGB: vec3<f32> = vec3<f32>(1.331, 1.335, 1.343);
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

// Direction and amplitude are shared by surface slopes and refracted ray density.
struct WaveField {
    dirs: array<vec3<f32>, 4>,
    amplitude: f32,
}

fn local_waves(r_hat: vec3<f32>) -> WaveField {
    let wind = atmo.wind_and_flags.xyz;
    let speed = length(wind);
    let tangent_wind = wind - r_hat * dot(wind, r_hat);
    let amp_scale = clamp(0.10 + length(tangent_wind) * 0.075, 0.04, 1.35);
    // A persistent swell remains when the wind dies down.
    let swell = select(vec3<f32>(0.8, 0.0, 0.6), wind / max(speed, 1e-3), speed > 1e-3);
    let crosswind = basis_around(swell);
    let dirs = array<vec3<f32>, 4>(
        swell,
        normalize(swell * 0.82 + crosswind[0] * 0.57),
        normalize(swell * 0.65 - crosswind[1] * 0.76),
        normalize(swell * 0.30 + (crosswind[0] + crosswind[1]) * 0.67),
    );
    return WaveField(dirs, amp_scale);
}

// Wave number (rad/m), amplitude (m), angular frequency (rad/s), direction index.
// The last two capillary bands fade as their wavelength falls below a pixel.
const WAVES = array<vec4<f32>, 6>(
    vec4<f32>(0.62, 0.065, 1.65, 0.0),
    vec4<f32>(1.15, 0.042, 2.10, 1.0),
    vec4<f32>(2.05, 0.024, 2.85, 2.0),
    vec4<f32>(3.40, 0.013, 3.60, 3.0),
    vec4<f32>(6.6, 0.0045, 4.4, 1.0),
    vec4<f32>(11.2, 0.0028, 5.2, 3.0),
);

// Wave phases stay in planet space so crests cross the poles continuously.
fn radial_gerstner_normal(world_pos: vec3<f32>, r_hat: vec3<f32>) -> vec3<f32> {
    let p = (world_pos - camera_origin()) - atmo.planet_center_radius.xyz;
    let field = local_waves(r_hat);
    let fade = 1.0 - smoothstep(10.0, 38.0, length(world_pos - camera_origin()));
    var grad = vec3<f32>(0.0);
    for (var i = 0u; i < 6u; i += 1u) {
        let wave = WAVES[i];
        let dir = field.dirs[u32(wave.w)];
        let phase = dot(p, dir) * wave.x - params.time_s * wave.z;
        grad += dir * (wave.x * wave.y * cos(phase) * select(1.0, fade, i >= 4u));
    }
    return normalize(r_hat - field.amplitude * (grad - r_hat * dot(grad, r_hat)));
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
    let base = vec3<i32>(floor(origin));
    let frac = fract(origin);
    let active_axis = abs(dir) > vec3<f32>(1e-6);
    let inv = 1.0 / select(vec3<f32>(1.0), dir, active_axis);
    var t = 0.0;
    var normal = vec3<i32>(0, 1, 0);
    var cache = empty_chunk_cache();

    for (var i = 0u; i < MAX_WATER_STEPS; i += 1u) {
        let voxel = base + vec3<i32>(floor(frac + dir * (t + 1e-4)));
        let sample = sample_scene_cached_lod(voxel, &cache, SCENE_LOD_L2);

        if (sample.material == 0u) {
            return WaterTraceHit(2u, voxel, normal, t, 0u);
        }
        if (!is_liquid_water(sample.material)) {
            return WaterTraceHit(1u, voxel, normal, t, sample.material);
        }

        // Keep fractional distances local, even on a large planet.
        let cell = voxel & vec3<i32>(~(sample.skip - 1));
        let bound = select(cell, cell + vec3<i32>(sample.skip), dir > vec3<f32>(0.0));
        let t_axis = select(vec3<f32>(1e30), (vec3<f32>(bound - base) - frac) * inv, active_axis);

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

// First-order Snell mapping from the free surface to the bed. Its Jacobian
// measures the area covered by a pencil of sunlight after refraction.
fn caustic_gain(world_pos: vec3<f32>, up: vec3<f32>, sun: vec3<f32>, depth: f32) -> f32 {
    let eta = IOR_AIR / IOR_WATER;
    let down = refract(-sun, up, eta);
    let travel = depth / max(-dot(down, up), 0.001);
    let p = (world_pos - camera_origin()) - atmo.planet_center_radius.xyz - travel * down;
    let frame = basis_around(up);
    let field = local_waves(up);
    var jac = vec3<f32>(1.0, 0.0, 1.0);
    for (var i = 0u; i < 6u; i += 1u) {
        let wave = WAVES[i];
        let dir = field.dirs[u32(wave.w)];
        let tangent = vec2<f32>(dot(dir, frame[0]), dot(dir, frame[1]));
        let phase = dot(p, dir) * wave.x - params.time_s * wave.z;
        let curvature = -wave.x * wave.x * wave.y * sin(phase);
        jac += (travel * (1.0 - eta) * field.amplitude * curvature)
            * tangent.xxy * tangent.xyy;
    }
    // Finite solar disc and scattering limit the peak at a fold.
    let area = abs(jac.x * jac.z - jac.y * jac.y);
    return mix(1.0, 1.0 / max(area, 0.33), exp(-travel * 0.075));
}

/// Evaluate sky radiance along `dir` relative to local planetary radial vertical
/// `r_hat`, modulated by the planet's Bruneton transmittance LUT (zero hardcoded
/// Cartesian up axis).
fn water_sky_sample(dir: vec3<f32>, r_hat: vec3<f32>) -> vec3<f32> {
    let sun = sun_dir();
    let elev = clamp(dot(dir, r_hat), -1.0, 1.0);
    let height = clamp(elev * 0.5 + 0.5, 0.0, 1.0);
    let zenith = mix(HORIZON_TINT, ZENITH_TINT, smoothstep(0.05, 0.85, height));
    let cos_theta = clamp(dot(dir, sun), -1.0, 1.0);

    var base_sky = zenith;
    base_sky += RAYLEIGH_BETA * rayleigh_phase(cos_theta) * 12.0;
    base_sky += SUN_TINT * henyey_greenstein(cos_theta, 0.78) * MIE_BETA * 6.0;
    base_sky *= SKY_INTENSITY;

    if (cos_theta > 0.9994) {
        base_sky += SUN_TINT * 24.0;
    } else if (cos_theta > 0.9982) {
        let t = (cos_theta - 0.9982) / 0.0012;
        base_sky += SUN_TINT * (3.5 + t * 12.0);
    }

    if (elev < 0.0) {
        let depth = clamp(-elev, 0.0, 1.0);
        base_sky = mix(base_sky, GROUND_TINT, depth * 0.85);
    }

    let sun_up = dot(sun, r_hat);
    let day_factor = clamp(sun_up * 1.5 + 0.15, 0.04, 1.0);
    base_sky = mix(NIGHT_TINT, base_sky * day_factor, day_factor);
    base_sky = max(base_sky, vec3<f32>(0.0));

    if (atmo.wind_and_flags.w < 0.5) {
        return base_sky * 0.05;
    }
    let bottom_r = max(atmo.planet_center_radius.w, 1.0);
    let top_r = max(atmo.atmo_radii_scales.x, bottom_r + 1.0);
    let origin_p = -atmo.planet_center_radius.xyz;
    let r = max(length(origin_p), bottom_r);
    let sun_mu = sun_up;
    let t_uv = transmittance_lut_uv(r, sun_mu, bottom_r, top_r);
    let sun_trans = textureSampleLevel(transmittance_lut, linear_sampler, t_uv, 0.0).rgb;
    // Near the horizon (low `elev`), longer atmospheric path reddens/softens the refracted sky.
    let view_t_uv = transmittance_lut_uv(r, max(elev, 0.0), bottom_r, top_r);
    let view_trans = textureSampleLevel(transmittance_lut, linear_sampler, view_t_uv, 0.0).rgb;
    let tint = mix(vec3<f32>(0.55, 0.65, 0.85), sun_trans * 1.35, 0.55)
        * mix(vec3<f32>(0.45, 0.52, 0.62), vec3<f32>(1.0), clamp(view_trans, vec3<f32>(0.0), vec3<f32>(1.0)));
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
/// shadow-gated underwater caustics, and Henyey-Greenstein forward-scattering fog.
fn shade_submerged(
    hit: WaterTraceHit,
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    r_hat: vec3<f32>,
    surface_sun_vis: vec3<f32>,
) -> vec3<f32> {
    let sun = sun_dir();
    let daylight = max(dot(sun, r_hat), 0.0);
    let cos_theta = clamp(dot(ray_dir, sun), -1.0, 1.0);
    let hg = henyey_greenstein(cos_theta, 0.72);
    let vis_luma = dot(surface_sun_vis, vec3<f32>(0.2126, 0.7152, 0.0722));
    let fog_radiance = WATER_SCATTER_TINT
        * (0.14 + 1.15 * daylight * vis_luma)
        * (0.65 + 1.8 * hg);

    let d = max(hit.distance, 0.0);
    let absorption = water_absorption_coeff();
    let beer = exp(-d * absorption);

    if (hit.kind != 1u) {
        return fog_radiance * (vec3<f32>(1.0) - beer) + WATER_SCATTER_TINT * 0.18 * beer;
    }

    let hit_pos = ray_origin + ray_dir * d;
    let n = normalize(vec3<f32>(hit.normal));
    let albedo = bounce_color(hit.material, hit_pos - (camera_origin() + atmo.planet_center_radius.xyz));
    let diffuse = albedo * (1.0 - material_metallic_of(hit.material)) * (1.0 - fresnel_avg(surface_f0(hit.material, albedo)));
    let emission = albedo * material_emission_of(hit.material);
    let n_dot_l = max(dot(n, sun), 0.0);

    // Physical shadow + Beer-Lambert water-column transmittance toward the sun so
    // submerged terrain under trees, cliffs, or caves stays properly shadowed.
    var sun_vis = vec3<f32>(0.0);
    if (n_dot_l * daylight > 0.0) {
        sun_vis = trace_shadow_transmittance(hit_pos + n * 0.025, sun, 64.0);
    }
    var gain = 1.0;
    if (any(sun_vis > vec3<f32>(0.0))) {
        gain = caustic_gain(hit_pos, r_hat, sun, max(0.0, -dot(ray_dir, r_hat) * d));
    }
    let direct = (diffuse / SKY_PI) * SUN_RADIANCE * sun_vis * daylight
        * (n_dot_l * gain);
    let ambient = diffuse * WATER_SCATTER_TINT * (0.18 + 0.55 * daylight * vis_luma);
    let seabed = direct + ambient + emission;

    return seabed * beer + fog_radiance * (vec3<f32>(1.0) - beer);
}

/// Evaluate an above-water ray (used for both surface reflection and underwater
/// Snell's window refraction): traces the S64 scene (including porous foliage,
/// overhangs, cliffs, and dynamic bodies) before falling back to the physical
/// radial sky.
fn trace_water_above_surface(
    entry_pos: vec3<f32>,
    ray_dir: vec3<f32>,
    out_normal: vec3<f32>,
    r_hat: vec3<f32>,
) -> vec3<f32> {
    let start = entry_pos + out_normal * 0.04;
    let hit = trace_scene(start, ray_dir, 96.0);
    if (!hit.hit) {
        return water_sky_sample(ray_dir, r_hat);
    }
    let hit_pos = start + ray_dir * hit.distance;
    let hit_n = normalize(vec3<f32>(hit.normal));
    let albedo = bounce_color(hit.material, hit_pos - (camera_origin() + atmo.planet_center_radius.xyz));
    let diffuse = albedo * (1.0 - material_metallic_of(hit.material)) * (1.0 - fresnel_avg(surface_f0(hit.material, albedo)));
    let emission = albedo * material_emission_of(hit.material);
    let sun = sun_dir();
    let n_dot_l = max(dot(hit_n, sun), 0.0);
    var direct = vec3<f32>(0.0);
    if (n_dot_l > 0.0 && sun_strength() > 0.0) {
        let vis = trace_shadow_transmittance(hit_pos + hit_n * 0.02, sun, 64.0);
        direct = surface_brdf(hit_n, -ray_dir, sun, diffuse, material_roughness_of(hit.material),
            surface_f0(hit.material, albedo)) * SUN_RADIANCE * sun_strength() * vis * n_dot_l;
    }
    let amb = diffuse * sky_radiance_indirect(hit_n) * 0.55;
    return max(direct + amb + emission, vec3<f32>(0.0));
}

var<workgroup> wg_cam_underwater: u32;
var<workgroup> wg_cam_sun_vis: vec3<f32>;

// Each lane group covers one position in all 32 quads of a 16x8 tile.
// Rotate the first group through the quad so temporal reconstruction sees
// every secondary ray. Edges, camera cuts and unjittered frames trace fully.
struct WaterLight {
    reflected: vec3<f32>,
    refracted: vec3<f32>,
    visibility: vec3<f32>,
    bed_distance: f32,
    surface: vec3<f32>,
    face: vec3<u32>,
}
var<workgroup> quad_light: array<WaterLight, 32>;

@compute @workgroup_size(16, 8, 1)
fn main(
    @builtin(workgroup_id) tile: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    let origin = camera_origin();
    if (local_idx == 0u) {
        let cam_voxel = vec3<i32>(floor(origin));
        let cam_mat = sample_scene(cam_voxel).material;
        if (is_liquid_water(cam_mat)) {
            wg_cam_sun_vis = trace_shadow_transmittance(origin, sun_dir(), 64.0);
        }
        wg_cam_underwater = select(0u, 1u, is_liquid_water(cam_mat));
    }
    let camera_underwater = workgroupUniformLoad(&wg_cam_underwater) != 0u;
    let quad = local_idx % 32u;
    let root = tile.xy * vec2<u32>(16, 8) + vec2<u32>(quad % 8u, quad / 8u) * 2u;
    let phase = params.frame_index % 4u;
    let lane = (local_idx / 32u) ^ phase;
    let gid = root + vec2<u32>(lane & 1u, lane >> 1u);
    let valid = gid.x < params.width && gid.y < params.height;
    let coord = vec2<i32>(gid);

    if (camera_underwater) {
        if (!valid) {
            return;
        }
        let uv = jittered_screen_uv(gid.xy);
        let view = view_ray(uv);
        let r_hat = radial_up_at(origin);
        let hit = trace_water_medium(origin, view, MAX_WATER_TRACE_DIST);
        let sun = sun_dir();
        let daylight = max(dot(sun, r_hat), 0.0);
        let cos_theta = clamp(dot(view, sun), -1.0, 1.0);
        let hg = henyey_greenstein(cos_theta, 0.72);
        let cam_sun_vis = wg_cam_sun_vis;
        let cam_vis_luma = dot(cam_sun_vis, vec3<f32>(0.2126, 0.7152, 0.0722));
        let fog_radiance = WATER_SCATTER_TINT * (0.14 + 1.15 * daylight * cam_vis_luma) * (0.65 + 1.8 * hg);

        if (hit.kind == 2u) {
            // Ray exited water into air — evaluate water surface seen from below:
            // Snell's window (compressing the 180° above-water hemisphere into the
            // 48.6° critical cone with Cauchy R/G/B chromatic dispersion, tracing
            // overhead trees/cliffs + radial sky) and 100% Total Internal Reflection
            // (TIR) outside the critical angle.
            let exit_pos = origin + view * hit.distance;
            let surf_up = radial_up_at(exit_pos);
            let exit_face = normalize(vec3<f32>(hit.normal));
            // `hit.normal` from `trace_water_medium` points back into the water (`-step_sign`),
            // so the outward air-side normal is `-exit_face` on vertical waterfall walls and
            // `+radial_gerstner_normal` on the free top water surface.
            let is_top_surface = abs(dot(exit_face, surf_up)) > 0.5 || dot(exit_face, exit_face) < 0.5;
            let raw_out = select(-exit_face, radial_gerstner_normal(exit_pos, surf_up), is_top_surface);
            let n_out = select(raw_out, -raw_out, dot(raw_out, view) < 0.0);
            let n_down = -n_out;

            let cos_i = max(dot(-view, n_down), 0.0);
            let sin_i2 = max(1.0 - cos_i * cos_i, 0.0);

            // Internal reflection ray bouncing back down into the underwater volume.
            let r_tir = reflect(view, n_down);
            let tir_hit = trace_water_medium(exit_pos + r_tir * 0.08, r_tir, MAX_WATER_TRACE_DIST);
            let internal_col = shade_submerged(tir_hit, exit_pos + r_tir * 0.08, r_tir, surf_up, cam_sun_vis);

            // Exact unpolarized Fresnel reflectance per RGB wavelength (returns 1.0 in TIR).
            let fr = fresnel_dielectric_exact(cos_i, IOR_WATER_RGB.r, IOR_AIR);
            let fg = fresnel_dielectric_exact(cos_i, IOR_WATER_RGB.g, IOR_AIR);
            let fb = fresnel_dielectric_exact(cos_i, IOR_WATER_RGB.b, IOR_AIR);
            let fresnel_rgb = vec3<f32>(fr, fg, fb);

            let eta_r = IOR_WATER_RGB.r / IOR_AIR;
            let eta_g = IOR_WATER_RGB.g / IOR_AIR;
            let eta_b = IOR_WATER_RGB.b / IOR_AIR;
            let sin2_t_r = eta_r * eta_r * sin_i2;
            let sin2_t_g = eta_g * eta_g * sin_i2;
            let sin2_t_b = eta_b * eta_b * sin_i2;

            var refr_rgb = internal_col;
            if (sin2_t_r < 1.0) {
                // Primary refracted ray (green/mean channel when inside its cone, else red rim)
                // traces overhead terrain/trees/cliffs as well as the physical radial sky.
                let primary_eta = select(eta_r, eta_g, sin2_t_g < 1.0);
                let refr_primary = normalize(refract(view, n_down, primary_eta));
                let above_col = trace_water_above_surface(exit_pos, refr_primary, n_out, surf_up);

                // Near the critical boundary (`sin^2(theta_t) > 0.72`), evaluate distinct
                // red and blue Snell directions for physical prismatic rim dispersion.
                if (sin2_t_r > 0.72) {
                    let dir_r = normalize(refract(view, n_down, eta_r));
                    let col_r = water_sky_sample(dir_r, surf_up).r;
                    let col_g = select(internal_col.g, above_col.g, sin2_t_g < 1.0);
                    var col_b = internal_col.b;
                    if (sin2_t_b < 1.0) {
                        let dir_b = normalize(refract(view, n_down, eta_b));
                        col_b = water_sky_sample(dir_b, surf_up).b;
                    }
                    // Blend dispersed sky with traced overhead geometry occlusion.
                    let sky_lum = max(dot(water_sky_sample(refr_primary, surf_up), vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
                    let geo_ratio = clamp(dot(above_col, vec3<f32>(0.2126, 0.7152, 0.0722)) / sky_lum, 0.0, 1.0);
                    refr_rgb = mix(above_col, vec3<f32>(col_r, col_g, col_b), geo_ratio);
                } else {
                    refr_rgb = above_col;
                }
            }

            let surf_col = mix(refr_rgb, internal_col, fresnel_rgb);
            let beer = exp(-hit.distance * water_absorption_coeff());
            // Underwater light-shaft glow near the sun direction.
            let shaft = atmo.solar_irradiance_alt.rgb * cam_sun_vis * 0.06 * daylight * hg * (1.0 - beer.b);
            let final_col = surf_col * beer + fog_radiance * (vec3<f32>(1.0) - beer) + shaft;
            // Alpha = 2.0 marks an underwater pixel so atmosphere & clouds pass it through untouched.
            textureStore(hdr_out, coord, vec4<f32>(max(final_col, vec3<f32>(0.0)), 2.0));
            return;
        }

        // Submerged view of seabed or deep underwater fog.
        let sub_col = shade_submerged(hit, origin, view, r_hat, cam_sun_vis);
        let shaft = atmo.solar_irradiance_alt.rgb * cam_sun_vis * 0.05 * daylight * hg;
        textureStore(hdr_out, coord, vec4<f32>(max(sub_col + shaft, vec3<f32>(0.0)), 2.0));
        return;
    }

    // Keep all invocations alive through the exchange, including partial
    // tiles at the edge of a dynamically sized viewport.
    let limit = vec2<u32>(params.width, params.height) - vec2<u32>(1u);
    let sample_coord = min(gid, limit);
    let normal_material = textureLoad(normal_material_in, sample_coord, 0);
    let water = valid && is_liquid_water(unpack_gbuffer_material(normal_material.w));
    var light: WaterLight;
    var reuse_light = false;
    var n = vec3<f32>(0.0);
    var r_hat = vec3<f32>(0.0);
    var view = vec3<f32>(0.0);
    var pos_depth = vec4<f32>(0.0);
    let sun = sun_dir();
    if (water) {
        pos_depth = textureLoad(pos_depth_in, coord, 0);
        view = view_ray(jittered_screen_uv(gid));
        let entry_pos = origin + view * pos_depth.w;
        r_hat = radial_up_at(entry_pos);
        let face = decode_normal(normal_material.xyz);
        n = face;
        if (dot(face, r_hat) > 0.5) {
            n = radial_gerstner_normal(entry_pos, r_hat);
        }
        n = select(n, -n, dot(n, -view) < 0.0);
        let leader = root + vec2<u32>(phase & 1u, phase >> 1u);
        if (local_idx >= 32u && params.history_valid != 0u && params.reflection_bounces == 1u
            && (params.jitter_x != 0.0 || params.jitter_y != 0.0) && all(leader <= limit)) {
            let other = textureLoad(normal_material_in, leader, 0);
            let delta = textureLoad(pos_depth_in, leader, 0).xyz - pos_depth.xyz;
            // Reject separate water levels and grazing rays spanning more
            // than a quarter voxel, even if the two face normals agree.
            reuse_light = all(other == normal_material) && abs(dot(delta, face)) < 0.01
                && dot(delta, delta) < 0.0625;
        }
        if (!reuse_light) {
            light.reflected = trace_water_above_surface(entry_pos, reflect(view, n), n, r_hat);
            light.visibility = trace_shadow_transmittance(entry_pos + n * 0.03, sun, 96.0);
            let refr_dir = normalize(refract(view, n, IOR_AIR / IOR_WATER));
            let refr_origin = entry_pos + refr_dir * 0.06;
            let hit = trace_water_medium(refr_origin, refr_dir, MAX_WATER_TRACE_DIST);
            light.refracted = shade_submerged(hit, refr_origin, refr_dir, r_hat, light.visibility);
            light.bed_distance = select(MAX_WATER_TRACE_DIST, hit.distance, hit.kind == 1u);
            if (local_idx < 32u) {
                light.surface = pos_depth.xyz;
                light.face = normal_material.xyz;
                quad_light[quad] = light;
            }
        }
    }
    workgroupBarrier();
    if (!valid) {
        return;
    }
    if (!water) {
        textureStore(hdr_out, coord, textureLoad(hdr_in, coord, 0));
        return;
    }
    if (reuse_light) {
        light = quad_light[quad];
        // Interpolate between neighbouring ray samples on the same plane.
        // Never filter across a shoreline, a step, or a workgroup boundary.
        let direction = vec2<i32>(gid) - vec2<i32>(root + vec2<u32>(phase & 1u, phase >> 1u));
        let q = vec2<i32>(i32(quad % 8u), i32(quad / 8u));
        var count = 1.0;
        for (var i = 1; i < 4; i++) {
            let delta_q = direction * vec2<i32>(i & 1, i >> 1);
            let tap = q + delta_q;
            if ((i == 3 && any(direction == vec2<i32>(0))) || all(delta_q == vec2<i32>(0)) || any(tap < vec2<i32>(0)) || any(tap >= vec2<i32>(8, 4))) {
                continue;
            }
            let other = quad_light[tap.y * 8 + tap.x];
            let delta = other.surface - pos_depth.xyz;
            if (all(other.face == normal_material.xyz) && dot(delta, delta) < 0.0625) {
                light.reflected += other.reflected;
                light.refracted += other.refracted;
                light.visibility += other.visibility;
                count += 1.0;
            }
        }
        light.reflected /= count;
        light.refracted /= count;
        light.visibility /= count;
    }
    let fresnel = fresnel_dielectric_exact(max(dot(-view, n), 0.001), IOR_AIR, IOR_WATER);
    let surf_sun_vis = light.visibility;
    let half_vec = normalize(sun - view);
    let n_dot_h = max(dot(n, half_vec), 0.0);
    let n_dot_l = max(dot(n, sun), 0.0);
    let n_dot_v = max(dot(-view, n), 0.001);
    let sun_fresnel = fresnel_dielectric_exact(dot(sun, half_vec), IOR_AIR, IOR_WATER);
    // Micro-slope variance contains the short waves below Gerstner scale.
    let roughness = sqrt(0.045);
    let glint = D_GGX(n_dot_h, roughness) * visibility_smith(n_dot_l, n_dot_v, roughness);
    let sun_glint = SUN_RADIANCE * sun_strength() * surf_sun_vis * (sun_fresnel * glint * n_dot_l);
    var water_col = mix(light.refracted, light.reflected, fresnel) + sun_glint;

    // Subtle organic shoreline contact foam where shallow water meets solid terrain.
    if (light.bed_distance < 0.55) {
        let shore_pos = pos_depth.xyz - atmo.planet_center_radius.xyz;
        let foam_uv = shore_pos.xz + shore_pos.y * vec2<f32>(0.6, 0.8);
        let foam_wave = 0.5 + 0.5 * sin(foam_uv.x * 5.2 + params.time_s * 1.9 + sin(foam_uv.y * 4.1 - params.time_s * 1.4));
        let shore = (1.0 - smoothstep(0.04, 0.55, light.bed_distance)) * smoothstep(0.32, 0.82, foam_wave);
        let foam_lit = (atmo.solar_irradiance_alt.rgb * surf_sun_vis * max(dot(sun, r_hat), 0.0) * 0.22
            + water_sky_sample(r_hat, r_hat) * 0.35);
        water_col = mix(water_col, foam_lit, shore * 0.58);
    }

    textureStore(hdr_out, coord, vec4<f32>(max(water_col, vec3<f32>(0.0)), 1.0));
}
