// Precomputes per-planet Bruneton/Hillaire atmospheric LUTs from `AtmosphereParams`:
//   - `main`: 256x64 transmittance LUT (altitude, sun zenith cosine) -> RGB transmittance
//   - `multiscatter_main`: 32x32 multi-scattering LUT (sun zenith cosine, altitude) -> RGB psi_ms
//
// Regenerated on GPU whenever the active planet's `AtmosphereConfig` changes.

//!include "common/types.wgsl"
//!include "common/camera.wgsl"
//!include "common/sky.wgsl"

@group(0) @binding(0) var<uniform> atmo: AtmosphereParams;
@group(0) @binding(1) var transmittance_in: texture_2d<f32>;
@group(0) @binding(2) var lut_sampler: sampler;
@group(0) @binding(3) var transmittance_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var multiscatter_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var<uniform> params: Params;

const TRANSMITTANCE_W: u32 = 256u;
const TRANSMITTANCE_H: u32 = 64u;
const MULTISCATTER_SIZE: u32 = 32u;
const TRANSMITTANCE_STEPS: u32 = 40u;
const MULTISCATTER_DIRS: u32 = 64u;
const MULTISCATTER_STEPS: u32 = 20u;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= TRANSMITTANCE_W || gid.y >= TRANSMITTANCE_H) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    if (atmo.wind_and_flags.w < 0.5 || atmo.rayleigh_scattering.w <= 1e-6) {
        textureStore(transmittance_out, coord, vec4<f32>(1.0, 1.0, 1.0, 1.0));
        return;
    }

    let bottom_r = max(atmo.planet_center_radius.w, 1.0);
    let top_r = max(atmo.atmo_radii_scales.x, bottom_r + 1.0);
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5, 0.5))
        / vec2<f32>(f32(TRANSMITTANCE_W), f32(TRANSMITTANCE_H));
    let r_mu = transmittance_uv_to_rmu(uv, bottom_r, top_r);
    let r = r_mu.x;
    let mu = r_mu.y;

    let dist_top = atmo_distance_to_top(r, mu, top_r);
    let dt = dist_top / f32(TRANSMITTANCE_STEPS);
    var optical_depth = vec3<f32>(0.0);

    for (var i = 0u; i < TRANSMITTANCE_STEPS; i += 1u) {
        let t = (f32(i) + 0.5) * dt;
        let sample_r = sqrt(max(r * r + t * t + 2.0 * r * mu * t, bottom_r * bottom_r));
        let alt = max(sample_r - bottom_r, 0.0);
        optical_depth += atmo_extinction_at(alt, atmo) * dt;
    }

    let transmittance = exp(-optical_depth);
    textureStore(transmittance_out, coord, vec4<f32>(transmittance, 1.0));
}

/// Fibonacci sphere direction for isotropic multi-scattering integration.
fn fibonacci_sphere_dir(i: u32, n: u32) -> vec3<f32> {
    let golden_angle = 2.399963229728653;
    let y = 1.0 - (2.0 * (f32(i) + 0.5)) / f32(n);
    let radius = sqrt(max(1.0 - y * y, 0.0));
    let theta = golden_angle * f32(i);
    return vec3<f32>(cos(theta) * radius, y, sin(theta) * radius);
}

@compute @workgroup_size(8, 8, 1)
fn multiscatter_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= MULTISCATTER_SIZE || gid.y >= MULTISCATTER_SIZE) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    if (atmo.wind_and_flags.w < 0.5 || atmo.rayleigh_scattering.w <= 1e-6) {
        textureStore(multiscatter_out, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let bottom_r = max(atmo.planet_center_radius.w, 1.0);
    let top_r = max(atmo.atmo_radii_scales.x, bottom_r + 1.0);
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5, 0.5))
        / vec2<f32>(f32(MULTISCATTER_SIZE), f32(MULTISCATTER_SIZE));
    let sun_cos = uv.x * 2.0 - 1.0;
    let sun_sin = sqrt(max(1.0 - sun_cos * sun_cos, 0.0));
    let sun_dir_local = vec3<f32>(sun_sin, sun_cos, 0.0);
    let r = mix(bottom_r + 0.5, top_r - 0.5, uv.y);
    let origin = vec3<f32>(0.0, r, 0.0);

    let iso_phase = 1.0 / (4.0 * SKY_PI);
    let ground_albedo = vec3<f32>(atmo.ozone_absorption_ground.w);

    var lum_total = vec3<f32>(0.0);
    var f_ms_total = vec3<f32>(0.0);

    for (var d = 0u; d < MULTISCATTER_DIRS; d += 1u) {
        let dir = fibonacci_sphere_dir(d, MULTISCATTER_DIRS);
        let top_hit = atmo_intersect_sphere(origin, dir, vec3<f32>(0.0), top_r);
        let ground_hit = atmo_intersect_sphere(origin, dir, vec3<f32>(0.0), bottom_r);
        let hits_ground = ground_hit.x > 0.0;
        let t_max = select(top_hit.y, ground_hit.x, hits_ground);
        if (t_max <= 0.0) {
            continue;
        }

        let dt = t_max / f32(MULTISCATTER_STEPS);
        var throughput = vec3<f32>(1.0);
        var lum = vec3<f32>(0.0);
        var f_ms = vec3<f32>(0.0);

        for (var s = 0u; s < MULTISCATTER_STEPS; s += 1u) {
            let t = (f32(s) + 0.5) * dt;
            let p = origin + dir * t;
            let p_r = length(p);
            let alt = max(p_r - bottom_r, 0.0);
            let dens = atmo_density_at(alt, atmo);
            let sigma_s = atmo.rayleigh_scattering.rgb * dens.x
                + atmo.mie_scattering_extinction.rgb * dens.y;
            let sigma_t = max(atmo_extinction_at(alt, atmo), vec3<f32>(1e-7));
            let step_trans = exp(-sigma_t * dt);

            let up = p / max(p_r, 1e-4);
            let s_mu = dot(up, sun_dir_local);
            let t_uv = transmittance_lut_uv(p_r, s_mu, bottom_r, top_r);
            let sun_trans = textureSampleLevel(transmittance_in, lut_sampler, t_uv, 0.0).rgb;
            let sun_hit_ground = atmo_intersect_sphere(p, sun_dir_local, vec3<f32>(0.0), bottom_r);
            let visible = select(1.0, 0.0, sun_hit_ground.x > 0.0);

            let integ = (vec3<f32>(1.0) - step_trans) / sigma_t;
            lum += throughput * sigma_s * iso_phase * sun_trans * visible * integ;
            f_ms += throughput * sigma_s * integ;
            throughput *= step_trans;
        }

        if (hits_ground) {
            let hit_p = origin + dir * t_max;
            let hit_up = normalize(hit_p);
            let n_dot_l = max(dot(hit_up, sun_dir_local), 0.0);
            let t_uv = transmittance_lut_uv(bottom_r, dot(hit_up, sun_dir_local), bottom_r, top_r);
            let sun_trans = textureSampleLevel(transmittance_in, lut_sampler, t_uv, 0.0).rgb;
            lum += throughput * (ground_albedo / SKY_PI) * n_dot_l * sun_trans;
        }

        lum_total += lum;
        f_ms_total += f_ms;
    }

    let inv_dirs = 1.0 / f32(MULTISCATTER_DIRS);
    let l_2nd = lum_total * inv_dirs;
    let f_ms_avg = clamp(f_ms_total * inv_dirs, vec3<f32>(0.0), vec3<f32>(0.95));
    let psi_ms = l_2nd / max(vec3<f32>(1.0) - f_ms_avg, vec3<f32>(0.05));
    textureStore(multiscatter_out, coord, vec4<f32>(psi_ms, 1.0));
}
