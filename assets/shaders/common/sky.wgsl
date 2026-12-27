// Shared Bruneton/Hillaire atmospheric scattering, phase functions, and
// lightweight analytical sky helpers for secondary passes (GI, reflections,
// direct shade ambient).
//
// `AtmosphereParams` mirrors `AtmosphereGpu` in `render/src/atmosphere.rs`.
// Passes that bind the precomputed 256x64 transmittance LUT and 32x32
// multi-scattering LUT call `sample_transmittance_lut`, `sample_multiscatter_lut`,
// and `integrate_atmosphere_lut` for full PlanetDef-driven physical skies.

const SKY_PI: f32 = 3.14159265359;
const RAYLEIGH_BETA: vec3<f32> = vec3<f32>(0.0058, 0.0135, 0.0331);
const MIE_BETA: f32 = 0.012;
const SUN_TINT: vec3<f32> = vec3<f32>(1.85, 1.55, 1.10);
const ZENITH_TINT: vec3<f32> = vec3<f32>(0.42, 0.62, 0.95);
const HORIZON_TINT: vec3<f32> = vec3<f32>(0.85, 0.88, 0.92);
const NIGHT_TINT: vec3<f32> = vec3<f32>(0.012, 0.018, 0.04);
const GROUND_TINT: vec3<f32> = vec3<f32>(0.10, 0.11, 0.13);
const SKY_INTENSITY: f32 = 0.44;

/// Per-planet Bruneton/Hillaire atmosphere parameters derived from `PlanetDef`
/// scale heights, surface pressure, and gas scattering composition.
struct AtmosphereParams {
    /// `xyz` = camera-relative planet centre (m), `w` = solid planet radius (m).
    planet_center_radius: vec4<f32>,
    /// `x` = atmosphere top radius (m), `y` = Rayleigh scale height (m),
    /// `z` = Mie scale height (m), `w` = Mie anisotropy g.
    atmo_radii_scales: vec4<f32>,
    /// `rgb` = Rayleigh scattering coefficient (m^-1), `w` = density multiplier (0 = airless).
    rayleigh_scattering: vec4<f32>,
    /// `rgb` = Mie scattering coefficient (m^-1), `w` = Mie extinction coefficient (m^-1).
    mie_scattering_extinction: vec4<f32>,
    /// `rgb` = Ozone / trace gas absorption coefficient (m^-1), `w` = ground albedo.
    ozone_absorption_ground: vec4<f32>,
    /// `rgb` = solar irradiance at top of atmosphere, `w` = camera altitude above surface (m).
    solar_irradiance_alt: vec4<f32>,
    /// `xyz` = wind velocity (m/s), `w` = atmosphere active flag (1.0 or 0.0).
    wind_and_flags: vec4<f32>,
    /// `x` = cloud base altitude (m), `y` = cloud top altitude (m),
    /// `z` = cloud coverage bias, `w` = cloud density multiplier.
    cloud_shell: vec4<f32>,
    // Geographic spin pole and acceleration at the surface in m/s².
    spin_gravity: vec4<f32>,
    // Accumulated wind displacement for sub-grid cloud detail in metres.
    cloud_drift: vec4<f32>,
}

fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = 1.0 + g2 - 2.0 * g * cos_theta;
    return (1.0 - g2) / (4.0 * SKY_PI * pow(max(denom, 0.0001), 1.5));
}

fn dual_lobe_henyey_greenstein(cos_theta: f32, g_fwd: f32, g_back: f32, blend: f32) -> f32 {
    return mix(
        henyey_greenstein(cos_theta, g_back),
        henyey_greenstein(cos_theta, g_fwd),
        blend,
    );
}

fn rayleigh_phase(cos_theta: f32) -> f32 {
    return (3.0 / (16.0 * SKY_PI)) * (1.0 + cos_theta * cos_theta);
}

/// Ray-sphere intersection from `origin` along unit `dir` against sphere
/// centered at `center` with `radius`. Returns `vec2(t_near, t_far)`, or
/// `vec2(-1.0, -1.0)` when there is no intersection.
fn atmo_intersect_sphere(origin: vec3<f32>, dir: vec3<f32>, center: vec3<f32>, radius: f32) -> vec2<f32> {
    let oc = origin - center;
    let b = dot(oc, dir);
    let c = dot(oc, oc) - radius * radius;
    let disc = b * b - c;
    if (disc < 0.0) {
        return vec2<f32>(-1.0, -1.0);
    }
    let root = sqrt(disc);
    return vec2<f32>(-b - root, -b + root);
}

/// Distance to top atmosphere boundary from radius `r` along zenith cosine `mu`.
fn atmo_distance_to_top(r: f32, mu: f32, top_radius: f32) -> f32 {
    let disc = max(r * r * (mu * mu - 1.0) + top_radius * top_radius, 0.0);
    return max(-r * mu + sqrt(disc), 0.0);
}

/// Bruneton/Hillaire UV mapping from `(r, mu)` to transmittance LUT `[0, 1]^2`.
fn transmittance_lut_uv(r: f32, mu: f32, bottom_radius: f32, top_radius: f32) -> vec2<f32> {
    let r_clamped = clamp(r, bottom_radius, top_radius);
    let h_max = sqrt(max(top_radius * top_radius - bottom_radius * bottom_radius, 1.0));
    let rho = sqrt(max(r_clamped * r_clamped - bottom_radius * bottom_radius, 0.0));
    let d = atmo_distance_to_top(r_clamped, mu, top_radius);
    let d_min = top_radius - r_clamped;
    let d_max = rho + h_max;
    let u = clamp((d - d_min) / max(d_max - d_min, 1e-4), 0.0, 1.0);
    let v = clamp(rho / h_max, 0.0, 1.0);
    return vec2<f32>(u, v);
}

/// Inverse Bruneton/Hillaire mapping from LUT UV `[0, 1]^2` to `(r, mu)`.
fn transmittance_uv_to_rmu(uv: vec2<f32>, bottom_radius: f32, top_radius: f32) -> vec2<f32> {
    let h_max = sqrt(max(top_radius * top_radius - bottom_radius * bottom_radius, 1.0));
    let rho = h_max * clamp(uv.y, 0.0, 1.0);
    let r = sqrt(rho * rho + bottom_radius * bottom_radius);
    let d_min = top_radius - r;
    let d_max = rho + h_max;
    let d = d_min + clamp(uv.x, 0.0, 1.0) * (d_max - d_min);
    var mu = 1.0;
    if (d > 1e-4) {
        mu = (h_max * h_max - rho * rho - d * d) / max(2.0 * r * d, 1e-4);
    }
    return vec2<f32>(r, clamp(mu, -1.0, 1.0));
}

/// UV mapping for the 32x32 multi-scattering LUT indexed by `(sun_cos, altitude_frac)`.
fn multiscatter_lut_uv(r: f32, sun_cos: f32, bottom_radius: f32, top_radius: f32) -> vec2<f32> {
    let u = clamp(sun_cos * 0.5 + 0.5, 0.0, 1.0);
    let v = clamp((r - bottom_radius) / max(top_radius - bottom_radius, 1.0), 0.0, 1.0);
    return vec2<f32>(u, v);
}

/// Exponential Rayleigh density, Mie density, and ozone tent profile at `altitude_m`.
fn atmo_density_at(altitude_m: f32, atmo: AtmosphereParams) -> vec3<f32> {
    let h = max(altitude_m, 0.0);
    let h_r = max(atmo.atmo_radii_scales.y, 1.0);
    let h_m = max(atmo.atmo_radii_scales.z, 1.0);
    let atmo_h = max(atmo.atmo_radii_scales.x - atmo.planet_center_radius.w, 1.0);
    let rayleigh = exp(-h / h_r);
    let mie = exp(-h / h_m);
    // Ozone layer peaks at ~40% of atmosphere height with width ~25%.
    let ozone_center = atmo_h * 0.40;
    let ozone_width = max(atmo_h * 0.25, 1.0);
    let ozone = max(0.0, 1.0 - abs(h - ozone_center) / ozone_width);
    return vec3<f32>(rayleigh, mie, ozone) * atmo.rayleigh_scattering.w;
}

/// Extinction coefficient (m^-1) at `altitude_m`.
fn atmo_extinction_at(altitude_m: f32, atmo: AtmosphereParams) -> vec3<f32> {
    return atmo_extinction_from_density(atmo_density_at(altitude_m, atmo), atmo);
}

fn atmo_extinction_from_density(d: vec3<f32>, atmo: AtmosphereParams) -> vec3<f32> {
    let beta_r = atmo.rayleigh_scattering.rgb * d.x;
    let beta_m = vec3<f32>(atmo.mie_scattering_extinction.w) * d.y;
    let beta_o = atmo.ozone_absorption_ground.rgb * d.z;
    return beta_r + beta_m + beta_o;
}

/// Non-linear froxel depth mapping covering `[FROXEL_NEAR_M, FROXEL_FAR_M]`.
const FROXEL_NEAR_M: f32 = 1.0;
const FROXEL_FAR_M: f32 = 4096.0;

fn froxel_slice_to_depth(slice_frac: f32) -> f32 {
    let f = clamp(slice_frac, 0.0, 1.0);
    return FROXEL_NEAR_M + (FROXEL_FAR_M - FROXEL_NEAR_M) * f * f;
}

fn froxel_depth_to_slice(depth_m: f32) -> f32 {
    let norm = clamp((depth_m - FROXEL_NEAR_M) / (FROXEL_FAR_M - FROXEL_NEAR_M), 0.0, 1.0);
    return sqrt(norm);
}

/// Analytical sky radiance along a view direction, including the sun disc.
/// Used by secondary passes (`gi.wgsl`, `reflect.wgsl`, `shade.wgsl`) that do
/// not bind the full Bruneton LUTs.
fn sky_at(view_dir: vec3<f32>, up: vec3<f32>, include_sun_disc: bool) -> vec3<f32> {
    let sun = sun_dir();
    let elevation = dot(view_dir, up);
    let height = clamp(elevation * 0.5 + 0.5, 0.0, 1.0);
    let zenith = mix(HORIZON_TINT, ZENITH_TINT, smoothstep(0.05, 0.85, height));
    let cos_theta = clamp(dot(view_dir, sun), -1.0, 1.0);

    var color = zenith;
    color += RAYLEIGH_BETA * rayleigh_phase(cos_theta) * 12.0;
    color += SUN_TINT * henyey_greenstein(cos_theta, 0.78) * MIE_BETA * 6.0;
    color *= SKY_INTENSITY;

    if (include_sun_disc) {
        if (cos_theta > 0.9995) {
            color += SUN_TINT * 25.0;
        } else if (cos_theta > 0.9985) {
            let t = (cos_theta - 0.9985) / 0.0010;
            color += SUN_TINT * (4.0 + t * 12.0);
        }
    }

    if (elevation < 0.0) {
        let depth = clamp(-elevation, 0.0, 1.0);
        color = mix(color, GROUND_TINT, depth * 0.85);
    }

    let day_factor = clamp(dot(sun, up) * 1.5 + 0.15, 0.0, 1.0);
    color = mix(NIGHT_TINT, color, day_factor) * params.sky_filter;

    return max(color, vec3<f32>(0.0));
}

fn sky_radiance_ex(view_dir: vec3<f32>, include_sun_disc: bool) -> vec3<f32> {
    return sky_at(view_dir, params.local_up, include_sun_disc);
}

fn sky_radiance(view_dir: vec3<f32>) -> vec3<f32> {
    return sky_radiance_ex(view_dir, true);
}

/// Sky for indirect rays: same sky, no sun disc.
fn sky_radiance_indirect(view_dir: vec3<f32>) -> vec3<f32> {
    return sky_radiance_ex(view_dir, false);
}

const ATMOSPHERE_DENSITY: f32 = 0.014;

fn extinction_factor(distance: f32) -> vec3<f32> {
    return exp(-distance * (RAYLEIGH_BETA + vec3<f32>(MIE_BETA)) * ATMOSPHERE_DENSITY);
}

fn aerial_perspective(distance: f32, view_dir: vec3<f32>) -> vec3<f32> {
    let cos_theta = clamp(dot(view_dir, sun_dir()), -1.0, 1.0);
    let scatter =
        ZENITH_TINT * SKY_INTENSITY * (0.65 + 0.35 * smoothstep(-0.2, 1.0, cos_theta));
    return scatter * (vec3<f32>(1.0) - extinction_factor(distance));
}
