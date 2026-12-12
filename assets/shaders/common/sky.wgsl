// Analytical sky and aerial perspective.
//
// There used to be three divergent copies of `sky_radiance` — in the
// atmosphere, GI and reflection passes — so reflections and indirect light
// sampled a visibly different sky from the one drawn behind them: no sun disc,
// no Mie forward scattering, a different horizon ramp. They share this one now,
// which is both the consistency fix and the better-looking version.
//
// Rayleigh/Mie coefficients are in the same units the atmosphere pass has
// always used; they are tuned for looks rather than derived from an absolute
// radiometric model.

const RAYLEIGH_BETA: vec3<f32> = vec3<f32>(0.0058, 0.0135, 0.0331);
const MIE_BETA: f32 = 0.012;
const SUN_TINT: vec3<f32> = vec3<f32>(1.85, 1.55, 1.10);
const ZENITH_TINT: vec3<f32> = vec3<f32>(0.42, 0.62, 0.95);
const HORIZON_TINT: vec3<f32> = vec3<f32>(0.85, 0.88, 0.92);
const NIGHT_TINT: vec3<f32> = vec3<f32>(0.012, 0.018, 0.04);
const GROUND_TINT: vec3<f32> = vec3<f32>(0.10, 0.11, 0.13);

/// Sky brightness relative to a sunlit diffuse surface.
///
/// The tints above are chromaticities; this sets their magnitude. At the
/// implicit 1.0 they used to carry, the sky sat at roughly twice the radiance
/// of sunlit ground and landed in AgX's desaturating shoulder — it tone-mapped
/// to flat white instead of blue, and dragged the rest of the frame's contrast
/// with it. A real daytime sky is a fraction of a sunlit surface, which is what
/// this restores. Eye adaptation makes up the overall level.
const SKY_INTENSITY: f32 = 0.30;

fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = 1.0 + g2 - 2.0 * g * cos_theta;
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(max(denom, 0.0001), 1.5));
}

fn rayleigh_phase(cos_theta: f32) -> f32 {
    return (3.0 / (16.0 * 3.14159265)) * (1.0 + cos_theta * cos_theta);
}

/// Sky radiance along a view direction, including the sun disc.
///
/// `include_sun_disc` is false for indirect sampling: a GI or reflection ray
/// that happens to land within the sun's 0.05° disc would otherwise return a
/// 25x spike and show up as a single blazing white pixel, since neither pass
/// has the sample count to average it away.
fn sky_radiance_ex(view_dir: vec3<f32>, include_sun_disc: bool) -> vec3<f32> {
    let sun = sun_dir();
    let height = clamp(view_dir.y * 0.5 + 0.5, 0.0, 1.0);
    let zenith = mix(HORIZON_TINT, ZENITH_TINT, smoothstep(0.05, 0.85, height));
    let cos_theta = clamp(dot(view_dir, sun), -1.0, 1.0);

    var color = zenith;
    color += RAYLEIGH_BETA * rayleigh_phase(cos_theta) * 12.0;
    color += SUN_TINT * henyey_greenstein(cos_theta, 0.78) * MIE_BETA * 6.0;
    color *= SKY_INTENSITY;

    // The disc is scaled separately: it is the one part of the sky that should
    // clip, and dimming it with the rest would flatten sunsets and kill bloom.
    if (include_sun_disc) {
        if (cos_theta > 0.9995) {
            color += SUN_TINT * 25.0;
        } else if (cos_theta > 0.9985) {
            let t = (cos_theta - 0.9985) / 0.0010;
            color += SUN_TINT * (4.0 + t * 12.0);
        }
    }

    // Below the horizon the sky fades into ground bounce.
    if (view_dir.y < 0.0) {
        let depth = clamp(-view_dir.y, 0.0, 1.0);
        color = mix(color, GROUND_TINT, depth * 0.85);
    }

    // Day/night dimming: as the sun sets the sky falls off toward a dark blue
    // astronomical twilight rather than cutting to black.
    let day_factor = clamp(sun.y * 1.5 + 0.15, 0.04, 1.0);
    color = mix(NIGHT_TINT, color * day_factor, day_factor);

    return max(color, vec3<f32>(0.0));
}

fn sky_radiance(view_dir: vec3<f32>) -> vec3<f32> {
    return sky_radiance_ex(view_dir, true);
}

/// Sky for indirect rays: same sky, no sun disc.
fn sky_radiance_indirect(view_dir: vec3<f32>) -> vec3<f32> {
    return sky_radiance_ex(view_dir, false);
}

/// Optical density along a view ray, per voxel.
///
/// One voxel is one metre (spec 03), so this scales the Rayleigh/Mie
/// coefficients into a per-metre extinction. It used to be 0.18, which put blue
/// extinction at 8.1e-3 per metre — a visibility range of roughly 150 m. Every
/// surface more than a few dozen voxels away collapsed into the same flat
/// pastel wash, which is most of why the image read as low contrast and
/// colourless. At this density the haze reads as depth across the render
/// distance and only closes in near the planet's horizon, which is the range
/// spec 05 wants it to mask LOD transitions over.
const ATMOSPHERE_DENSITY: f32 = 0.014;

fn extinction_factor(distance: f32) -> vec3<f32> {
    return exp(-distance * (RAYLEIGH_BETA + vec3<f32>(MIE_BETA)) * ATMOSPHERE_DENSITY);
}

fn aerial_perspective(distance: f32, view_dir: vec3<f32>) -> vec3<f32> {
    let cos_theta = clamp(dot(view_dir, sun_dir()), -1.0, 1.0);
    // Scaled by SKY_INTENSITY like the sky itself: the haze over a distant
    // surface is the same air seen against the same sun, so if the two are on
    // different scales the horizon reads brighter than the sky above it.
    let scatter =
        ZENITH_TINT * SKY_INTENSITY * (0.65 + 0.35 * smoothstep(-0.2, 1.0, cos_theta));
    return scatter * (vec3<f32>(1.0) - extinction_factor(distance));
}
