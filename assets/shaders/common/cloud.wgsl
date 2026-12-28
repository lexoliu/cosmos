const SUN_MARCH_STEPS: u32 = 6u;
// Extinction per metre for 0.3 g/m³ liquid water in 10 µm droplets:
// 3 * liquid water content / (2 * water density * effective radius).
const CLOUD_EXTINCTION: f32 = 0.045;
const MAX_CLOUD_MARCH_DIST: f32 = 16000.0;

fn remap_cloud(val: f32, lo: f32, hi: f32) -> f32 {
    return clamp((val - lo) / max(hi - lo, 1e-4), 0.0, 1.0);
}

/// Height shaping profile for cumulus/stratocumulus clouds (`h` in `[0, 1]`).
fn cloud_height_gradient(h: f32, cloud_type: f32) -> f32 {
    // Condensation starts over a narrow lifting level. A moist, unstable
    // column supports a taller turret than a shallow stratiform deck.
    let bottom = smoothstep(0.015, 0.08, h);
    let top_cut = mix(0.32, 1.0, cloud_type);
    let top = 1.0 - smoothstep(top_cut * mix(0.72, 0.50, cloud_type), top_cut, h);
    return bottom * top;
}

/// Sample cloud extinction density at planet-centered position `p_planet` (m).
/// Uses the CPU circulation grid's spherical axes and skips 32^3 detail
/// erosion during secondary sun-shadow marching (`include_detail = false`).
fn sample_cloud_density_ex(
    p_planet: vec3<f32>,
    include_detail: bool,
) -> f32 {
    let bottom_r = atmo.planet_center_radius.w;
    let cloud_base = atmo.cloud_shell.x;
    let cloud_top = atmo.cloud_shell.y;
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

    // Wind shear leans the top by eight seconds of local wind relative to
    // the base. Motions are tangential to the planetary shell at this point.
    let wind = atmo.wind_and_flags.xyz;
    let tangent = wind - dir * dot(wind, dir);
    let parcel = p_advected - tangent * (8.0 * h * h);
    // Four base cells per tile give a dominant horizontal scale of 780 m.
    let base_uvw = parcel * 0.00032 + dir * (h * 0.06);
    let shape = textureSampleLevel(cloud_base_noise, repeat_sampler, base_uvw, 0.0);
    let billows = dot(shape.gba, vec3<f32>(0.625, 0.25, 0.125));
    let base = mix(shape.r, billows, 0.26) * height_grad;
    let shaped = remap_cloud(base, 1.0 - coverage, 1.0);
    if (shaped <= 0.001) {
        return 0.0;
    }
    var final_density = shaped;
    if (include_detail) {
        // Rise at 1.5 m/s in convective columns. The same cellular field
        // breaks the underside into wisps and rounds the ascending turrets.
        let detail_uvw = (parcel - dir * (params.time_s * 1.5 * cloud_type)) * 0.0025;
        let detail = textureSampleLevel(cloud_detail_noise, repeat_sampler, detail_uvw, 0.0).rgb;
        let erosion = dot(detail, vec3<f32>(0.5, 0.32, 0.18));
        let edge = mix(erosion, 1.0 - erosion, smoothstep(0.06, 0.37, h));
        final_density = remap_cloud(shaped, 0.34 * edge, 1.0);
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

// Clip the near cloud interval against this planet and the first opaque hit.
// A camera above the shell must not see the far side through the ground.
fn cloud_interval(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> vec2<f32> {
    let radius = atmo.planet_center_radius.w;
    let inner = radius + atmo.cloud_shell.x;
    let outer = radius + atmo.cloud_shell.y;
    let hit = atmo_intersect_sphere(origin, dir, vec3<f32>(0.0), outer);
    if (hit.y <= 0.0) {
        return vec2<f32>(0.0);
    }
    let base = atmo_intersect_sphere(origin, dir, vec3<f32>(0.0), inner);
    let r = length(origin);
    let start = select(max(hit.x, 0.0), base.y, r < inner);
    var end = min(hit.y, start + MAX_CLOUD_MARCH_DIST);
    if (base.x > 0.0) {
        end = min(end, base.x);
    }
    if (r < inner && dot(origin, dir) < 0.0) {
        let ground = atmo_intersect_sphere(origin, dir, vec3<f32>(0.0), radius);
        if (ground.x > 0.0 || r <= radius) {
            end = min(end, max(ground.x, 0.0));
        }
    }
    if (max_distance > 0.0) {
        end = min(end, max_distance);
    }
    return vec2<f32>(start, end);
}

// Bias the shadow samples toward the nearest billows. Use the real exit
// of the shell even for a light grazing the cloud base.
fn cloud_sun_tau(point: vec3<f32>, sun: vec3<f32>) -> f32 {
    let path = cloud_interval(point, sun, 0.0);
    let span = path.y - path.x;
    var optical_depth = 0.0;
    var prev = path.x;
    for (var i = 1u; i <= SUN_MARCH_STEPS; i += 1u) {
        let fraction = f32(i) / f32(SUN_MARCH_STEPS);
        let next = path.x + span * fraction * fraction;
        let sp = point + sun * (0.5 * (prev + next));
        optical_depth += sample_cloud_density_ex(sp, false) * (next - prev);
        prev = next;
    }
    return optical_depth * CLOUD_EXTINCTION;
}

// The direct beam needs the low extinction cutoff over the entire
// solar footprint, including the pixel filter at low resolution.
const CLOUD_SOLAR_COS = 0.999;

// Premultiplied radiance and opacity of only the obscuring cloud layer.
fn cloud_transport(view: vec3<f32>, hit_depth: f32, steps: u32, jitter: f32) -> vec4<f32> {
    if (atmo.wind_and_flags.w < 0.5 || atmo.cloud_shell.w <= 1e-4) {
        return vec4<f32>(0.0);
    }
    let origin = -atmo.planet_center_radius.xyz;
    let path = cloud_interval(origin, view, hit_depth);
    if (path.y <= path.x) {
        return vec4<f32>(0.0);
    }

    let bottom_r = atmo.planet_center_radius.w;
    let top_r = atmo.atmo_radii_scales.x;
    let dt = (path.y - path.x) / f32(steps);
    let sun = sun_dir();
    let cosine = clamp(dot(view, sun), -1.0, 1.0);
    let solar = atmo.solar_irradiance_alt.rgb;
    // The solar disc is thousands of times brighter than a typical cloud.
    let direct = cosine > CLOUD_SOLAR_COS;
    let cutoff = select(0.01, 1e-6, direct);
    var trans = 1.0;
    var light = vec3<f32>(0.0);
    var distance_moment = 0.0;
    var t = path.x + jitter * dt;
    var empty = 0u;
    for (var i = 0u; i < steps; i++) {
        if (trans < cutoff || t >= path.y) {
            break;
        }
        let coarse = CLOUD_SKIP_EMPTY && !direct && empty >= 3u;
        let p = origin + view * t;
        let density = sample_cloud_density_ex(p, !coarse);
        if (density <= 1e-4) {
            empty += 1u;
            t += select(dt, dt * 2.0, coarse);
            continue;
        }
        if (coarse) {
            empty = 0u;
            t -= dt;
            continue;
        }
        empty = 0u;
        let r = length(p);
        let mu = dot(p / r, sun);
        let horizon = -sqrt(max(1.0 - (bottom_r/r) * (bottom_r/r), 0.0));
        let visible = smoothstep(horizon - SUN_DISC_ANGULAR_RADIUS, horizon + SUN_DISC_ANGULAR_RADIUS, mu);
        let height = (r - bottom_r - atmo.cloud_shell.x) / (atmo.cloud_shell.y - atmo.cloud_shell.x);
        let ambient = textureSampleLevel(multiscatter_lut, linear_sampler,
            multiscatter_lut_uv(r, mu, bottom_r, top_r), 0.0).rgb;
        var incident = solar * ambient * smoothstep(horizon - 0.18, horizon + 0.08, mu);
        if (visible > 0.0) {
            let beam = textureSampleLevel(transmittance_lut, linear_sampler,
                transmittance_lut_uv(r, mu, bottom_r, top_r), 0.0).rgb;
            let tau = cloud_sun_tau(p, sun);
            // Sky and diffuse bounce illuminate the lower cloud independently
            // of the direct lobe. The open-sky fraction increases toward the top.
            let zenith = sky_at(p / r, p / r);
            incident += zenith * mix(0.28, 0.85, height)
                + solar * beam * visible * cloud_multi_scatter(tau, cosine);
        }
        let sample_trans = exp(-density * CLOUD_EXTINCTION * dt);
        let weight = trans * (1.0 - sample_trans);
        light += weight * incident;
        distance_moment += weight * t;
        trans *= sample_trans;
        t += dt;
    }
    let alpha = 1.0 - trans;
    if (alpha <= 1e-5) {
        return vec4<f32>(0.0);
    }
    // The background already includes air all the way to the eye. Replace
    // only the obscured fraction, using its optical centre for the near air.
    let shell = atmo_intersect_sphere(origin, view, vec3<f32>(0.0), top_r);
    let start = max(0.0, shell.x);
    let segment = max(0.0, distance_moment / alpha - start);
    let phase = vec2<f32>(rayleigh_phase(cosine), henyey_greenstein(cosine, atmo.atmo_radii_scales.w));
    let air = air_segment(origin + view * (start + 0.5 * segment), segment, sun, phase, vec3<f32>(1.0));
    return vec4<f32>(light * air.transmission + air.scatter * alpha, alpha);
}

fn cloud_view(view: vec3<f32>, bg: vec3<f32>, hit_depth: f32, steps: u32, jitter: f32) -> vec3<f32> {
    let layer = cloud_transport(view, hit_depth, steps, jitter);
    return max(bg * (1.0 - layer.a) + layer.rgb, vec3<f32>(0.0));
}
