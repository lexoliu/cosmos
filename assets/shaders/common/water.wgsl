const IOR_AIR: f32 = 1.0;
const IOR_WATER: f32 = 1.333;
/// Physical refractive indices of liquid water across R (656 nm), G (532 nm),
/// and B (450 nm) for chromatic dispersion along the Snell's window critical rim.
const IOR_WATER_RGB: vec3<f32> = vec3<f32>(1.331, 1.335, 1.343);
/// Beer-Lambert spectral absorption coefficient (m^-1): red attenuates rapidly
/// while blue-green penetrates metres deeper.
const WATER_ABSORPTION: vec3<f32> = vec3<f32>(0.38, 0.13, 0.055);
// Clear coastal water, 50 m scattering mean free path at 532 nm.
// The particulate power law b(lambda) = b(532) * 532/lambda uses
// the same three wavelengths as dispersion above.
const WATER_SCATTERING = (0.02 * 532.0) / vec3<f32>(656.0, 532.0, 450.0);
const MAX_WATER_TRACE_DIST: f32 = 64.0;
const MAX_WATER_STEPS: u32 = 128u;

/// Local planetary radial up vector `r_hat` at `world_pos`.
fn radial_up_at(world_pos: vec3<f32>) -> vec3<f32> {
    let delta = (world_pos - camera_origin()) - atmo.planet_center_radius.xyz;
    let len = length(delta);
    if (len < 1e-3) {
        return params.local_up;
    }
    return delta / len;
}

// Six wave bands on the six antipodal axes of an icosahedron. A change
// in wind redistributes energy between travelling waves without rotating
// the entire phase field around the centre of the planet.
struct WaveBand {
    axis: vec3<f32>,
    k: f32, // angular wavenumber, rad/m
    height: f32, // amplitude, m
}

const GOLDEN_RATIO = 1.61803398875;
const WAVE_AXIS_SCALE = 0.52573111212; // 1 / sqrt(1 + phi²)
const WAVES = array<WaveBand, 6>(
    WaveBand(vec3<f32>(GOLDEN_RATIO, 0.0, 1.0), 0.62, 0.065),
    WaveBand(vec3<f32>(-1.0, GOLDEN_RATIO, 0.0), 1.15, 0.042),
    WaveBand(vec3<f32>(0.0, -1.0, GOLDEN_RATIO), 2.05, 0.024),
    WaveBand(vec3<f32>(-GOLDEN_RATIO, 0.0, 1.0), 3.40, 0.013),
    WaveBand(vec3<f32>(1.0, GOLDEN_RATIO, 0.0), 6.6, 0.0045),
    WaveBand(vec3<f32>(0.0, 1.0, GOLDEN_RATIO), 11.2, 0.0028),
);

// For a stationary observer, phase evolves according to the deep-water
// dispersion relation omega² = g k. The two components are height and
// phase derivative. Both are needed to map slope and curvature consistently.
fn wave_profile(wave: WaveBand, p: vec3<f32>, wind: vec3<f32>, axis: vec3<f32>) -> vec2<f32> {
    let space = dot(p, axis) * wave.k;
    let time = params.time_s * sqrt(atmo.spin_gravity.w * wave.k);
    let velocity = dot(wind, axis);
    // Preserve swell in calm weather. Wind-generated waves reach their
    // full steepness along the wind at a fresh breeze (about 10 m/s).
    let swell = 0.10;
    let growth = min(abs(velocity) * 0.10, 1.25);
    let phase = space - time;
    let reverse = space + time;
    return wave.height * (
        vec2<f32>(sin(phase), cos(phase)) * (swell + select(0.0, growth, velocity >= 0.0))
        + vec2<f32>(sin(reverse), cos(reverse)) * select(growth, 0.0, velocity >= 0.0)
    );
}

fn radial_gerstner_normal(world_pos: vec3<f32>, r_hat: vec3<f32>) -> vec3<f32> {
    let p = (world_pos - camera_origin()) - atmo.planet_center_radius.xyz;
    let wind = atmo.wind_and_flags.xyz;
    let tangent_wind = wind - r_hat * dot(wind, r_hat);
    let fade = 1.0 - smoothstep(10.0, 38.0, length(world_pos - camera_origin()));
    var grad = vec3<f32>(0.0);
    for (var i = 0u; i < 6u; i += 1u) {
        let wave = WAVES[i];
        let axis = wave.axis * WAVE_AXIS_SCALE;
        let slope = wave.k * wave_profile(wave, p, tangent_wind, axis).y;
        grad += axis * (slope * select(1.0, fade, i >= 4u));
    }
    return normalize(r_hat - (grad - r_hat * dot(grad, r_hat)));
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

// A hit with material zero is an actual water/air interface. A miss
// means the ray exhausted its optical range without seeing an interface.
fn trace_water_static(origin: vec3<f32>, dir: vec3<f32>, max_dist: f32) -> RayHit {
    let base = vec3<i32>(floor(origin));
    let frac = fract(origin);
    let inv = 1.0 / select(vec3<f32>(1.0), dir, abs(dir) > vec3<f32>(1e-6));
    var t = 0.0;
    var voxel = base;
    var normal = default_face_normal(dir, vec3<i32>(sign(dir)));
    var cache = empty_chunk_cache();
    for (var i = 0u; i < MAX_WATER_STEPS; i += 1u) {
        let sample = sample_scene_cached_lod(voxel, &cache, SCENE_LOD_L2);
        if (!is_liquid_water(sample.material)) {
            return RayHit(true, voxel, normal, vec3<f32>(normal), t, sample.material, SCENE_NO_BODY);
        }
        // Resolve edges in the same order as primary and shadow rays. Stepping
        // by a fixed epsilon could skip a narrow cell near a grazing corner.
        let cell = voxel & vec3<i32>(~(sample.skip - 1));
        let crossing = cell_exit(cell, sample.skip, base, frac, dir, inv);
        t = max(t, crossing.distance);
        if (t > max_dist) {
            break;
        }
        normal = crossing.normal;
        voxel = adjacent_voxel(cell, sample.skip, frac + dir * t, base, normal);
    }
    var miss = scene_ray_miss();
    miss.distance = max_dist;
    return miss;
}

fn trace_water_medium(origin: vec3<f32>, dir: vec3<f32>, max_dist: f32) -> RayHit {
    let terrain = trace_water_static(origin, dir, max_dist);
    let body = trace_dynamic_bodies(origin, dir, terrain.distance, DYNAMIC_BODY_FLAG_ACTIVE, false);
    if (body.hit) {
        return body;
    }
    return terrain;
}

// First-order Snell mapping from the free surface to the bed. Its Jacobian
// measures the area covered by a pencil of sunlight after refraction.
fn caustic_gain(world_pos: vec3<f32>, up: vec3<f32>, sun: vec3<f32>, depth: f32) -> f32 {
    let eta = IOR_AIR / IOR_WATER;
    let down = refract(-sun, up, eta);
    let travel = depth / max(-dot(down, up), 0.001);
    let p = (world_pos - camera_origin()) - atmo.planet_center_radius.xyz - travel * down;
    let frame = basis_around(up);
    let wind = atmo.wind_and_flags.xyz;
    let tangent_wind = wind - up * dot(wind, up);
    var jac = vec3<f32>(1.0, 0.0, 1.0);
    for (var i = 0u; i < 6u; i += 1u) {
        let wave = WAVES[i];
        let dir = wave.axis * WAVE_AXIS_SCALE;
        let tangent = vec2<f32>(dot(dir, frame[0]), dot(dir, frame[1]));
        let curvature = -wave.k * wave.k * wave_profile(wave, p, tangent_wind, dir).x;
        jac += (travel * (1.0 - eta) * curvature)
            * tangent.xxy * tangent.xyy;
    }
    // Finite solar disc and scattering limit the peak at a fold.
    let area = abs(jac.x * jac.z - jac.y * jac.y);
    return mix(1.0, 1.0 / max(area, 0.33), exp(-travel * 0.075));
}

fn water_absorption_coeff() -> vec3<f32> {
    let mat_abs = material_absorption_of(params.water_material_id);
    if (dot(mat_abs, mat_abs) > 1e-6) {
        return mat_abs;
    }
    return WATER_ABSORPTION;
}

// The incident-side normal must face the incoming ray even at a steep crest.
fn water_normal(pos: vec3<f32>, face: vec3<f32>, up: vec3<f32>, incident: vec3<f32>) -> vec3<f32> {
    var n = face;
    if (abs(dot(face, up)) > 0.5) {
        n = radial_gerstner_normal(pos, up);
    }
    return select(n, -n, dot(n, incident) > 0.0);
}


fn water_extinction() -> vec3<f32> {
    return water_absorption_coeff() + WATER_SCATTERING;
}

struct WaterBeam {
    direction: vec3<f32>,
    irradiance: vec3<f32>,
}

// Conserve horizontal flux when the sunlight bends towards the normal.
fn refracted_sun(up: vec3<f32>, sun: vec3<f32>) -> WaterBeam {
    let mu = max(dot(up, sun), 0.0);
    let direction = -refract(-sun, up, IOR_AIR / IOR_WATER);
    let flux = mu * (1.0 - fresnel_dielectric_exact(mu, IOR_AIR, IOR_WATER));
    return WaterBeam(direction, params.solar * (flux / max(dot(up, direction), 1e-4)));
}

// A shadow ray follows the refracted direction up to the boundary, then
// follows the solar beam through the air to allow real overhead occluders.
fn bed_sun_visibility(pos: vec3<f32>, beam: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let exit = trace_water_medium(pos, beam, MAX_WATER_TRACE_DIST);
    if (!exit.hit || exit.material != 0u) {
        return vec3<f32>(0.0);
    }
    let air = pos + beam * exit.distance - exit.normal * 0.02;
    return exp(-water_extinction() * exit.distance)
        * trace_shadow_transmittance(air, sun, MAX_WATER_TRACE_DIST) * cloud_visibility(air, sun);
}

// Keep collimated sunlight separate from the diffuse sky. A tree can
// block the sun without closing the sky above the water. Probe overhead
// through the actual scene so a covered pool still receives no daylight.
struct WaterLightAccess {
    sun: vec3<f32>,
    sky: vec3<f32>,
}

fn water_light_access(pos: vec3<f32>, up: vec3<f32>, sun: vec3<f32>) -> WaterLightAccess {
    let skylight = trace_shadow_transmittance_coarse(pos, up, MAX_WATER_TRACE_DIST);
    var sunlight = vec3<f32>(0.0);
    if (dot(up, sun) > 0.0 && any(params.solar > vec3<f32>(0.0))) {
        sunlight = trace_shadow_transmittance(pos, sun, MAX_WATER_TRACE_DIST) * cloud_visibility(pos, sun);
    }
    return WaterLightAccess(sunlight, skylight);
}

struct WaterSegment {
    transmission: vec3<f32>,
    scatter: vec3<f32>,
}

// Integrate the single-scatter source along the view ray. A sample farther
// below the surface receives proportionally less light along the sun path too.
fn water_segment(d: f32, view: vec3<f32>, up: vec3<f32>, beam: WaterBeam,
                 visibility: WaterLightAccess) -> WaterSegment {
    let sigma = water_extinction();
    let path = 1.0 + max(-dot(view, up), 0.0) / max(dot(beam.direction, up), 1e-4);
    let integral = (1.0 - exp(-d * path * sigma)) / (sigma * path);
    let phase = henyey_greenstein(clamp(dot(view, beam.direction), -1.0, 1.0), 0.72);
    let sky = sky_at(up, up, false);
    let source = (beam.irradiance * phase * visibility.sun + sky * visibility.sky) * WATER_SCATTERING;
    return WaterSegment(exp(-d * sigma), source * integral);
}
