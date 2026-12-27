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

// Four short gravity-capillary bands. Each axis has length sqrt(14)
// before normalization, keeping the wave field fixed in planet space.
const RIPPLE_AXES = mat4x3<f32>(
    vec3<f32>( 3.0,  1.0,  2.0),
    vec3<f32>(-2.0,  3.0,  1.0),
    vec3<f32>( 1.0, -2.0,  3.0),
    vec3<f32>(-3.0, -2.0,  1.0)
);
const RIPPLE_WAVELENGTH_M = vec4<f32>(0.24, 0.11, 0.052, 0.024);

struct WaterInterface {
    normal: vec3<f32>,
    roughness: f32,
}

// Integer cycles per 128 m along each lattice axis keep the phase continuous
// across tiles. Reduce the camera anchor before adding sub-pixel offsets.
const RIPPLE_TILE_M = 128.0;
const RIPPLE_CYCLES = RIPPLE_TILE_M / sqrt(14.0) / RIPPLE_WAVELENGTH_M;
// Four log-spaced directions per octave, at ±1/8 and ±3/8 octave.
const PACKET_CYCLES = array<vec4<f32>, 4>(
    round(RIPPLE_CYCLES * 0.7711054), round(RIPPLE_CYCLES * 0.9170040),
    round(RIPPLE_CYCLES * 1.0905077), round(RIPPLE_CYCLES * 1.2968396),
);
const AX = vec3<f32>(1.0, 0.0, 0.0);
const AY = AX.zxy;
const AZ = AX.yzx;
const PACKET_FRAME = array<mat3x3<f32>, 4>(
    mat3x3<f32>(AX, AY, AZ), mat3x3<f32>(AZ, AX, AY),
    mat3x3<f32>(AY, AZ, AX), mat3x3<f32>(AY, -AX, AZ),
);

fn ripple_packet(p: vec3<f32>, wind: vec3<f32>, up: vec3<f32>, footprint: f32,
                 cycles: vec4<f32>, offset: vec4<f32>) -> vec4<f32> {
    let axes = RIPPLE_AXES * inverseSqrt(14.0);
    let along = transpose(axes);
    let projected = along * wind;
    // Target steepnesses for a moderate breeze, divided by sqrt(4) so the
    // four independent directions sum to the same mean-square slope.
    let steepness = vec4<f32>(0.081, 0.069, 0.054, 0.039) * 0.5;
    let driven = steepness * min(abs(projected) / 5.5, vec4<f32>(1.0));
    let radial = along * up;
    let tangent2 = max(vec4<f32>(1.0) - radial * radial, vec4<f32>(0.0));
    let k = cycles * (6.283185307 * sqrt(14.0) / RIPPLE_TILE_M);
    // Filter from four to two pixels per projected wavelength. Carry the
    // lost mean-square slope into the glint instead of losing its energy.
    let phase_span = k * sqrt(tangent2) * footprint;
    let resolved = vec4<f32>(1.0) - smoothstep(vec4<f32>(1.570796327), vec4<f32>(3.141592654), phase_span);
    let variance = 0.5 * dot(driven * driven, tangent2 * (vec4<f32>(1.0) - resolved * resolved));
    let space = (transpose(RIPPLE_AXES) * p) * (cycles * (6.283185307 / RIPPLE_TILE_M));
    let omega = sqrt(k * (vec4<f32>(atmo.spin_gravity.w) + CAPILLARY_DISPERSION * k * k));
    let time = params.time_s * omega;
    let phase = space + offset + select(time, -time, projected >= vec4<f32>(0.0));
    return vec4<f32>(axes * (resolved * driven * cos(phase)), variance);
}

fn ripple_slope(relative: vec3<f32>, wind: vec3<f32>, up: vec3<f32>, footprint: f32) -> vec4<f32> {
    let centre = atmo.planet_center_radius.xyz;
    let p = relative - (centre - round(centre / RIPPLE_TILE_M) * RIPPLE_TILE_M);
    // Advance phases by the golden angle to avoid a common crest at the pole.
    var slope = vec4<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let phase = (vec4<f32>(0.0, 1.0, 2.0, 3.0) + f32(i * 4u)) * 2.39996323;
        let frame = PACKET_FRAME[i];
        let packet = ripple_packet(frame * p, frame * wind, frame * up, footprint, PACKET_CYCLES[i], phase);
        slope += vec4<f32>(packet.xyz * frame, packet.w);
    }
    return slope;
}

fn wave_footprint(relative: vec3<f32>, up: vec3<f32>, incident: vec3<f32>) -> f32 {
    let width = 2.0 * pixel_radius_m(abs(dot(relative, forward_dir())));
    return width / max(abs(dot(incident, up)), 0.08);
}

fn water_interface(relative: vec3<f32>, face: vec3<f32>, up: vec3<f32>, incident: vec3<f32>) -> WaterInterface {
    let roughness = material_roughness_of(params.water_material_id);
    // The calm-water intercept of the Cox–Munk mean-square slope model.
    var variance = 0.003;
    var normal = face;
    if (abs(dot(face, up)) > 0.5) {
        let p = relative - atmo.planet_center_radius.xyz;
        let wind = atmo.wind_and_flags.xyz;
        let tangent_wind = wind - up * dot(wind, up);
        let footprint = wave_footprint(relative, up, incident);
        let ripple = ripple_slope(relative, tangent_wind, up, footprint);
        var grad = ripple.xyz;
        variance += ripple.w;
        for (var i = 0u; i < 6u; i += 1u) {
            let wave = WAVES[i];
            let axis = wave.axis * WAVE_AXIS_SCALE;
            let slope = wave.k * wave_profile(wave, p, tangent_wind, axis).y;
            let filter_weight = 1.0 - smoothstep(1.570796327, 3.141592654, wave.k * footprint);
            grad += axis * (slope * filter_weight);
        }
        normal = normalize(up - (grad - up * dot(grad, up)));
    }
    // Match the median slope of the unresolved Gaussian field to GGX
    // (alpha² = ln(2) * variance), then add the material's micro-roughness.
    let alpha = roughness * roughness;
    let filtered = sqrt(sqrt(alpha * alpha + 0.69314718 * variance));
    return WaterInterface(select(normal, -normal, dot(normal, incident) > 0.0), filtered);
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

// First-order Snell mapping from the free surface to the bed. Its Jacobian
// measures the area covered by a pencil of sunlight after refraction.
fn caustic_gain(world_pos: vec3<f32>, up: vec3<f32>, beam: vec3<f32>, travel: f32) -> f32 {
    // No wind waves at a solid boundary.
    if (travel <= 0.0) {
        return 1.0;
    }
    let eta = IOR_AIR / IOR_WATER;
    let p = (world_pos - camera_origin()) - atmo.planet_center_radius.xyz + travel * beam;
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

// Direct solar radiance is absent from the reflected sky lobe. Resolve
// its narrow specular peak separately, including at the first reference hit.
fn water_glint(surface: WaterInterface, view: vec3<f32>, sun: vec3<f32>, visibility: vec3<f32>) -> vec3<f32> {
    let n = surface.normal;
    let n_dot_l = dot(n, sun);
    if (n_dot_l <= 0.0 || !any(visibility > vec3<f32>(0.0))) {
        return vec3<f32>(0.0);
    }
    let half_vec = normalize(sun - view);
    let n_dot_h = max(dot(n, half_vec), 0.0);
    let n_dot_v = max(dot(-view, n), 0.001);
    let f = fresnel_dielectric_exact(dot(sun, half_vec), IOR_AIR, IOR_WATER);
    let glint = D_GGX(n_dot_h, surface.roughness) * visibility_smith(n_dot_l, n_dot_v, surface.roughness);
    return params.solar * visibility * (f * glint * n_dot_l);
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

fn terrain_crystal(hit: RayHit) -> bool {
    return hit.body_index == SCENE_NO_BODY && is_crystal(hit.material);
}

// A shadow ray follows the refracted direction up to the boundary, then
// follows the solar beam through the air to allow real overhead occluders.
fn bed_sun_visibility(pos: vec3<f32>, beam: vec3<f32>, sun: vec3<f32>) -> vec4<f32> {
    let exit = trace_water_medium(pos, beam, MAX_WATER_TRACE_DIST);
    if (!exit.hit || (exit.material != 0u && !terrain_crystal(exit))) {
        return vec4<f32>(0.0);
    }
    let boundary = pos + beam * exit.distance;
    var air = offset_interface(boundary, -exit.normal);
    var tr = exp(-water_extinction() * exit.distance);
    if (exit.material != 0u) {
        // An ice lid replaces the free surface. Use the refracted solar
        // beam in the ice and replace the air/water Fresnel factor already
        // included in refracted_sun by the two actual interfaces.
        let n = -exit.normal;
        let mu = dot(n, sun);
        if (mu <= 0.0) {
            return vec4<f32>(0.0);
        }
        let ior = material_ior_of(exit.material);
        let ice_dir = -refract(-sun, n, IOR_AIR / ior);
        let lid = trace_medium(air, ice_dir, MAX_WATER_TRACE_DIST, exit.material);
        if (!lid.hit || lid.material != 0u) {
            return vec4<f32>(0.0);
        }
        let entry = 1.0 - fresnel_dielectric_exact(mu, IOR_AIR, ior);
        let leave = 1.0 - fresnel_dielectric_exact(dot(ice_dir, n), ior, IOR_WATER);
        let free = 1.0 - fresnel_dielectric_exact(mu, IOR_AIR, IOR_WATER);
        tr *= exp(-crystal_extinction(exit.material) * lid.distance) * (entry * leave / max(free, 1e-5));
        air = offset_interface(air + ice_dir * lid.distance, -lid.normal);
    }
    let visible = tr * trace_shadow_transmittance(air, sun, MAX_WATER_TRACE_DIST) * cloud_visibility(air, sun);
    // The fourth component measures metres from the free surface along
    // the solar beam, independent of the observer's position in the water.
    return vec4<f32>(visible, select(0.0, exit.distance, exit.material == 0u));
}

// Keep collimated sunlight separate from the diffuse sky. A tree can
// block the sun without closing the sky above the water. Probe overhead
// through the actual scene so a covered pool still receives no daylight.
struct WaterLightAccess {
    sun: vec3<f32>,
    sky: vec3<f32>,
}

fn water_light_access(pos: vec3<f32>, up: vec3<f32>, sun: vec3<f32>) -> WaterLightAccess {
    // A coarse leaf can replace a thin pane and the air beside it by
    // four metres of ice. Trace the actual column, skipping empty nodes.
    let skylight = trace_segment_transmittance(pos, up, MAX_WATER_TRACE_DIST);
    var sunlight = vec3<f32>(0.0);
    if (dot(up, sun) > 0.0 && any(params.solar > vec3<f32>(0.0))) {
        sunlight = trace_shadow_transmittance(pos, sun, MAX_WATER_TRACE_DIST) * cloud_visibility(pos, sun);
    }
    return WaterLightAccess(sunlight, skylight);
}

struct MediumSegment {
    transmission: vec3<f32>,
    scatter: vec3<f32>,
}

// Integrate the single-scatter source along the view ray. A sample farther
// below the surface receives proportionally less light along the sun path too.
fn water_segment(d: f32, view: vec3<f32>, up: vec3<f32>, beam: WaterBeam,
                 visibility: WaterLightAccess) -> MediumSegment {
    let sigma = water_extinction();
    let path = 1.0 + max(-dot(view, up), 0.0) / max(dot(beam.direction, up), 1e-4);
    let integral = (1.0 - exp(-d * path * sigma)) / (sigma * path);
    let phase = henyey_greenstein(clamp(dot(view, beam.direction), -1.0, 1.0), 0.72);
    let sky = sky_at(up, up);
    let source = (beam.irradiance * phase * visibility.sun + sky * visibility.sky) * WATER_SCATTERING;
    return MediumSegment(exp(-d * sigma), source * integral);
}

fn medium_ior(medium: u32) -> f32 {
    if (medium == 0u) {
        return IOR_AIR;
    }
    return select(material_ior_of(medium), IOR_WATER, is_liquid_water(medium));
}

// The procedural micro-normal shapes the entry lobe, but cannot send a
// reflected ray into the solid or turn the face away at grazing incidence.
fn crystal_normal(view: vec3<f32>, geometric: vec3<f32>, finish: vec3<f32>) -> vec3<f32> {
    return select(geometric, finish, dot(view, finish) < 0.0
        && dot(reflect(view, finish), geometric) > 0.0);
}

// A snow cap can mask the zenith above a steep face while the
// opposite bank obscures the horizon. Integrate the outward half-sky
// in solid angle (azimuth and sine of elevation) by 2x2 Gauss quadrature.
fn lateral_sky_sample(pos: vec3<f32>, up: vec3<f32>, outward: vec3<f32>) -> vec3<f32> {
    let across = normalize(cross(up, outward));
    let facing = cross(across, up);
    const node = 1.0 / sqrt(3.0);
    const azimuth = 0.5 * SKY_PI * node;
    let front = facing * cos(azimuth);
    let side = across * sin(azimuth);
    var tr = vec3<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let height = 0.5 + select(-0.5, 0.5, i >= 2u) * node;
        let horizon = front + select(-side, side, (i & 1u) != 0u);
        let dir = up * height + horizon * sqrt(1.0 - height * height);
        tr += trace_segment_transmittance(pos, dir, MAX_WATER_TRACE_DIST);
    }
    return tr * 0.25;
}

// The scattering field varies over metres. Interpolate the diffuse
// visibility of the face from its corners, keeping each quadrature ray
// just inside the same metre cell. This keeps a distant ridge crossing
// one sky sample from drawing a hard diagonal across a nearby ice wall.
fn lateral_skylight(pos: vec3<f32>, up: vec3<f32>, outward: vec3<f32>) -> vec3<f32> {
    let u = abs(outward.yzx);
    let v = abs(outward.zxy);
    let f = fract(vec2<f32>(dot(pos,u), dot(pos,v)));
    let base = pos - f.x * u - f.y * v;
    var sum = vec3<f32>(0.0);
    for (var c = 0u; c < 4u; c++) {
        let edge = vec2<f32>(f32(c & 1u), f32(c >> 1u));
        let uv = offset_interface(base + edge.x*u + edge.y*v,
                                  (1.0 - 2.0*edge.x)*u + (1.0 - 2.0*edge.y)*v);
        let weight = 1.0 - abs(edge - f);
        sum += (weight.x * weight.y) * lateral_sky_sample(uv, up, outward);
    }
    return sum;
}

fn medium_light_access(material: u32, pos: vec3<f32>, up: vec3<f32>,
                       outward: vec3<f32>) -> WaterLightAccess {
    if (is_liquid_water(material)) {
        return water_light_access(pos, up, sun_dir());
    }
    if (material_subsurface_of(material) == 0.0) {
        return WaterLightAccess(vec3<f32>(0.0), vec3<f32>(0.0));
    }
    var access = water_light_access(pos, up, sun_dir());
    let tilt = abs(dot(outward, up));
    // Fade the lateral sample to zero as the face becomes more
    // horizontal than vertical (cos 45 degrees).
    if (tilt < 0.70710678) {
        let transmittance = lateral_skylight(pos, up, outward);
        let fraction = 0.5 * (1.0 - smoothstep(0.0, 0.70710678, tilt));
        access.sky = mix(access.sky, transmittance, fraction);
    }
    return access;
}

fn ice_illumination(up: vec3<f32>, access: WaterLightAccess) -> vec3<f32> {
    return params.solar * access.sun / (4.0 * SKY_PI) + sky_at(up, up) * access.sky * 0.5;
}

// Model the roughness above the clear finish as the areal fraction of
// a fully rough frost layer. It scatters part of the transmitted lobe
// instead of adding light to it. Clear glass has no frost.
fn ice_frost(id: u32, color: vec3<f32>, roughness: f32) -> vec4<f32> {
    let base = material_roughness_of(id);
    if (material_subsurface_of(id) <= 0.0 || roughness <= base) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(color, 1.0) * ((roughness - base) / (1.0 - base));
}

// Integrate single scattering from inclusions in ice. The isotropic
// phase function spreads a solar beam over 4 pi sr and a diffuse sky
// covers the upper hemisphere. Pure glass has no in-scattering.
fn crystal_segment(material: u32, length_m: f32, incoming: vec3<f32>, frost: vec4<f32>) -> MediumSegment {
    let sigma = crystal_extinction(material);
    let tr = exp(-sigma * length_m);
    let scatter = crystal_scattering(material);
    if (scatter == 0.0) {
        return MediumSegment(tr, vec3<f32>(0.0));
    }
    let tint = material_subsurface_color_of(material);
    let volume = tint * scatter * ((1.0 - tr) / sigma);
    let clear = 1.0 - frost.a;
    return MediumSegment(tr * clear, incoming * (frost.rgb + clear * volume));
}
