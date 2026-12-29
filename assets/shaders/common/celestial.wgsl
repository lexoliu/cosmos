struct PlanetImpostor {
    rel_center_radius: vec4<f32>,
    albedo_atmosphere: vec4<f32>,
    atmo_tint_density: vec4<f32>,
}

struct CelestialComposite {
    color: vec3<f32>,
    /// `1.0` when a solid moon/planet disc occults background stars.
    occluded: f32,
    /// Soft atmospheric moonlight aureole visible at twilight/night.
    moon_halo: vec3<f32>,
}

@group(0) @binding(9) var starfield_cube: texture_cube<f32>;
@group(0) @binding(11) var planet_surface: texture_cube<f32>;
@group(0) @binding(19) var region_surface: texture_2d<u32>;

/// Evaluate seeded starfield cubemap with altitude-dependent scintillation
/// applied only to prominent stars so dim Milky Way dust stays smooth.
fn sample_stars(view: vec3<f32>) -> vec3<f32> {
    // Surface observers adapt to daylight. Bright stars emerge through
    // civil and astronomical twilight (solar elevation -6 to -18 degrees).
    // Above the atmosphere the local daylight veil disappears.
    let up = normalize(-atmo.planet_center_radius.xyz);
    let sun_height = dot(up, sun_dir());
    let density = atmo_density_at(atmo.solar_irradiance_alt.w, atmo).x;
    let daylight = smoothstep(-0.309017, -0.104528, sun_height);
    let veil = daylight * smoothstep(0.0, 0.1, density) * atmo.wind_and_flags.w;
    if (veil >= 1.0) {
        return vec3<f32>(0.0);
    }
    let raw = textureSampleLevel(starfield_cube, linear_sampler, view, 0.0).rgb * (1.0 - veil);
    let star_lum = dot(raw, vec3<f32>(0.2126, 0.7152, 0.0722));
    let scint_mask = smoothstep(0.08, 0.35, star_lum);
    // Scintillation amplitude decays exponentially with altitude (zero in space).
    let has_atmo = atmo.wind_and_flags.w;
    let h_r = max(atmo.atmo_radii_scales.y, 1.0);
    let alt = max(atmo.solar_irradiance_alt.w, 0.0);
    let scint_amp = 0.28 * has_atmo * exp(-alt / h_r) * scint_mask;
    let phase = dot(floor(view * 1024.0), vec3<f32>(12.9898, 78.233, 37.719));
    let twinkle = 1.0 + scint_amp * sin(params.time_s * 5.5 + phase);
    return raw * max(twinkle, 0.25);
}

/// Fast bit-mixed 3D integer hash in `[0, 1)` for procedural lunar surface relief.
fn atmo_hash3(cell: vec3<i32>) -> f32 {
    var h = (u32(cell.x) * 0x9E3779B1u)
        ^ (u32(cell.y) * 0x85EBCA77u)
        ^ (u32(cell.z) * 0xC2B2AE3Du);
    h = (h ^ (h >> 16u)) * 0x45D9F3Bu;
    h = h ^ (h >> 16u);
    return f32(h & 0x00FFFFFFu) / 16777216.0;
}

fn atmo_noise3(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);

    let n000 = atmo_hash3(i + vec3<i32>(0, 0, 0));
    let n100 = atmo_hash3(i + vec3<i32>(1, 0, 0));
    let n010 = atmo_hash3(i + vec3<i32>(0, 1, 0));
    let n110 = atmo_hash3(i + vec3<i32>(1, 1, 0));
    let n001 = atmo_hash3(i + vec3<i32>(0, 0, 1));
    let n101 = atmo_hash3(i + vec3<i32>(1, 0, 1));
    let n011 = atmo_hash3(i + vec3<i32>(0, 1, 1));
    let n111 = atmo_hash3(i + vec3<i32>(1, 1, 1));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

/// Procedural 3D lunar surface reflectance: dark basaltic maria (seas), bright
/// anorthositic highlands, and multi-scale impact craters with ejecta rims.
fn lunar_surface_albedo(base_albedo: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let maria_field = atmo_noise3(normal * 2.4 + vec3<f32>(3.7, 1.9, 5.1)) * 0.60
        + atmo_noise3(normal * 5.2 + vec3<f32>(11.3, 7.1, 2.9)) * 0.40;
    let is_mare = 1.0 - smoothstep(0.42, 0.58, maria_field);

    // Impact craters: sharp circular-like dark basins with bright raised rims.
    let c1 = abs(atmo_noise3(normal * 9.5 + vec3<f32>(17.1, 4.3, 8.9)) * 2.0 - 1.0);
    let c2 = abs(atmo_noise3(normal * 22.0 + vec3<f32>(29.3, 13.7, 6.1)) * 2.0 - 1.0);
    let crater_floor = (1.0 - smoothstep(0.06, 0.22, c1)) * 0.22
        + (1.0 - smoothstep(0.05, 0.18, c2)) * 0.14;
    let crater_rim = smoothstep(0.18, 0.28, c1) * (1.0 - smoothstep(0.28, 0.42, c1)) * 0.22;

    let fine_regolith = atmo_noise3(normal * 36.0 + vec3<f32>(5.3, 19.7, 11.1));
    let mare_col = base_albedo * vec3<f32>(0.32, 0.34, 0.38);
    let highland_col = base_albedo * vec3<f32>(1.10, 1.11, 1.12);
    let surface = mix(highland_col, mare_col, is_mare);
    let mod_v = (1.0 - crater_floor + crater_rim) * mix(0.86, 1.14, fine_regolith);
    return surface * clamp(mod_v, 0.28, 1.32);
}

/// Evaluate distant planet and moon spheres beyond the 4 km voxel horizon.
fn composite_planet_impostors(view: vec3<f32>, bg_celestial: vec3<f32>) -> CelestialComposite {
    let count = arrayLength(&planet_impostors);
    let sun = sun_dir();
    let solar = atmo.solar_irradiance_alt.rgb;
    let has_atmo = atmo.wind_and_flags.w >= 0.5;

    var nearest_t = 1e30;
    var planet_color = bg_celestial;
    var hit_planet = false;
    var halo_accum = vec3<f32>(0.0);
    var halo_distance = 1e30;
    var moon_halo = vec3<f32>(0.0);

    for (var i = 0u; i < count; i += 1u) {
        let impostor = planet_impostors[i];
        let radius = impostor.rel_center_radius.w;
        if (radius <= 0.0) {
            continue;
        }
        let center = impostor.rel_center_radius.xyz;
        let atmo_height = impostor.albedo_atmosphere.w;
        let atmo_intensity = impostor.atmo_tint_density.w;
        let is_airless_moon = atmo_height <= 0.0 && atmo_intensity <= 0.01;
        let outer_radius = radius + atmo_height;

        // Atmospheric moonlight aureole around an illuminated airless moon at night.
        if (is_airless_moon && has_atmo) {
            let center_len = length(center);
            if (center_len > 1.0) {
                let moon_dir = center / center_len;
                let cos_m = max(dot(view, moon_dir), 0.0);
                // Illuminated phase fraction (0 = New Moon, 0.5 = Quarter, 1 = Full Moon).
                let lit_fraction = clamp(0.5 * (1.0 - dot(moon_dir, sun)), 0.0, 1.0);
                // Scattered moonlight follows the apparent solid angle and
                // aerosol phase function in the viewer's atmosphere.
                let sin_radius = min(radius / center_len, 1.0);
                let solid_angle = SKY_PI * sin_radius * sin_radius;
                let flux = impostor.albedo_atmosphere.rgb * solar * (lit_fraction * solid_angle / SKY_PI);
                let air_path = exp(-atmo.solar_irradiance_alt.w / max(atmo.atmo_radii_scales.z, 1.0));
                moon_halo += flux * henyey_greenstein(cos_m, atmo.atmo_radii_scales.w)
                    * air_path * atmo.mie_scattering_extinction.rgb * atmo.atmo_radii_scales.z;
            }
        }

        let outer_hit = atmo_intersect_sphere(vec3<f32>(0.0), view, center, outer_radius);
        if (outer_hit.y <= 0.0) {
            continue;
        }

        let solid_hit = atmo_intersect_sphere(vec3<f32>(0.0), view, center, radius);
        if (solid_hit.x > 0.0 && solid_hit.x < nearest_t) {
            nearest_t = solid_hit.x;
            hit_planet = true;

            let hit_pos = view * solid_hit.x;
            let normal = normalize(hit_pos - center);
            let sun_cos = dot(normal, sun);
            let view_cos = max(dot(normal, -view), 0.0);
            let albedo = impostor.albedo_atmosphere.rgb;

            if (is_airless_moon) {
                // Airless lunar surface: maria/highlands/craters + Lommel-Seeliger
                // regolith scattering (scaled cleanly by solar elevation to avoid
                // over-brightening crescent rims) + subtle blue-grey earthshine.
                let regolith = lunar_surface_albedo(albedo, normal);
                let mu0 = max(sun_cos, 0.0);
                let lommel_seeliger = select(0.0, mu0 / max(mu0 + 0.65 * view_cos, 0.25), mu0 > 0.0);
                let terminator = smoothstep(-0.03, 0.14, sun_cos);
                let lit_phase = mix(mu0, lommel_seeliger * sqrt(mu0), 0.60) * terminator;
                let lunar_silver = vec3<f32>(0.92, 0.96, 1.04);
                let earthshine = regolith * vec3<f32>(0.005, 0.008, 0.013);
                planet_color = regolith * lunar_silver * (solar * 0.22 * lit_phase) + earthshine;
            } else {
                // Atmospheric planet sphere: Lambertian terminator + Fresnel atmosphere rim.
                let phase = max(sun_cos, 0.0);
                let terminator = smoothstep(-0.12, 0.22, sun_cos);
                let lit_surface = albedo * (solar * 0.45 * phase + vec3<f32>(0.004));
                let fresnel = pow(1.0 - view_cos, 3.2);
                let atmo_tint = impostor.atmo_tint_density.rgb;
                let rim = atmo_tint * atmo_intensity * fresnel * (0.10 + 0.90 * terminator);
                planet_color = lit_surface + rim;
            }
        } else if (atmo_height > 0.0 && outer_hit.y > 0.0) {
            let t_closest = max(dot(view, center), 0.0);
            let closest = view * t_closest - center;
            let dist = length(closest);
            if (dist >= radius && dist < outer_radius && t_closest < nearest_t) {
                let norm = normalize(closest);
                // Match the Rayleigh scale height used by PlanetAtmosphereConfig.
                let height = max(atmo_height * 0.075, 50.0);
                let density = exp(-(dist - radius) / height);
                let sun_phase = smoothstep(-0.30, 0.40, dot(norm, sun));
                let atmo_tint = impostor.atmo_tint_density.rgb;
                if (t_closest < halo_distance) {
                    halo_distance = t_closest;
                    halo_accum = atmo_tint * atmo_intensity * density * sun_phase;
                }
            }
        }
    }

    if (hit_planet) {
        let foreground = select(vec3<f32>(0.0), halo_accum, halo_distance < nearest_t);
        return CelestialComposite(planet_color + foreground, 1.0, moon_halo);
    }
    return CelestialComposite(bg_celestial + halo_accum, 0.0, moon_halo);
}

// Gnomonic projection onto the same tangent plane used by generation.
// Fade through the outer quarter of the half-width, where both maps exist.
fn terrain_uv(p: vec3<f32>) -> vec3<f32> {
    let u = atmo.region_u.xyz;
    let v = atmo.region_v.xyz;
    let z = dot(p, cross(u, v));
    if (z <= 0.0) {
        return vec3<f32>(0.0);
    }
    let xy = vec2<f32>(dot(p, u), dot(p, v)) * (atmo.region_u.w / z);
    let edge = max(abs(xy.x), abs(xy.y));
    return vec3<f32>(xy + vec2<f32>(0.5), 1.0 - smoothstep(0.375, 0.5, edge));
}

// One lookup returns the ground elevation and material, both plant
// materials and separate metre-resolution wood and leaf masks.
struct TerrainCell {
    height: f32,
    ground: u32,
    plant: u32,
}

fn terrain_cell(p: vec3<f32>, uv: vec3<f32>, elevation: f32) -> TerrainCell {
    var cell: TerrainCell;
    if (uv.z < 1.0) {
        let h = textureSampleLevel(planet_surface, linear_sampler, p, 0.0).a;
        cell.height = (2.0 * h - 1.0) * atmo.cloud_drift.w;
    }
    if (uv.z > 0.0) {
        let coord = vec2<i32>(uv.xy * vec2<f32>(textureDimensions(region_surface)));
        let column = textureLoad(region_surface, coord, 0);
        let local = bitcast<f32>(column.x & 0xffff0000u);
        cell.height = mix(cell.height, local, uv.z);
        cell.ground = column.x & 0xffffu;
        // Shrink the crown towards the blended canopy at the map edge.
        let h = local - floor(local) + (elevation - cell.height) / uv.z;
        if (h >= 0.5 && h < 32.5) {
            let bit = 1u << u32(h - 0.5);
            if ((column.z & bit) != 0u) {
                cell.plant = column.y & 0xffffu;
            } else if ((column.w & bit) != 0u) {
                cell.plant = column.y >> 16u;
            }
        }
    }
    return cell;
}

fn terrain_sample(p: vec3<f32>) -> TerrainCell {
    return terrain_cell(p, terrain_uv(p), length(p) - atmo.planet_center_radius.w);
}

fn terrain_blocked(p: vec3<f32>) -> f32 {
    let cell = terrain_sample(p);
    return select(0.0, 1.0, cell.plant != 0u || length(p) <= atmo.planet_center_radius.w + cell.height);
}

struct TerrainHit {
    distance: f32,
    plant: u32,
}

fn region_spacing(radius: f32) -> f32 {
    return radius / (max(atmo.region_u.w, 1e-6) * f32(textureDimensions(region_surface).x));
}

// Search the relief shell only beyond resident voxels. A tree or hillside
// removed in the foreground cannot reappear before the voxel boundary.
fn ground_range(origin: vec3<f32>, view: vec3<f32>, radius: f32, resident_exit: f32) -> TerrainHit {
    let relief = max(atmo.cloud_drift.w, atmo.region_v.w);
    if (relief == 0.0) {
        return TerrainHit(atmo_intersect_sphere(origin, view, vec3<f32>(0.0), radius).x, 0u);
    }
    let outer = atmo_intersect_sphere(origin, view, vec3<f32>(0.0), radius + relief);
    let spacing = 2.0 * radius / f32(textureDimensions(planet_surface).x);
    let local = region_spacing(radius);
    let start = max(max(outer.x, resident_exit), min(local, spacing));
    if (outer.y <= start) {
        return TerrainHit(-1.0, 0u);
    }
    let inner = atmo_intersect_sphere(origin, view, vec3<f32>(0.0), radius - relief);
    let end = select(outer.y, max(inner.x, start), inner.x > 0.0);
    let count = clamp(ceil((end - start) / spacing), 1.0, f32(HORIZON_STEPS));
    let coarse = (end - start) / count;
    var t = start;
    var last_t = start;
    var prev = 0.0;
    // The diagonal spans fewer than two grid widths.
    let limit = 2u * textureDimensions(region_surface).x + HORIZON_STEPS;
    for (var i = 0u; i <= limit; i += 1u) {
        let p = origin + t * view;
        let uv = terrain_uv(p);
        let elevation = length(p) - radius;
        let cell = terrain_cell(p, uv, elevation);
        let gap = elevation - cell.height;
        if (gap <= 0.0) {
            if (i == 0u || uv.z >= 1.0) {
                return TerrainHit(t, 0u);
            }
            return TerrainHit(mix(last_t, t, prev / (prev - gap)), 0u);
        }
        if (cell.plant != 0u) {
            return TerrainHit(t, cell.plant);
        }
        if (t >= end) {
            break;
        }
        prev = gap;
        last_t = t;
        t = min(t + select(coarse, min(coarse, local), uv.z > 0.0), end);
    }
    return TerrainHit(-1.0, 0u);
}

// Resolve the near canopy in metre steps before checking the more distant
// relief. Each additional leaf cluster attenuates the transmitted sunlight.
fn terrain_sun(hit_p: vec3<f32>, sun: vec3<f32>, step_m: f32, radius: f32) -> f32 {
    var visibility = 1.0;
    var t = step_m;
    for (var i = 0u; i < 16u; i += 1u) {
        let p = hit_p + sun*t;
        let elevation = length(p) - radius;
        if (elevation > max(atmo.region_v.w, atmo.cloud_drift.w)) {
            break;
        }
        let cell = terrain_cell(p, terrain_uv(p), elevation);
        let clearance = (elevation - cell.height) / t;
        visibility = min(visibility, smoothstep(-SUN_DISC_ANGULAR_RADIUS, SUN_DISC_ANGULAR_RADIUS, clearance));
        if (cell.plant != 0u) {
            visibility *= 1.0 - material_opacity_of(cell.plant);
        }
        if (visibility <= 0.0) {
            break;
        }
        t += select(t, step_m, i < 8u);
    }
    return visibility;
}

fn ground_light(hit_p: vec3<f32>, view: vec3<f32>, plant: u32, sun: vec3<f32>, direct: vec3<f32>) -> vec3<f32> {
    let up = normalize(hit_p);
    if (atmo.cloud_drift.w == 0.0 && atmo.region_v.w == 0.0) {
        return vec3<f32>(atmo.ozone_absorption_ground.w / SKY_PI) * max(dot(up, sun), 0.0) * direct;
    }
    let radius = atmo.planet_center_radius.w;
    let uv = terrain_uv(hit_p);
    let frame = basis_around(up);
    let global = 2.0 * radius / f32(textureDimensions(planet_surface).x);
    let spacing = select(global, region_spacing(radius), uv.z > 0.0);
    var p = hit_p;
    var normal = up;
    var albedo = vec3<f32>(0.0);
    var access = 1.0;
    var transmission = 0.0;
    if (plant != 0u) {
        // Estimate the crown normal and open sky from the six adjacent
        // cells. Face the viewer where the occupancy gradient vanishes.
        let x = frame[0] * spacing;
        let y = frame[1] * spacing;
        let above = terrain_blocked(p + up);
        let lower = terrain_blocked(p - up);
        let nx = terrain_blocked(p - x);
        let px = terrain_blocked(p + x);
        let ny = terrain_blocked(p - y);
        let py = terrain_blocked(p + y);
        let gradient = frame * vec2<f32>(nx - px, ny - py) + (lower - above) * up;
        normal = normalize(gradient - 0.5 * view);
        access = 1.0 - (nx + px + ny + py + 2.0 * above) / 6.0;
        albedo = material_albedo_of(plant);
        transmission = (1.0 - material_opacity_of(plant)) * material_subsurface_of(plant);
    } else {
        let cell = terrain_sample(p);
        p = up * (radius + cell.height);
        if (uv.z < 1.0) {
            albedo = textureSampleLevel(planet_surface, linear_sampler, up, 0.0).rgb;
        }
        if (uv.z > 0.0) {
            var local = terrain_albedo(cell.ground, up, linear_sampler);
            // Mean of the shaded root mat and tips in filtered_albedo.
            if (material_surface_class(cell.ground) == 3u) {
                local *= params.turf.w;
            }
            albedo = mix(albedo, local, uv.z);
        }
        let x = spacing * frame[0];
        let y = spacing * frame[1];
        let slope = vec2<f32>(
            terrain_sample(p + x).height - terrain_sample(p - x).height,
            terrain_sample(p + y).height - terrain_sample(p - y).height,
        ) / (2.0 * spacing);
        normal = normalize(up - frame * slope);
        if (uv.z > 0.0) {
            access = terrain_sun(p, up, spacing, radius);
        }
    }
    let cosine = dot(normal, sun);
    var visible = smoothstep(-SUN_DISC_ANGULAR_RADIUS, SUN_DISC_ANGULAR_RADIUS, dot(up, sun))
        * (max(cosine, 0.0) + transmission * max(-cosine, 0.0));
    if (visible > 0.0) {
        visible *= terrain_sun(p, sun, spacing, radius);
        visible *= cloud_visibility(camera_origin() + atmo.planet_center_radius.xyz + p, sun);
    }
    let sky = sky_at(up, up) * (0.5 + 0.5 * dot(up, normal)) * access;
    return albedo * (sky + direct * (visible / SKY_PI));
}

/// Integrate Bruneton/Hillaire atmosphere along `view` using the precomputed
/// 256x64 transmittance LUT and 32x32 multi-scattering LUT.
fn evaluate_atmosphere_sky(
    view: vec3<f32>,
    stars: vec3<f32>,
    celestials: CelestialComposite,
    resident_exit: f32,
) -> vec3<f32> {
    let visible_stars = stars * (1.0 - celestials.occluded);
    let bottom_r = max(atmo.planet_center_radius.w, 1.0);
    let top_r = max(atmo.atmo_radii_scales.x, bottom_r + 1.0);
    let raw = -atmo.planet_center_radius.xyz;
    let raw_r = length(raw);
    let cam_up = select(params.local_up, raw / max(raw_r, 1e-4), raw_r > 1e-4);
    // The voxel terrain and oceans can extend below the mean radius.
    let mapped = atmo.cloud_drift.w > 0.0 || atmo.region_v.w > 0.0;
    let cam_r = select(max(raw_r, bottom_r + 1.0), raw_r, mapped);
    let origin_p = cam_up * cam_r;
    let terrain = ground_range(origin_p, view, bottom_r, resident_exit);
    let ground = terrain.distance;
    let hits_ground = ground > 0.0;
    if (atmo.wind_and_flags.w < 0.5 || atmo.rayleigh_scattering.w <= 1e-6) {
        if (hits_ground && mapped) {
            return ground_light(origin_p + view * ground, view, terrain.plant, sun_dir(), atmo.solar_irradiance_alt.rgb);
        }
        return visible_stars + celestials.color;
    }

    let atmo_hit = atmo_intersect_sphere(origin_p, view, vec3<f32>(0.0), top_r);
    if (atmo_hit.y <= 0.0) {
        return visible_stars + celestials.color;
    }

    let t_start = max(atmo_hit.x, 0.0);
    let t_end = select(atmo_hit.y, min(atmo_hit.y, ground), hits_ground);
    if (t_end <= t_start) {
        return visible_stars + celestials.color;
    }

    let sun = sun_dir();
    let cos_theta = clamp(dot(view, sun), -1.0, 1.0);
    let phase_r = rayleigh_phase(cos_theta);
    let phase_m = henyey_greenstein(cos_theta, atmo.atmo_radii_scales.w);
    let solar = atmo.solar_irradiance_alt.rgb;

    let shaft = select(0.0, shaft_share(phase_m, dot(cam_up, sun)), SEPARATE_SHAFTS);
    let phase = vec2<f32>(phase_r, phase_m);
    var prev = t_start;
    var inscatter = vec3<f32>(0.0);
    var transmittance = vec3<f32>(1.0);

    for (var i = 0u; i < SKY_MARCH_STEPS; i += 1u) {
        // Quadratic spacing resolves the denser lower atmosphere.
        let u = f32(i + 1u) / f32(SKY_MARCH_STEPS);
        let next = mix(t_start, t_end, u*u);
        let t = 0.5 * (prev + next);
        let dt = next - prev;
        let layer = air_segment(origin_p + view * t, dt, sun, phase, unshadowed_share(t, dt, shaft));
        inscatter += transmittance * layer.scatter;
        transmittance *= layer.transmission;
        prev = next;
    }

    var bg_contrib = vec3<f32>(0.0);
    if (!hits_ground) {
        let sky_lum = dot(inscatter, vec3<f32>(0.2126, 0.7152, 0.0722));
        // Stars fade smoothly against bright daylight and emerge richly at twilight & night.
        let star_visibility = exp(-sky_lum * 42.0);
        // Illuminated moons remain subtly visible even in bright twilight, while
        // lunar atmospheric halo emerges naturally after dusk.
        bg_contrib = (visible_stars * star_visibility + celestials.color) * transmittance
            + celestials.moon_halo * star_visibility;
    } else {
        let hit_p = origin_p + view * t_end;
        let hit_up = normalize(hit_p);
        let sun_mu = dot(hit_up, sun);
        let t_uv = transmittance_lut_uv(length(hit_p), sun_mu, bottom_r, top_r);
        let sun_trans = textureSampleLevel(transmittance_lut, linear_sampler, t_uv, 0.0).rgb;
        let ground_bounce = ground_light(hit_p, view, terrain.plant, sun, sun_trans * solar);
        bg_contrib = ground_bounce * transmittance;
    }

    // Deep astronomical midnight airglow floor on planets with atmospheres.
    let night_airglow = select(vec3<f32>(0.0), vec3<f32>(0.0008, 0.0014, 0.0036), cam_r < top_r);
    return max(inscatter + bg_contrib + night_airglow, vec3<f32>(0.0));
}
