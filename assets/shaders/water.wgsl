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

//!include "common/radiance.wgsl"
//!include "common/types.wgsl"

override SUBMERGED: bool = false;
// One slot per lane at the sampling floor. A second bank holds the
// diagonal paths only when the frame can request them.
override PATH_SLOTS: u32 = 64u;

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var normal_material_in: texture_2d<u32>;
@group(0) @binding(4) var ice_sun_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var<uniform> atmo: AtmosphereParams;
@group(0) @binding(7) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(8) var linear_sampler: sampler;
@group(0) @binding(9) var surface_in: texture_2d<u32>;
@group(0) @binding(11) var shadow_in: texture_2d<f32>;
@group(0) @binding(12) var ice_sky_in: texture_2d<f32>;

//!include "common/camera.wgsl"
//!include "common/cloud_projection.wgsl"
//!include "common/cloud_light.wgsl"
//!include "common/noise.wgsl"
//!include "common/sky.wgsl"
//!include "common/material.wgsl"
//!include "common/brdf.wgsl"
//!include "procedural_tex.wgsl"
//!include "common/voxel_ao.wgsl"

//!include "common/water.wgsl"

// Water shares the sky dome with other reflection rays. Filter the long
// path near the horizon with the planetary transmittance LUT.
fn water_sky_sample(dir: vec3<f32>, r_hat: vec3<f32>, transmit_sun: bool) -> vec3<f32> {
    var sky = sky_at(dir, r_hat);
    if (transmit_sun) {
        // The LUT below already accounts for the full path through air.
        sky += solar_disc(dir, sun_dir(), atmo.solar_irradiance_alt.rgb);
    }
    if (atmo.wind_and_flags.w < 0.5) {
        return sky;
    }
    let bottom_r = max(atmo.planet_center_radius.w, 1.0);
    let top_r = max(atmo.atmo_radii_scales.x, bottom_r + 1.0);
    let r = max(length(atmo.planet_center_radius.xyz), bottom_r);
    let uv = transmittance_lut_uv(r, max(dot(dir, r_hat), 0.0), bottom_r, top_r);
    let transmission = textureSampleLevel(transmittance_lut, linear_sampler, uv, 0.0).rgb;
    return cloud_reflection(dir, sky * transmission);
}

fn bed_visibility(hit: RayHit, origin: vec3<f32>, view: vec3<f32>, beam: WaterBeam) -> vec4<f32> {
    if (!hit.hit || dot(hit.normal, beam.direction) <= 0.0 ||
        !any(beam.irradiance > vec3<f32>(0.0))) {
        return vec4<f32>(0.0);
    }
    let start = offset_interface(origin + view * hit.distance, hit.normal);
    return bed_sun_visibility(start, beam.direction, sun_dir());
}

/// Shade a submerged solid voxel hit with Beer-Lambert depth absorption,
/// shadow-gated underwater caustics, and Henyey-Greenstein forward-scattering fog.
fn shade_water_bed(
    hit: RayHit,
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    r_hat: vec3<f32>,
    access: WaterLightAccess,
    beam: WaterBeam,
    sun_vis: vec4<f32>,
    surface: Surface,
    primary: bool,
) -> vec3<f32> {
    let d = max(hit.distance, 0.0);
    let volume = water_segment(d, ray_dir, r_hat, beam, access);
    if (!hit.hit) {
        return volume.scatter;
    }

    let hit_pos = ray_origin + ray_dir * d;
    let n = surface.normal;
    let albedo = surface.color;
    let f0 = interface_f0(hit.material, albedo, IOR_WATER);
    let body_color = albedo * (1.0 - material_metallic_of(hit.material));
    let diffuse = body_color * (1.0 - fresnel_avg(f0));
    let emission = albedo * material_emission_of(hit.material);
    let n_dot_l = max(dot(n, beam.direction), 0.0);
    let depth = max(0.0, -dot(ray_dir, r_hat) * d);
    var direct = vec3<f32>(0.0);
    if (n_dot_l > 0.0 && any(sun_vis.rgb > vec3<f32>(0.0))) {
        let gain = caustic_gain(hit_pos, r_hat, beam.direction, sun_vis.w);
        let brdf = surface_brdf(n, -ray_dir, beam.direction, body_color, surface.roughness, f0);
        direct = brdf * beam.irradiance * sun_vis.rgb * (n_dot_l * gain);
    }

    // The shade resolve adds local lights and GI on primary solids.
    // Only paths reached through another interface need the sky estimate.
    if (primary) {
        return (direct + emission) * volume.transmission + volume.scatter;
    }
    // Projected solid angle of the sky hemisphere for this face. A vertical
    // ledge sees half sky and half diffusely reflecting bed. Approximate the
    // adjacent sediment by the local footprint, including its albedo twice.
    let sky_weight = 0.5 + 0.5 * dot(n, r_hat);
    let downwelling = exp(-depth * water_extinction()) * access.sky;
    let sky = sky_at(r_hat, r_hat);
    let floor_light = beam.irradiance * (max(dot(beam.direction, r_hat), 0.0) / SKY_PI);
    let bed = diffuse * (sky + floor_light * access.sun);
    let ao = contact_visibility(hit.voxel, hit_pos, hit.normal, distance(hit_pos, camera_origin()),
                                hit.material, hit.body_index != SCENE_NO_BODY);
    let ambient = diffuse * downwelling * mix(bed, sky, sky_weight) * ao;
    return (direct + ambient + emission) * volume.transmission + volume.scatter;
}

// The geometric normal locates the air-side shadow origin. A normal map
// may rotate the highlight but cannot move the ray into the solid.
fn exterior_radiance(hit: RayHit, pos: vec3<f32>, dir: vec3<f32>, surface: Surface,
                     incident_ior: f32) -> vec3<f32> {
    let n = surface.normal;
    let albedo = surface.color;
    let body_color = albedo * (1.0 - material_metallic_of(hit.material));
    let f0 = interface_f0(hit.material, albedo, incident_ior);
    let emission = albedo * material_emission_of(hit.material);
    let sun = sun_dir();
    let start = offset_interface(pos, hit.normal);
    let n_dot_l = max(dot(n, sun), 0.0);
    var direct = vec3<f32>(0.0);
    if (n_dot_l > 0.0 && dot(hit.normal, sun) > 0.0 && any(params.solar > vec3<f32>(0.0))) {
        let vis = trace_shadow_transmittance(start, sun, 64.0) * cloud_visibility(pos, sun);
        direct = surface_brdf(n, -dir, sun, body_color, surface.roughness, f0) * params.solar * vis * n_dot_l;
    }
    let sky_vis = trace_shadow_transmittance_coarse(start, hit.normal, 16.0);
    let amb = body_color * (1.0 - fresnel_avg(f0)) * sky_radiance_indirect(n) * sky_vis * 0.55;
    return max(direct + amb + emission, vec3<f32>(0.0));
}

// The two primary lobes start on opposite sides of the same face.
// A transmitted path can meet another column before it sees the shore.
// Retain its reflected branch while following the transmitted one. One
// pending branch bounds the live state, including in a succession of gaps.
struct WaterRay {
    origin: vec3<f32>,
    direction: vec3<f32>,
    weight: vec3<f32>,
    footprint: f32,
    immersed: bool,
    transmit_sun: bool,
}

fn trace_water_paths(relative: vec3<f32>, outward: vec3<f32>, up: vec3<f32>,
                     water_dir: vec3<f32>, air_dir: vec3<f32>, access: WaterLightAccess) -> WaterLight {
    let entry_pos = camera_origin() + relative;
    let incident_ior = select(IOR_AIR, IOR_WATER, SUBMERGED);
    var light: WaterLight;
    light.visibility = access.sun;
    light.bed_distance = MAX_WATER_TRACE_DIST;
    // A column has two faces. Reserve another pair for each reflection.
    let segments = 2u * (1u + params.reflection_bounces);
    let has_window = any(air_dir != vec3<f32>(0.0));
    for (var lobe = 0u; lobe < select(1u, 2u, has_window); lobe++) {
        let wet = lobe == 0u;
        var ray = WaterRay(offset_interface(entry_pos, select(outward, -outward, wet)),
                           select(air_dir, water_dir, wet), vec3<f32>(1.0), length(relative), wet, SUBMERGED);
        var visibility = access;
        var pending: WaterRay;
        var saved_light: WaterLightAccess;
        var resume = false;
        var radiance = vec3<f32>(0.0);
        for (var step = 0u; step < segments; step++) {
            let dir = ray.direction;
            let start = ray.origin;
            var hit: RayHit;
            if (ray.immersed) {
                hit = trace_water_medium(start, dir, MAX_WATER_TRACE_DIST);
                if (step == 0u && hit.hit && hit.material != 0u) {
                    light.bed_distance = hit.distance;
                }
            } else {
                hit = trace_scene(start, dir, 96.0);
            }
            let pos = start + dir * hit.distance;
            let local_up = select(radial_up_at(start), up, step == 0u);
            let n1 = select(IOR_AIR, IOR_WATER, ray.immersed);
            ray.footprint += hit.distance * incident_ior / n1;
            let boundary = hit.hit && select(is_liquid_water(hit.material), hit.material == 0u, ray.immersed);
            if (boundary) {
                let interface_up = radial_up_at(pos);
                let surface = water_interface(pos - camera_origin(), hit.normal, interface_up, dir, ray.immersed);
                let n2 = select(IOR_WATER, IOR_AIR, ray.immersed);
                let f = fresnel_dielectric_exact(dot(-dir, surface.normal), n1, n2);
                if (ray.immersed) {
                    let beam = refracted_sun(local_up, sun_dir());
                    let volume = water_segment(hit.distance, dir, local_up, beam, visibility);
                    radiance += ray.weight * volume.scatter;
                    ray.weight *= volume.transmission;
                } else {
                    visibility = water_light_access(offset_interface(pos, hit.normal), interface_up, sun_dir());
                    radiance += ray.weight * water_glint(surface, dir, sun_dir(), visibility.sun);
                }
                // A reflected sky path already sampled the solar disc in
                // water_glint. Only a transmitted ray can see it directly.
                let reflected = WaterRay(offset_interface(pos, hit.normal), reflect(dir, surface.normal),
                                         ray.weight * f, ray.footprint, ray.immersed, false);
                if (f >= 1.0) {
                    ray = reflected;
                    continue;
                }
                if (!resume) {
                    pending = reflected;
                    saved_light = visibility;
                    resume = true;
                }
                ray.direction = refract(dir, surface.normal, n1 / n2);
                ray.origin = offset_interface(pos, -hit.normal);
                ray.weight *= 1.0 - f;
                ray.transmit_sun = ray.immersed;
                ray.immersed = !ray.immersed;
                continue;
            }
            if (ray.immersed) {
                let beam = refracted_sun(local_up, sun_dir());
                let sunlight = bed_visibility(hit, start, dir, beam);
                var bed: Surface;
                if (hit.hit) {
                    let sample = evaluate_hit(hit.material, pos - camera_origin(), hit.normal, -dir,
                                              ray.footprint, hit.body_index, true);
                    bed = Surface(sample.albedo, sample.roughness, sample.normal);
                }
                radiance += ray.weight * shade_water_bed(hit, start, dir, local_up, visibility, beam, sunlight, bed, false);
            } else if (hit.hit) {
                let albedo = bounce_color(hit, pos, hit.normal, linear_sampler);
                let background = Surface(albedo, material_roughness_of(hit.material), hit.normal);
                radiance += ray.weight * exterior_radiance(hit, pos, dir, background, IOR_AIR);
            } else {
                radiance += ray.weight * water_sky_sample(dir, local_up, ray.transmit_sun);
            }
            if (!resume) {
                break;
            }
            ray = pending;
            visibility = saved_light;
            resume = false;
        }
        if (wet == SUBMERGED) {
            light.reflected = radiance;
        } else {
            light.refracted = radiance;
        }
    }
    return light;
}

// All submerged paths start at the same eye. Trace these two rays
// once after the cloud map is ready, independently of tile count.
@group(0) @binding(10) var<storage, read_write> eye_light: WaterLightAccess;

@compute @workgroup_size(1)
fn underwater_light() {
    let origin = camera_origin();
    eye_light = water_light_access(origin, radial_up_at(origin), sun_dir());
}

// Each lane owns one sample group. Normal tiles cover 16x8 pixels.
// At High's sampling floor, crystal and above-water tiles cover 16x12.
// Rotate one or two path pairs through each group. Unmatched water
// levels and unjittered frames trace fully. Every pixel retains its
// own wave slope, wavelength-dependent critical angle and volume integral.
struct WaterLight {
    reflected: vec3<f32>,
    refracted: vec3<f32>,
    visibility: vec3<f32>,
    bed_distance: f32,
    surface: vec3<f32>,
    face: vec3<u32>,
    kind: u32,
    wave: vec3<f32>,
}
var<workgroup> tile_light: array<WaterLight, PATH_SLOTS>;

struct SampleGroup {
    pixel: vec2<u32>,
    leader: vec2<u32>,
    thread: u32,
    phase: u32,
    cohort: u32,
    paired: bool,
    rows: u32,
}

const SURFACE_PATH = 1u;
const TRANSMITTED_PATH = 2u;
const INTERNAL_PATH = 3u;
const BED_PATH = 4u;

fn primary_path(q: SampleGroup) -> bool {
    return q.cohort == 0u || (q.paired && q.cohort == 1u);
}

fn compatible(q: SampleGroup, other: WaterLight, pos: vec3<f32>, face: vec3<f32>, kind: u32) -> bool {
    if (other.kind != kind || any(other.face != encode_normal(face))) {
        return false;
    }
    let delta = other.surface - pos;
    // Stay strictly within half a liquid level along the geometric normal.
    if (abs(dot(delta, face)) >= 0.5 / 255.0) {
        return false;
    }
    let separation2 = dot(delta, delta);
    if (separation2 < 0.25 * 0.25) {
        return true;
    }
    if (q.rows != 3u || separation2 >= 1.0) {
        return false;
    }
    // Distant surfaces can project the diagonal of a 2×3 group onto
    // more than a quarter metre. Project its sqrt(1² + 2²) pixel span
    // onto the face, still limiting reuse to less than one voxel.
    let radius = pixel_radius_m(abs(dot(pos, forward_dir())));
    let cosine = dot(normalize(pos), face);
    return separation2 * cosine * cosine < 4.0 * 5.0 * radius * radius;
}

fn reuse_path(q: SampleGroup, pos: vec3<f32>, face: vec3<f32>, kind: u32) -> bool {
    // All candidates come from this workgroup in the current frame.
    // Crossing the surface invalidates temporal data only.
    if (primary_path(q) ||
        (params.jitter_x == 0.0 && params.jitter_y == 0.0) ||
        q.leader.x >= params.width || q.leader.y >= params.height) {
        return false;
    }
    return compatible(q, tile_light[q.thread], pos, face, kind);
}

fn publish_path(q: SampleGroup, pos: vec3<f32>, face: vec3<f32>, kind: u32,
                wave: vec3<f32>, value: WaterLight) {
    if (primary_path(q)) {
        var light = value;
        light.kind = kind;
        light.surface = pos;
        light.face = encode_normal(face);
        light.wave = wave;
        tile_light[q.thread + 32u * q.cohort] = light;
    }
}

fn submerged_radiance(q: SampleGroup, origin: vec3<f32>, nm: vec4<u32>) -> vec3<f32> {
    let view = view_ray(jittered_screen_uv(q.pixel));
    let r_hat = radial_up_at(origin);
    let sun = sun_dir();
    let cam_light = eye_light;
    let pd = textureLoad(pos_depth_in, q.pixel, 0);
    if (pd.w < 0.0) {
        return water_segment(MAX_WATER_TRACE_DIST, view, r_hat, refracted_sun(r_hat, sun), cam_light).scatter;
    }
    // The primary pass already found the first boundary, including its
    // body slot. Reconstruct the terrain cell in camera-relative metres.
    let n = decode_normal(nm.xyz);
    let voxel = voxel_behind_interface(pd.xyz, n);
    let slot = unpack_gbuffer_body_slot(nm.w);
    let hit = RayHit(true, voxel, vec3<i32>(n), n, pd.w, unpack_gbuffer_material(nm.w),
                     select(SCENE_NO_BODY, slot - 1u, slot != 0u));
    let pos = pd.xyz;
    if (hit.hit && hit.material == 0u) {
        let surf_up = radial_up_at(origin + pos);
        let surface = water_interface(pos, hit.normal, surf_up, view, true);
        let n_down = surface.normal;
        let cos_i = max(dot(-view, n_down), 0.0);
        let sin_i2 = max(1.0 - cos_i * cos_i, 0.0);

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

        // Never filter across total internal reflection. Trace the narrow
        // prismatic rim independently where the three channels disagree.
        let kind = select(TRANSMITTED_PATH, INTERNAL_PATH, sin2_t_r >= 1.0);
        let rim = sin2_t_r < 1.0 && sin2_t_b >= 1.0;
        let primary_eta = select(eta_r, eta_g, sin2_t_g < 1.0);
        let refr_primary = refract(view, n_down, primary_eta);
        var light: WaterLight;
        if (!rim && reuse_path(q, pos, hit.normal, kind)) {
            light = filtered_light(q, pos, hit.normal, kind, surface);
        } else {
            light = trace_water_paths(pos, -hit.normal, surf_up, reflect(view, n_down),
                                      refr_primary, cam_light);
            if (!rim) {
                publish_path(q, pos, hit.normal, kind, n_down, light);
            }
        }
        let internal_col = light.reflected;
        var refr_rgb = internal_col;
        if (kind == TRANSMITTED_PATH) {
            let above_col = light.refracted;
            // Near the critical boundary (`sin^2(theta_t) > 0.72`), evaluate distinct
            // red and blue Snell directions for physical prismatic rim dispersion.
            if (sin2_t_r > 0.72) {
                let dir_r = normalize(refract(view, n_down, eta_r));
                let col_r = water_sky_sample(dir_r, surf_up, true).r;
                let col_g = select(internal_col.g, above_col.g, sin2_t_g < 1.0);
                var col_b = internal_col.b;
                if (sin2_t_b < 1.0) {
                    let dir_b = normalize(refract(view, n_down, eta_b));
                    col_b = water_sky_sample(dir_b, surf_up, true).b;
                }
                // Blend dispersed sky with traced overhead geometry occlusion.
                let sky_lum = max(dot(water_sky_sample(refr_primary, surf_up, true), vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
                let geo_ratio = clamp(dot(above_col, vec3<f32>(0.2126, 0.7152, 0.0722)) / sky_lum, 0.0, 1.0);
                refr_rgb = mix(above_col, vec3<f32>(col_r, col_g, col_b), geo_ratio);
            } else {
                refr_rgb = above_col;
            }
        }

        let surf_col = mix(refr_rgb, internal_col, fresnel_rgb);
        let volume = water_segment(hit.distance, view, r_hat, refracted_sun(r_hat, sun), cam_light);
        let final_col = surf_col * volume.transmission + volume.scatter;
        return final_col;
    }

    // Filter only the solar transmission. Shading keeps the exact bed
    // material, ray distance, surface texture and caustics of each pixel.
    let bed = hit.hit && hit.body_index == SCENE_NO_BODY;
    let kind = BED_PATH + hit.material;
    let beam = refracted_sun(r_hat, sun);
    var light: WaterLight;
    if (bed && reuse_path(q, pos, hit.normal, kind)) {
        light = filtered_light(q, pos, hit.normal, kind, WaterInterface(hit.normal, 1.0));
    } else {
        let sunlight = bed_visibility(hit, origin, view, beam);
        light.visibility = sunlight.rgb;
        light.bed_distance = sunlight.w;
        if (bed) {
            publish_path(q, pos, hit.normal, kind, hit.normal, light);
        }
    }
    let surface = unpack_surface(textureLoad(surface_in, q.pixel, 0).xy);
    let sunlight = vec4<f32>(light.visibility, light.bed_distance);
    return shade_water_bed(hit, origin, view, r_hat, cam_light, beam, sunlight, surface, true);
}

fn trace_surface(pos: vec3<f32>, face: vec3<f32>, view: vec3<f32>, r_hat: vec3<f32>,
                 n: vec3<f32>) -> WaterLight {
    let entry_pos = camera_origin() + pos;
    let access = water_light_access(offset_interface(entry_pos, face), r_hat, sun_dir());
    let into_water = refract(view, n, IOR_AIR / IOR_WATER);
    return trace_water_paths(pos, face, r_hat, into_water, reflect(view, n), access);
}

fn filtered_light(q: SampleGroup, pos: vec3<f32>, face: vec3<f32>, kind: u32,
                  surface: WaterInterface) -> WaterLight {
    // The compatible leader always contributes, even at a partial tile.
    let direction = vec2<i32>(q.pixel) - vec2<i32>(q.leader);
    let first = vec2<i32>(i32(q.thread % 8u), i32(q.thread / 8u));
    let step = sign(direction);
    let axial = array<vec2<i32>, 4>(vec2<i32>(1, 0), vec2<i32>(-1, 0),
                                   vec2<i32>(0, 1), vec2<i32>(0, -1));
    var light: WaterLight;
    var weight = 0.0;
    let alpha = surface.roughness * surface.roughness;
    for (var i = 0; i < 4; i++) {
        var tap: vec2<i32>;
        var group = 0u;
        var spatial = 1.0;
        if (PATH_SLOTS > 32u && q.paired) {
            let pixel = vec2<i32>(q.pixel % vec2<u32>(16u, 8u)) + axial[i];
            tap = pixel >> vec2<u32>(1u);
            group = u32(pixel.x & 1) ^ (q.phase & 1u);
        } else {
            let axes = vec2<i32>(i & 1, i >> 1);
            if (any((axes == vec2<i32>(1)) & (direction == vec2<i32>(0)))) {
                continue;
            }
            tap = first + step * axes;
            if (q.rows == 3u && direction.y != 0) {
                let far = f32(abs(direction.y)) / 3.0;
                spatial = select(1.0 - far, far, axes.y == 1);
            }
        }
        if (any(vec2<u32>(tap) >= vec2<u32>(8u, 4u))) {
            continue;
        }
        let index = u32(tap.y * 8 + tap.x) + 32u * group;
        let other = tile_light[index];
        if ((i == 0 && !q.paired) || compatible(q, other, pos, face, kind)) {
            // Suppress rays that cross a wave crest. Use the resolved GGX
            // width to measure the normal difference in slope space.
            let slope = other.wave - surface.normal;
            let w = spatial * (alpha * alpha) / (alpha * alpha + dot(slope, slope));
            light.reflected += other.reflected * w;
            light.refracted += other.refracted * w;
            light.visibility += other.visibility * w;
            light.bed_distance += other.bed_distance * w;
            weight += w;
        }
    }
    light.reflected /= weight;
    light.refracted /= weight;
    light.visibility /= weight;
    light.bed_distance /= weight;
    return light;
}

fn surface_radiance(q: SampleGroup, normal_material: vec4<u32>) -> vec3<f32> {
    let coord = vec2<i32>(q.pixel);
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    let view = pos_depth.xyz / pos_depth.w;
    let r_hat = radial_up_at(camera_origin() + pos_depth.xyz);
    let face = decode_normal(normal_material.xyz);
    let surface = water_interface(pos_depth.xyz, face, r_hat, view, false);
    let sun = sun_dir();
    var light: WaterLight;
    if (reuse_path(q, pos_depth.xyz, face, SURFACE_PATH)) {
        light = filtered_light(q, pos_depth.xyz, face, SURFACE_PATH, surface);
    } else {
        light = trace_surface(pos_depth.xyz, face, view, r_hat, surface.normal);
        publish_path(q, pos_depth.xyz, face, SURFACE_PATH, surface.normal, light);
    }
    let fresnel = fresnel_dielectric_exact(max(dot(-view, surface.normal), 0.001), IOR_AIR, IOR_WATER);
    let surf_sun_vis = light.visibility;
    let sun_glint = water_glint(surface, view, sun, surf_sun_vis);
    var water_col = mix(light.refracted, light.reflected, fresnel) + sun_glint;

    // Subtle organic shoreline contact foam where shallow water meets solid terrain.
    if (light.bed_distance < 0.55) {
        let shore_pos = pos_depth.xyz - atmo.planet_center_radius.xyz;
        // Breakers move with surface drift (~3% of wind speed). Advect
        // in the local tangent plane and use radial motion to renew bubbles.
        let drift = atmo.cloud_drift.xyz;
        let foam_position = shore_pos - 0.03 * (drift - r_hat * dot(drift, r_hat));
        let crest = value_noise_3d(foam_position * 3.5 - r_hat * (params.time_s * 0.65));
        let bubbles = value_noise_3d(foam_position * 17.0 + r_hat * (params.time_s * 1.2));
        let shore = (1.0 - smoothstep(0.04, 0.55, light.bed_distance))
            * smoothstep(0.32, 0.68, mix(crest, bubbles, 0.35));
        let foam_lit = (params.solar * surf_sun_vis * max(dot(sun, r_hat), 0.0) * 0.22
            + water_sky_sample(r_hat, r_hat, false) * 0.35);
        water_col = mix(water_col, foam_lit, shore * 0.58);
    }

    return water_col;
}

fn leader_offset(phase: u32) -> vec2<u32> {
    return vec2<u32>(phase & 1u, phase >> 1u);
}

// The primary submerged paths of a 2×3 tile have one common first
// contact per group. Trace both light probes outside the much larger
// optical kernel. Neither attachment is needed for air shading here.
@compute @workgroup_size(8, 8, 1)
fn crystal_lighting(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pixel = gid.xy * vec2<u32>(2u, 3u) + leader_offset(params.frame_index % 6u);
    if (pixel.x >= params.width || pixel.y >= params.height) {
        return;
    }
    let nm = textureLoad(normal_material_in, pixel, 0);
    if (!crystal_boundary(nm.w)) {
        return;
    }
    let point = camera_origin() + textureLoad(pos_depth_in, pixel, 0).xyz;
    let up = radial_up_at(point);
    let geometric = decode_normal(nm.xyz);
    if (abs(dot(geometric, up)) < HORIZONTAL_COSINE) {
        return;
    }
    let access = water_light_access(offset_interface(point, -geometric), up, sun_dir());
    textureStore(ice_sun_out, pixel, vec4<f32>(access.sun, 1.0));
    textureStore(hdr_out, pixel, vec4<f32>(access.sky, 1.0));
}

// Trace a connected sequence of panes, water and air gaps, integrating
// the length inside each medium. Reflection in air is resolved by the
// GGX pass. Underwater, trace both lobes from the boundary. Total
// internal reflection always stays inside the incident medium.
fn trace_crystal(q: SampleGroup, pd: vec4<f32>, geometric: vec3<f32>, entry_face: vec3<f32>, first: u32,
                 entry: u32, up: vec3<f32>, fresnel: f32) -> WaterLight {
    let origin = camera_origin();
    let view = pd.xyz / pd.w;
    let submerged = entry != 0u;
    let beam = refracted_sun(up, sun_dir());
    var light: WaterLight;
    // The reflected and transmitted paths have the same first contact.
    // Sample on the inside, as in the reference path. In particular, a
    // tangent sky ray must not alternate between the pane and the air.
    let contact_pos = offset_interface(origin + pd.xyz, -geometric);
    let clear_in_water = submerged && material_subsurface_of(first) == 0.0;
    let contact_medium = select(first, entry, clear_in_water);
    var contact: WaterLightAccess;
    // Two boundaries per pane and a further pair for internal reflection.
    let crossings = 2u * (1u + params.reflection_bounces);
    for (var lobe = 0u; lobe < select(1u, 2u, submerged); lobe++) {
        var radiance = vec3<f32>(0.0);
        var weight = vec3<f32>(1.0);
        var pos = origin + pd.xyz;
        var dir = view;
        var geom = geometric;
        var face = entry_face;
        var medium = entry;
        var next = first;
        var footprint = pd.w;
        var frost: vec4<f32>;
        for (var i = 0u; i < crossings; i++) {
            let n1 = medium_ior(medium);
            let n2 = medium_ior(next);
            var f = fresnel;
            if (i > 0u) {
                f = fresnel_dielectric_exact(dot(-dir, face), n1, n2);
            }
            var outward = geom;
            if ((i == 0u && lobe == 1u) || (i != 0u && f >= 1.0)) {
                outward = -geom;
                frost = vec4<f32>(0.0);
                dir = reflect(dir, face);
                pos = offset_interface(pos, geom);
            } else {
                if (f >= 1.0) {
                    break;
                }
                // The first Fresnel split belongs to the individual eye ray.
                if (i > 0u) {
                    weight *= 1.0 - f;
                }
                dir = normalize(refract(dir, face, n1 / n2));
                pos = offset_interface(pos, -geom);
                medium = next;
            }
            var hit: RayHit;
            var access: WaterLightAccess;
            let water = is_liquid_water(medium);
            let start = pos;
            if (medium == 0u) {
                hit = trace_scene(pos, dir, 96.0);
                if (!hit.hit) {
                    radiance += weight * water_sky_sample(dir, up, true);
                    break;
                }
            } else {
                hit = trace_medium(pos, dir, MAX_WATER_TRACE_DIST, medium);
                var local_up = up;
                // Reuse the first interface across lobes. With total
                // internal reflection only the reflected lobe reaches it.
                if (i == 0u && lobe == 1u && fresnel < 1.0) {
                    access = contact;
                } else {
                    var sample_pos = pos;
                    var sample_medium = medium;
                    if (i == 0u) {
                        sample_pos = contact_pos;
                        sample_medium = contact_medium;
                        outward = geometric;
                    } else {
                        local_up = radial_up_at(pos);
                    }
                    let incidence = dot(geometric, sun_dir());
                    let tilt = dot(geometric, up);
                    if (i == 0u && submerged && q.cohort == 0u && q.rows == 3u && abs(tilt) >= HORIZONTAL_COSINE) {
                        access.sun = textureLoad(shadow_in, q.pixel, 0).rgb;
                        access.sky = textureLoad(ice_sky_in, q.pixel, 0).rgb;
                    } else if (i == 0u && !submerged && incidence > SUN_DISC_ANGULAR_RADIUS
                               && tilt >= HORIZONTAL_COSINE && material_subsurface_of(first) > 0.0
                               && dot(up, sun_dir()) > 0.0) {
                        // Use the same solar-disc sample as the highlight.
                        // Restore the short path from the face to the
                        // interior probe, keeping skylight independent.
                        let skin = dot(origin + pd.xyz - contact_pos, geometric) / incidence;
                        let tr = exp(-crystal_extinction(first) * skin);
                        access.sun = textureLoad(shadow_in, q.pixel, 0).rgb * tr;
                        access.sky = trace_segment_transmittance(contact_pos, up, MAX_WATER_TRACE_DIST);
                    } else {
                        access = medium_light_access(sample_medium, sample_pos, local_up, outward);
                    }
                    if (i == 0u) {
                        contact = access;
                        light.visibility = ice_illumination(up, access);
                    }
                }
                // A solid bed integrates its water segment with the caustic
                // lighting below. Boundary paths instead carry it forward.
                if (!water || !hit.hit || hit.material == 0u || terrain_crystal(hit)) {
                    var volume: MediumSegment;
                    if (water) {
                        volume = water_segment(hit.distance, dir, up, beam, access);
                    } else {
                        volume = crystal_segment(medium, hit.distance, ice_illumination(local_up, access), frost);
                    }
                    radiance += weight * volume.scatter;
                    weight *= volume.transmission;
                }
                if (!hit.hit) {
                    break;
                }
            }
            pos += dir * hit.distance;
            footprint += hit.distance * medium_ior(entry) / medium_ior(medium);
            geom = hit.normal;
            face = geom;
            next = hit.material;
            if (next == 0u || is_liquid_water(next)) {
                if (water || medium == 0u) {
                    face = water_interface(pos - origin, geom, up, dir, water).normal;
                }
                continue;
            }
            let finish = evaluate_hit(next, pos - origin, geom, -dir, footprint, hit.body_index, water);
            if (terrain_crystal(hit)) {
                face = dielectric_normal(dir, geom, finish.normal);
                frost = ice_frost(next, finish.albedo, finish.roughness);
                continue;
            }
            let background = Surface(finish.albedo, finish.roughness, finish.normal);
            if (water) {
                let vis = bed_visibility(hit, start, dir, beam);
                radiance += weight * shade_water_bed(hit, start, dir, up, access, beam, vis, background, false);
            } else {
                radiance += weight * exterior_radiance(hit, pos, dir, background, medium_ior(medium));
            }
            break;
        }
        if (lobe == 0u) {
            light.refracted = radiance;
        } else {
            light.reflected = radiance;
        }
    }
    return light;
}

// The leader always traces. At most the five followers of each of
// the 32 groups need another full path at a seam or critical angle.
var<workgroup> boundary_count: atomic<u32>;
var<workgroup> boundary_lanes: array<u32, 160>;

fn resolve_crystal(q: SampleGroup, gather: bool) {
    if (q.pixel.x >= params.width || q.pixel.y >= params.height) {
        return;
    }
    let nm = textureLoad(normal_material_in, q.pixel, 0);
    if (!crystal_boundary(nm.w)) {
        return;
    }
    let pd = textureLoad(pos_depth_in, q.pixel, 0);
    let first = unpack_gbuffer_material(nm.w);
    let surface = unpack_surface(textureLoad(surface_in, q.pixel, 0).xy);
    let up = radial_up_at(camera_origin() + pd.xyz);
    let view = pd.xyz / pd.w;
    let submerged = (params.scene_flags & SCENE_SUBMERGED) != 0u;
    let entry = select(0u, params.water_material_id, submerged);
    let geom = decode_normal(nm.xyz);
    let face = dielectric_normal(view, geom, surface.normal);
    let n1 = medium_ior(entry);
    let n2 = medium_ior(first);
    let f = fresnel_dielectric_exact(dot(-view, face), n1, n2);
    // Keep the projected exit through a parallel sheet on the same side
    // of the critical angle. Trace the one-pixel rim independently.
    let inside = refract(view, face, n1 / n2);
    let cosine = abs(dot(inside, geom));
    let critical = sqrt(1.0 - (IOR_AIR * IOR_AIR) / (n2 * n2));
    let rim = abs(cosine - critical) < 2.0 * pixel_radius_m(1.0);
    let kind = 4u * first + 2u * u32(f >= 1.0) + u32(cosine < critical);
    var light: WaterLight;
    if (gather) {
        if (rim || !reuse_path(q, pd.xyz, geom, kind)) {
            let slot = atomicAdd(&boundary_count, 1u);
            boundary_lanes[slot] = q.cohort * 32u + q.thread;
            return;
        }
        light = filtered_light(q, pd.xyz, geom, kind, WaterInterface(face, surface.roughness));
    } else {
        light = trace_crystal(q, pd, geom, face, first, entry, up, f);
        if (!rim) {
            publish_path(q, pd.xyz, geom, kind, face, light);
        }
    }
    let frost = ice_frost(first, surface.color, surface.roughness);
    let through = light.visibility * frost.rgb + (1.0 - frost.a) * light.refracted;
    var color: vec3<f32>;
    if (submerged) {
        let volume = water_segment(pd.w, view, up, refracted_sun(up, sun_dir()), eye_light);
        color = volume.scatter + volume.transmission * mix(through, light.reflected, f);
    } else {
        // The front reflection is evaluated independently by the GGX pass.
        color = (1.0 - f) * through;
    }
    textureStore(hdr_out, q.pixel, vec4<f32>(half_radiance(color), 1.0));
}

fn pair_tile(tile: vec2<u32>, capillary: bool) -> bool {
    // R2 tile sequence with a golden-ratio shift per frame, in fixed point.
    // Compare the high 24 bits so a full budget covers every tile exactly.
    let rank = tile.x * 0xc13fa9a9u + tile.y * 0x91e10da5u + params.frame_index * 0x9e3779b9u;
    let sample = f32(rank >> 8u) / 16777216.0;
    var paired = sample < params.water_pair_fraction;
    if (paired && capillary) {
        // Resolve at least four samples per shortest capillary wavelength.
        // A 2x2 quad already exceeds this density close to the surface.
        // Fade in diagonal pairs where a pixel spans 1/8 to 1/4 wavelength.
        let centre = min(tile.xy * vec2<u32>(16, 8) + vec2<u32>(8, 4),
                         vec2<u32>(params.width, params.height) - 1u);
        let pd = textureLoad(pos_depth_in, centre, 0);
        let nm = textureLoad(normal_material_in, centre, 0);
        if (pd.w > 0.0 && is_liquid_water(unpack_gbuffer_material(nm.w))) {
            let footprint = wave_footprint(pd.xyz, decode_normal(nm.xyz), pd.xyz / pd.w);
            paired = sample < smoothstep(0.125, 0.25, footprint / SHORTEST_RIPPLE_M);
        }
    }
    return paired;
}

fn wait_for_leaders(cohort: u32) {
    // Finish the leading ray and optional diagonal before their
    // neighbours read them, regardless of the tile's sample density.
    if (cohort == 1u || (cohort == 2u && PATH_SLOTS > 32u && params.water_pair_fraction > 0.0)) {
        workgroupBarrier();
    }
}

fn tile_sample(tile: vec2<u32>, thread: u32, cohort: u32, paired: bool, rows: u32) -> SampleGroup {
    let root = (tile * vec2<u32>(8, 4) + vec2<u32>(thread % 8u, thread / 8u)) * vec2<u32>(2u, rows);
    let phase = params.frame_index % (2u * rows);
    let leader = root + leader_offset(phase);
    // Paired 2x2 groups visit their diagonal second. In a 2x3 group
    // visit each row in turn, starting on the frame's leading row.
    let lane = (cohort ^ ((cohort & 1u) << 1u)) ^ phase;
    let row = select(lane >> 1u, ((cohort >> 1u) + (phase >> 1u)) % 3u, rows == 3u);
    let gid = root + vec2<u32>(lane & 1u, row);
    return SampleGroup(gid, leader, thread, phase, cohort, paired, rows);
}

// Keep the register footprint of multi-interface paths out of both
// regular water pipelines. Only pixels with a solid boundary write here.
@compute @workgroup_size(32, 1, 1)
fn crystal(
    @builtin(workgroup_id) tile: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let paired = PATH_SLOTS > 32u && pair_tile(tile.xy, false);
    let temporal = params.jitter_x != 0.0 || params.jitter_y != 0.0;
    let extended = (params.scene_flags & SCENE_WIDE_INTERFACE) != 0u;
    let rows = select(2u, 3u, extended);
    let count = 2u * rows;
    // An unjittered view traces every pixel. On temporal frames, keep
    // the neighbour filter out of the loop that carries full light paths.
    let leaders = select(count, select(1u, 2u, paired), temporal);
    for (var batch = 0u; batch < count; batch++) {
        if (batch == leaders) {
            workgroupBarrier();
            for (var i = leaders; i < count; i++) {
                resolve_crystal(tile_sample(tile.xy, thread, i, paired, rows), true);
            }
            workgroupBarrier();
        }
        var lane = batch * 32u + thread;
        if (batch >= leaders) {
            let slot = (batch - leaders) * 32u + thread;
            if (slot >= atomicLoad(&boundary_count)) {
                return;
            }
            lane = boundary_lanes[slot];
        }
        resolve_crystal(tile_sample(tile.xy, lane % 32u, lane / 32u, paired, rows), false);
    }
}

@compute @workgroup_size(32, 1, 1)
fn main(
    @builtin(workgroup_id) tile: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let origin = camera_origin();
    let camera_underwater = SUBMERGED;
    let paired = PATH_SLOTS > 32u && pair_tile(tile.xy, !camera_underwater);
    let extended = !camera_underwater && (params.scene_flags & SCENE_WIDE_INTERFACE) != 0u;
    let rows = select(2u, 3u, extended);
    for (var cohort = 0u; cohort < 2u * rows; cohort++) {
        wait_for_leaders(cohort);
        let q = tile_sample(tile.xy, thread, cohort, paired, rows);
        if (q.pixel.x >= params.width || q.pixel.y >= params.height) {
            continue;
        }
        let coord = vec2<i32>(q.pixel);
        let nm = textureLoad(normal_material_in, coord, 0);
        if (camera_underwater) {
            if (crystal_boundary(nm.w)) {
                continue;
            }
            let rgb = submerged_radiance(q, origin, nm);
            textureStore(hdr_out, coord, vec4<f32>(half_radiance(rgb), 1.0));
        } else if (is_liquid_water(unpack_gbuffer_material(nm.w))) {
            let color = surface_radiance(q, nm);
            textureStore(hdr_out, coord, vec4<f32>(half_radiance(color), 1.0));
        }
    }
}
