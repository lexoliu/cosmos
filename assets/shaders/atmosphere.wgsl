// Atmosphere, aerial perspective, and analytic spherical planet impostors
// beyond the 4 km voxel horizon. For sky pixels (no G-buffer hit): evaluates
// Rayleigh/Mie sky and composites any intersected distant planet spheres with
// phase illumination and atmosphere rim glow. For surface pixels: attenuates
// shaded radiance and adds aerial perspective in-scattering across the 4 km
// horizon. Output is hdr_b.

//!include "common/types.wgsl"

struct PlanetImpostor {
    rel_center_radius: vec4<f32>,
    albedo_atmosphere: vec4<f32>,
    atmo_tint_density: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(2) var hdr_in: texture_2d<f32>;
@group(0) @binding(3) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<storage, read> planet_impostors: array<PlanetImpostor>;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"

/// Analytic ray-sphere intersection from origin (0, 0, 0) along unit `dir`.
/// Returns `vec2(t_near, t_far)`, or `vec2(-1.0, -1.0)` on a miss.
fn intersect_sphere(dir: vec3<f32>, center: vec3<f32>, radius: f32) -> vec2<f32> {
    let b = dot(dir, center);
    let c = dot(center, center) - radius * radius;
    let disc = b * b - c;
    if (disc < 0.0) {
        return vec2<f32>(-1.0, -1.0);
    }
    let root = sqrt(disc);
    return vec2<f32>(b - root, b + root);
}

/// Evaluate distant planet spheres (> 4 km) along `view` over `bg_sky`.
fn composite_planet_impostors(view: vec3<f32>, bg_sky: vec3<f32>) -> vec3<f32> {
    let count = arrayLength(&planet_impostors);
    let sun = sun_dir();

    var nearest_t = 1e30;
    var planet_color = bg_sky;
    var hit_planet = false;
    var halo_accum = vec3<f32>(0.0);

    for (var i = 0u; i < count; i += 1u) {
        let impostor = planet_impostors[i];
        let radius = impostor.rel_center_radius.w;
        if (radius <= 0.0) {
            continue;
        }
        let center = impostor.rel_center_radius.xyz;
        let atmo_height = impostor.albedo_atmosphere.w;
        let outer_radius = radius + atmo_height;

        let outer_hit = intersect_sphere(view, center, outer_radius);
        if (outer_hit.y <= 0.0) {
            continue;
        }

        let solid_hit = intersect_sphere(view, center, radius);
        if (solid_hit.x > 0.0 && solid_hit.x < nearest_t) {
            nearest_t = solid_hit.x;
            hit_planet = true;

            let hit_pos = view * solid_hit.x;
            let normal = normalize(hit_pos - center);
            let sun_cos = dot(normal, sun);
            let phase = max(sun_cos, 0.0);
            let terminator = smoothstep(-0.15, 0.25, sun_cos);

            let albedo = impostor.albedo_atmosphere.rgb;
            let lit_surface = albedo * (SUN_TINT * 0.9 * phase + vec3<f32>(0.015));

            let view_cos = max(dot(normal, -view), 0.0);
            let fresnel = pow(1.0 - view_cos, 3.0);
            let atmo_tint = impostor.atmo_tint_density.rgb;
            let atmo_intensity = impostor.atmo_tint_density.w;
            let rim = atmo_tint * atmo_intensity * fresnel * (0.15 + 0.85 * terminator);

            planet_color = lit_surface + rim;
        } else if (atmo_height > 0.0 && outer_hit.y > 0.0) {
            // Soft outer atmosphere rim glow outside the solid planet limb.
            let t_closest = max(dot(view, center), 0.0);
            let closest = view * t_closest - center;
            let dist = length(closest);
            if (dist >= radius && dist < outer_radius && t_closest < nearest_t) {
                let norm = normalize(closest);
                let frac = 1.0 - clamp((dist - radius) / atmo_height, 0.0, 1.0);
                let sun_phase = smoothstep(-0.3, 0.4, dot(norm, sun));
                let atmo_tint = impostor.atmo_tint_density.rgb;
                let atmo_intensity = impostor.atmo_tint_density.w;
                halo_accum += atmo_tint * atmo_intensity * (frac * frac) * (0.15 + 0.85 * sun_phase);
            }
        }
    }

    if (hit_planet) {
        return planet_color + halo_accum;
    }
    return bg_sky + halo_accum;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    let uv = vec2<f32>(
        (f32(gid.x) + 0.5) / f32(params.width),
        (f32(gid.y) + 0.5) / f32(params.height),
    );
    let view = view_ray(uv);

    if (pos_depth.w <= 0.0) {
        let sky = sky_radiance(view);
        let color = composite_planet_impostors(view, sky);
        textureStore(hdr_out, coord, vec4<f32>(color, 1.0));
        return;
    }

    let surface = textureLoad(hdr_in, coord, 0).rgb;
    let distance = pos_depth.w;
    let attenuated = surface * extinction_factor(distance);
    let inscatter = aerial_perspective(distance, view);
    textureStore(hdr_out, coord, vec4<f32>(attenuated + inscatter, 1.0));
}
