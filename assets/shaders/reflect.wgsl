// Specular reflections at half resolution.
//
// One mirror ray per half-res pixel, roughened by the material's roughness so a
// rough surface gets a blurred reflection instead of a mirror-sharp one. shade
// weights the result by Fresnel.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var normal_material_in: texture_2d<u32>;
@group(0) @binding(4) var reflect_out: texture_storage_2d<rgba16float, write>;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
//!include "common/material.wgsl"

const REFL_MAX_DISTANCE: f32 = 64.0;

fn hash2u(p: vec2<u32>) -> vec2<f32> {
    let h = p ^ (p.yx >> vec2<u32>(13u, 17u));
    let s = h * vec2<u32>(0x9E3779B1u, 0x85EBCA77u);
    return vec2<f32>(s & vec2<u32>(0x00FFFFFFu)) / 16777216.0;
}

/// Perturb a mirror direction by roughness. Not a true GGX sample — a cheap
/// cone jitter — but it keeps rough materials from showing mirror reflections,
/// which was the most obvious artefact of ignoring roughness entirely.
fn roughen(dir: vec3<f32>, normal: vec3<f32>, roughness: f32, seed: vec2<f32>) -> vec3<f32> {
    if (roughness <= 0.05) {
        return dir;
    }
    let helper = select(
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(1.0, 0.0, 0.0),
        abs(dir.y) > 0.95,
    );
    let t = normalize(cross(helper, dir));
    let b = cross(dir, t);
    let phi = 6.28318530718 * seed.x;
    // Squaring roughness keeps the low end tight, matching the usual
    // perceptual-roughness convention.
    let spread = roughness * roughness * 0.6 * sqrt(clamp(seed.y, 0.0, 1.0));
    let jittered = normalize(dir + (t * cos(phi) + b * sin(phi)) * spread);
    // Never bend the ray below the surface.
    if (dot(jittered, normal) <= 0.0) {
        return dir;
    }
    return jittered;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_size = textureDimensions(reflect_out);
    if (gid.x >= out_size.x || gid.y >= out_size.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let in_size = textureDimensions(pos_depth_in);
    let max_xy = vec2<i32>(i32(in_size.x) - 1, i32(in_size.y) - 1);
    let read = clamp(vec2<i32>(coord.x * 2 + 1, coord.y * 2 + 1), vec2<i32>(0, 0), max_xy);

    let pos_depth = textureLoad(pos_depth_in, read, 0);
    if (pos_depth.w <= 0.0) {
        textureStore(reflect_out, coord, vec4<f32>(0.0));
        return;
    }
    let normal_material = textureLoad(normal_material_in, read, 0);
    let normal = normalize(decode_normal(normal_material.xyz));
    let surface_material = unpack_gbuffer_material(normal_material.w);

    let view = normalize(pos_depth.xyz);
    let mirror = reflect(view, normal);
    let seed = hash2u(vec2<u32>(gid.x ^ params.frame_index, gid.y ^ (params.frame_index << 3u)));
    let refl = roughen(mirror, normal, material_roughness_of(surface_material), seed);

    // Launch from the exact surface hit point biased slightly outward so the
    // reflection ray clears both static voxels and rotated dynamic bodies.
    let world = camera_origin() + pos_depth.xyz;
    let origin = world + normal * max(0.015, pos_depth.w * 1e-4);
    let hit = trace_scene(origin, refl, REFL_MAX_DISTANCE);

    var contribution: vec3<f32>;
    if (hit.hit) {
        // Reflected surfaces are approximated with their own albedo under
        // ambient daylight; a full second shading pass is not affordable here.
        let daylight = clamp(sun_dir().y * 1.5 + 0.15, 0.05, 1.0);
        let emissive = material_albedo_of(hit.material) * material_emission_of(hit.material);
        contribution = material_albedo_of(hit.material) * (0.5 + 0.5 * daylight) + emissive;
    } else {
        contribution = sky_radiance_indirect(refl);
    }
    textureStore(reflect_out, coord, vec4<f32>(contribution, 1.0));
}
