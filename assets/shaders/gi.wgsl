// Single-bounce diffuse global illumination at half resolution.
//
// One cosine-weighted hemisphere ray per half-res pixel. On a hit the bounce
// surface is lit with its real material albedo from the palette; on a miss the
// ray returns sky. The 4-tap upsample in shade.wgsl smooths the result.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var normal_material_in: texture_2d<u32>;
@group(0) @binding(4) var gi_out: texture_storage_2d<rgba16float, write>;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
//!include "common/material.wgsl"

const GI_MAX_DISTANCE: f32 = 32.0;

fn hash3(p: vec3<u32>) -> vec3<f32> {
    let h = p.xyz ^ (p.yzx >> vec3<u32>(13u, 17u, 5u));
    let s = h * vec3<u32>(0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
    return vec3<f32>(s & vec3<u32>(0x00FFFFFFu)) / 16777216.0;
}

/// Cosine-weighted hemisphere sample around `n`, in world space.
fn sample_cosine_hemisphere(n: vec3<f32>, seed: vec2<f32>) -> vec3<f32> {
    let u1 = clamp(seed.x, 0.0001, 0.9999);
    let u2 = clamp(seed.y, 0.0001, 0.9999);
    let r = sqrt(u1);
    let phi = 6.28318530718 * u2;
    let local = vec3<f32>(r * cos(phi), r * sin(phi), sqrt(1.0 - u1));
    let helper = select(
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(1.0, 0.0, 0.0),
        abs(n.y) > 0.95,
    );
    let t = normalize(cross(helper, n));
    let b = cross(n, t);
    return normalize(t * local.x + b * local.y + n * local.z);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_size = textureDimensions(gi_out);
    if (gid.x >= out_size.x || gid.y >= out_size.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    // Each half-res pixel covers a 2x2 full-res quad; sample its centre.
    let in_size = textureDimensions(pos_depth_in);
    let max_xy = vec2<i32>(i32(in_size.x) - 1, i32(in_size.y) - 1);
    let read_coord = clamp(vec2<i32>(coord.x * 2 + 1, coord.y * 2 + 1), vec2<i32>(0, 0), max_xy);

    let pos_depth = textureLoad(pos_depth_in, read_coord, 0);
    if (pos_depth.w <= 0.0) {
        textureStore(gi_out, coord, vec4<f32>(0.0));
        return;
    }
    let normal_material = textureLoad(normal_material_in, read_coord, 0);
    let normal = normalize(decode_normal(normal_material.xyz));
    let world = camera_origin() + pos_depth.xyz;

    let frame_seed = params.frame_index;
    let h = hash3(vec3<u32>(gid.x ^ frame_seed, gid.y ^ (frame_seed >> 1u), frame_seed));
    let dir = sample_cosine_hemisphere(normal, h.xy);

    // Start on the face, not at the voxel centre: the G-buffer position is the
    // middle of the hit voxel, so a ray launched from there begins inside solid
    // matter and immediately reports the surface as its own occluder.
    let origin = world + normal * 0.5001;
    let hit = trace_scene(origin, dir, GI_MAX_DISTANCE);

    var contribution: vec3<f32>;
    if (hit.hit) {
        // Cheap second bounce: assume the bounce surface sees roughly half the
        // sky. Its albedo now comes from the material palette, so a red wall
        // bleeds red instead of the altitude-guessed grey it used to.
        let hit_indirect = sky_radiance_indirect(vec3<f32>(0.0, 1.0, 0.0)) * 0.4;
        contribution = material_albedo_of(hit.material) * hit_indirect;
    } else {
        contribution = sky_radiance_indirect(dir);
    }
    textureStore(gi_out, coord, vec4<f32>(contribution, 1.0));
}
