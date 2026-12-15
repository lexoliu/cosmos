// Sun visibility. Reads the G-buffer hit point, traces toward the sun's disc,
// and writes the lit fraction to the shadow mask.
//
// A single ray from the centre of a pixel toward the centre of the sun makes
// every shadow edge binary: a pixel is lit or it is not, so edges stair-step
// along voxel boundaries and never soften.
//
// Two things are being integrated here, and only together do they give a
// penumbra a voxel renderer can actually show.
//
// The sun is a disc about half a degree across rather than a point, so rays
// spread over it diverge with distance. On its own that is not enough: half a
// degree over the 96-voxel trace limit displaces a ray by less than half a
// voxel, and far less for a nearby occluder, which is below what a DDA
// stepping whole voxels can resolve -- every tap returns the same answer and
// the extra rays buy nothing.
//
// What does resolve is the pixel's own footprint. A pixel covers an area of
// the surface, not a point, and the honest value for the mask is the fraction
// of that area the sun reaches. Spreading the ray origins across it turns a
// yes/no into a coverage ratio, which is what makes the edge a gradient.
//
// `params.shadow_taps` is how many rays that estimate takes: spec 05's quality
// tier, 4 for Standard and 16 for High. Shadow rays are the single biggest
// lever the tier has, so this is where the extra hardware budget goes.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/material.wgsl"
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var shadow_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var normal_material_in: texture_2d<u32>;

//!include "common/camera.wgsl"
//!include "common/noise.wgsl"
//!include "common/stbn.wgsl"

const SHADOW_MAX_DISTANCE: f32 = 96.0;

/// Angular radius of the sun's disc, in radians. The real one: 0.53 degrees
/// across as seen from the ground. Nothing is exaggerated -- the widening of
/// the penumbra with distance falls out of the geometry on its own.
const SUN_ANGULAR_RADIUS: f32 = 0.00465;

/// Golden angle, in radians. Successive samples rotated by it spiral outward
/// without ever repeating a direction, so a handful of taps still cover a disc
/// evenly instead of clumping the way independent random pairs do.
const GOLDEN_ANGLE: f32 = 2.39996323;
const TAU: f32 = 6.28318530718;

/// Point `index` of `count` on a unit disc, as a sunflower spiral: equal-area
/// in the radius, golden-angle in the rotation, rigidly rotated by `phase` so
/// neighbouring pixels do not take the same offsets and band.
fn disc_sample(index: f32, count: f32, phase: f32) -> vec2<f32> {
    let radius = sqrt(index / count);
    let angle = index * GOLDEN_ANGLE + phase * TAU;
    return vec2<f32>(radius * cos(angle), radius * sin(angle));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    if (pos_depth.w <= 0.0) {
        // Sky is unshadowed.
        textureStore(shadow_out, coord, vec4<f32>(1.0, 1.0, 1.0, 1.0));
        return;
    }

    let dir = sun_dir();
    let normal_material = textureLoad(normal_material_in, coord, 0);
    let normal = normalize(decode_normal(normal_material.xyz));
    let material = unpack_gbuffer_material(normal_material.w);
    let body_slot = unpack_gbuffer_body_slot(normal_material.w);

    // Liquid water computes its own surface and submerged shadows inside `water.wgsl`.
    if (material == params.water_material_id && material_opacity_of(material) < 0.95) {
        textureStore(shadow_out, coord, vec4<f32>(1.0, 1.0, 1.0, 1.0));
        return;
    }

    // Dynamic bodies that opt out of receiving shadows stay fully lit on sunward faces.
    if (body_slot != 0u) {
        let body = dynamic_bodies[body_slot - 1u];
        if ((body.grid_dims_flags.w & DYNAMIC_BODY_FLAG_RECEIVE_SHADOWS) == 0u) {
            textureStore(shadow_out, coord, vec4<f32>(1.0, 1.0, 1.0, 1.0));
            return;
        }
    }

    // Surfaces facing away from the sun are self-shadowed; skipping the trace
    // for them is both correct and about half the shadow rays in a typical
    // frame.
    if (dot(normal, dir) <= 0.0) {
        textureStore(shadow_out, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    // `pos_depth.xyz` is the exact camera-relative hit point on the surface
    // face, so a small outward normal bias avoids self-intersection for both
    // static voxels and arbitrarily rotated dynamic VoxelBody faces.
    let world_pos = camera_origin() + pos_depth.xyz;
    let normal_bias = max(0.015, pos_depth.w * 1e-4);

    // Rotate the disc sampling per pixel and per frame using 128x128x64 STBN
    // blue noise so neighbouring pixels decorrelate spatially and converge fast.
    let jitter = stbn_vec3(gid.xy, params.frame_index, 0u);
    let sun_basis = basis_around(dir);
    let taps = max(params.shadow_taps, 1u);

    let is_foliage = material_is_porous_foliage(material);
    // On steady-state temporal frames (`history_valid != 0`), STBN rotates the
    // solar disc every frame for TAAU accumulation across 8-16 frames:
    //   - Porous 12.5 cm foliage clusters converge cleanly from 1 STBN-rotated
    //     tap/frame (keeping 4 taps on frame 0 / single-frame captures).
    //   - Solid surfaces cap steady-state taps at 4 (High) / 2 (Standard) and
    //     early-out after 2 opposite-disc probes when uniformly lit or occluded,
    //     while frame 0 retains full 4/16-tap single-frame penumbra precision.
    var effective_taps = select(taps, min(taps, 4u), is_foliage);
    if (params.history_valid != 0u) {
        // Steady-state temporal frames rotate a single STBN-stratified solar
        // disc + pixel-footprint probe every frame for TAAU accumulation across
        // 8-16 frames, while frame 0 / single-frame captures retain full 4/16 taps.
        effective_taps = 1u;
    } else if (pos_depth.w > 48.0) {
        effective_taps = 1u;
    } else if (pos_depth.w > 24.0) {
        effective_taps = min(effective_taps, 2u);
    }
    let effective_count = f32(effective_taps);
    let pixel_radius = select(
        0.5 * pos_depth.w * radians(params.camera_fov_degrees) / f32(params.width),
        0.0,
        is_foliage,
    );
    var surface_basis = mat2x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    if (pixel_radius > 0.0) {
        surface_basis = basis_around(normal);
    }

    // Single-call-site progressive variance-adaptive soft-disc shadow loop.
    // Keeping only one call to `trace_shadow_transmittance` avoids 3x shader
    // inlining and register spilling. For `effective_taps >= 3`:
    //   - First 2 taps probe opposite ends (0 deg / 180 deg) of the disc and
    //     pixel footprint; on solid surfaces, if both agree within 0.02 (open
    //     sun or solid umbra), exit at 2 taps.
    //   - At 3 taps (foliage or frame-0 3-way check), exit if range <= 0.04.
    //   - At 8 taps (frame-0 16-tap High tier), exit if mean stabilized <= 0.015.
    var lit = vec3<f32>(0.0);
    var min_vis = vec3<f32>(1e9);
    var max_vis = vec3<f32>(-1e9);
    var mean_4 = vec3<f32>(0.0);
    var samples_taken = 0.0;
    for (var tap = 0u; tap < effective_taps; tap += 1u) {
        var across_pixel: vec2<f32>;
        var across_sun: vec2<f32>;
        if (effective_taps >= 3u && tap < 2u) {
            let p_angle = f32(tap) * (TAU * 0.5) + jitter.y * TAU;
            let s_angle = f32(tap) * (TAU * 0.5) + jitter.z * TAU;
            across_pixel = vec2<f32>(cos(p_angle), sin(p_angle)) * (0.72 * pixel_radius);
            across_sun = vec2<f32>(cos(s_angle), sin(s_angle)) * (0.72 * SUN_ANGULAR_RADIUS);
        } else if (effective_taps >= 4u) {
            let rem_count = max(effective_count - 2.0, 1.0);
            let index = f32(tap - 2u) + jitter.x;
            across_pixel = disc_sample(index, rem_count, jitter.y) * pixel_radius;
            across_sun = disc_sample(index, rem_count, jitter.z) * SUN_ANGULAR_RADIUS;
        } else {
            let index = f32(tap) + jitter.x;
            across_pixel = disc_sample(index, effective_count, jitter.y) * pixel_radius;
            across_sun = disc_sample(index, effective_count, jitter.z) * SUN_ANGULAR_RADIUS;
        }
        let tap_dir = normalize(
            dir + sun_basis[0] * across_sun.x + sun_basis[1] * across_sun.y,
        );
        var sample_vis = vec3<f32>(0.0);
        if (dot(tap_dir, normal) > 0.0) {
            let origin = world_pos
                + surface_basis[0] * across_pixel.x
                + surface_basis[1] * across_pixel.y
                + normal * normal_bias;
            sample_vis = trace_shadow_transmittance(origin + tap_dir * 1e-3, tap_dir, SHADOW_MAX_DISTANCE);
        }
        lit += sample_vis;
        samples_taken += 1.0;
        if (effective_taps >= 3u && tap < 3u) {
            min_vis = min(min_vis, sample_vis);
            max_vis = max(max_vis, sample_vis);
            if (tap == 1u && !is_foliage && all(max_vis - min_vis <= vec3<f32>(0.02))) {
                break;
            }
            if (tap == 2u && all(max_vis - min_vis <= vec3<f32>(0.04))) {
                break;
            }
        } else if (effective_taps >= 12u) {
            if (tap == 3u) {
                mean_4 = lit * 0.25;
            } else if (tap == 7u && all(abs(lit * 0.125 - mean_4) <= vec3<f32>(0.015))) {
                break;
            }
        }
    }

    textureStore(shadow_out, coord, vec4<f32>(lit / max(samples_taken, 1.0), 1.0));
}

/// Lean single-tap STBN-rotated solar-disc shadow pass for steady-state
/// temporal frames (no multi-tap variance loop state in registers).
@compute @workgroup_size(8, 8, 1)
fn main_1tap(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    if (pos_depth.w <= 0.0) {
        textureStore(shadow_out, coord, vec4<f32>(1.0, 1.0, 1.0, 1.0));
        return;
    }

    let dir = sun_dir();
    let normal_material = textureLoad(normal_material_in, coord, 0);
    let normal = normalize(decode_normal(normal_material.xyz));
    let material = unpack_gbuffer_material(normal_material.w);
    if (material == params.water_material_id && material_opacity_of(material) < 0.95) {
        textureStore(shadow_out, coord, vec4<f32>(1.0, 1.0, 1.0, 1.0));
        return;
    }

    let body_slot = unpack_gbuffer_body_slot(normal_material.w);
    if (body_slot != 0u) {
        let body = dynamic_bodies[body_slot - 1u];
        if ((body.grid_dims_flags.w & DYNAMIC_BODY_FLAG_RECEIVE_SHADOWS) == 0u) {
            textureStore(shadow_out, coord, vec4<f32>(1.0, 1.0, 1.0, 1.0));
            return;
        }
    }

    if (dot(normal, dir) <= 0.0) {
        textureStore(shadow_out, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let world_pos = camera_origin() + pos_depth.xyz;
    let normal_bias = max(0.015, pos_depth.w * 1e-4);
    let jitter = stbn_vec3(gid.xy, params.frame_index, 0u);
    let sun_basis = basis_around(dir);
    let across_sun = disc_sample(jitter.x, 1.0, jitter.z) * SUN_ANGULAR_RADIUS;
    let tap_dir = normalize(
        dir + sun_basis[0] * across_sun.x + sun_basis[1] * across_sun.y,
    );
    var lit = vec3<f32>(0.0);
    if (dot(tap_dir, normal) > 0.0) {
        var origin = world_pos + normal * normal_bias;
        if (!material_is_porous_foliage(material)) {
            let pixel_radius = 0.5 * pos_depth.w * radians(params.camera_fov_degrees) / f32(params.width);
            let surface_basis = basis_around(normal);
            let across_pixel = disc_sample(jitter.x, 1.0, jitter.y) * pixel_radius;
            origin += surface_basis[0] * across_pixel.x + surface_basis[1] * across_pixel.y;
        }
        lit = trace_shadow_transmittance(origin + tap_dir * 1e-3, tap_dir, SHADOW_MAX_DISTANCE);
    }
    textureStore(shadow_out, coord, vec4<f32>(lit, 1.0));
}
