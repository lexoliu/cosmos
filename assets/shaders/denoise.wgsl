// Edge-aware spatial denoise for the half-resolution GI buffer.
//
// GI casts one cosine-weighted hemisphere ray per half-res pixel, reseeded from
// the frame index, so its raw output is heavy noise that crawls between frames.
// The pass meant to resolve it was an empty stub, and `shade.wgsl` resolved it
// with a four-tap box upsample that is not edge-aware — so the noise reached
// the frame more or less intact, and bled across silhouettes on the way.
//
// This is one a-trous iteration: a 5x5 B3-spline kernel sampled at a stride, so
// it covers a 9x9 neighbourhood for 25 taps. Weights are gated on depth and
// normal, which is what stops irradiance leaking between surfaces that merely
// happen to be adjacent on screen.
//
// It is spatial only. Temporal accumulation is what actually converges a 1-spp
// estimate, and that needs the previous frame's camera in `Params` to
// reproject; this removes the worst of the noise without it.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var gi_in: texture_2d<f32>;
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var normal_material_in: texture_2d<u32>;
@group(0) @binding(4) var gi_out: texture_storage_2d<rgba16float, write>;

/// Gap between taps. Two covers a 9x9 footprint from a 5x5 kernel, which is
/// about as wide as a single iteration can go before the gaps show.
const DENOISE_STRIDE: i32 = 2;

/// B3-spline row, the standard a-trous kernel.
const KERNEL: array<f32, 5> = array<f32, 5>(1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0);

/// How fast a weight falls off with disagreement. Depth is in voxels and scales
/// with distance, so its tolerance is relative rather than absolute.
const NORMAL_SHARPNESS: f32 = 32.0;
const DEPTH_TOLERANCE: f32 = 0.02;

/// Full-resolution G-buffer texel a half-res pixel stands for. Must match the
/// mapping `gi.wgsl` uses, or the denoiser would compare against a different
/// surface than the one the sample was taken on.
fn full_res_coord(half_coord: vec2<i32>, limit: vec2<i32>) -> vec2<i32> {
    return clamp(half_coord * 2 + vec2<i32>(1, 1), vec2<i32>(0, 0), limit);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_size = vec2<i32>(textureDimensions(gi_out));
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    if (any(coord >= out_size)) {
        return;
    }

    let full_size = vec2<i32>(textureDimensions(pos_depth_in));
    let full_limit = full_size - vec2<i32>(1, 1);
    let centre_full = full_res_coord(coord, full_limit);
    let centre_pos_depth = textureLoad(pos_depth_in, centre_full, 0);

    // Sky has no indirect bounce to filter, and its G-buffer entries carry no
    // usable normal or depth to compare against.
    if (centre_pos_depth.w <= 0.0) {
        textureStore(gi_out, coord, textureLoad(gi_in, coord, 0));
        return;
    }

    let centre_normal = normalize(decode_normal(textureLoad(normal_material_in, centre_full, 0).xyz));
    let centre_depth = centre_pos_depth.w;

    var sum = vec3<f32>(0.0);
    var weight_sum = 0.0;
    let half_limit = out_size - vec2<i32>(1, 1);

    for (var dy = -2; dy <= 2; dy += 1) {
        for (var dx = -2; dx <= 2; dx += 1) {
            let tap = clamp(
                coord + vec2<i32>(dx, dy) * DENOISE_STRIDE,
                vec2<i32>(0, 0),
                half_limit,
            );
            let tap_full = full_res_coord(tap, full_limit);
            let tap_pos_depth = textureLoad(pos_depth_in, tap_full, 0);
            if (tap_pos_depth.w <= 0.0) {
                continue;
            }

            let tap_normal =
                normalize(decode_normal(textureLoad(normal_material_in, tap_full, 0).xyz));
            // Voxel faces are axis aligned, so this is effectively "same face".
            let normal_weight = pow(max(dot(centre_normal, tap_normal), 0.0), NORMAL_SHARPNESS);
            if (normal_weight <= 0.0) {
                continue;
            }

            let depth_difference = abs(tap_pos_depth.w - centre_depth);
            let depth_weight = exp(-depth_difference / (DEPTH_TOLERANCE * centre_depth + 1e-3));

            let kernel_weight = KERNEL[dx + 2] * KERNEL[dy + 2];
            let weight = kernel_weight * normal_weight * depth_weight;
            sum += textureLoad(gi_in, tap, 0).rgb * weight;
            weight_sum += weight;
        }
    }

    // Every neighbour rejected: keep the raw sample rather than emitting black.
    let filtered = select(sum / weight_sum, textureLoad(gi_in, coord, 0).rgb, weight_sum <= 0.0);
    textureStore(gi_out, coord, vec4<f32>(filtered, 1.0));
}
