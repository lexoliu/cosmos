// Temporal-spatial denoiser for half-resolution stochastic lighting buffers
// (GI and reflections).
//
// Operates in two modes selected by `DenoiseParams.mode`:
//   - `mode == 0u` (Temporal reprojection + disocclusion clamp):
//     Reprojects the previous frame's accumulated buffer using the `rg16float`
//     motion vector attachment, verifies surface continuity against the
//     previous G-buffer's depth and normal, clamps history to the 3x3 local
//     surface-consistent neighbourhood variance box, and blends (~0.05 current
//     + ~0.95 history when converged; raising current weight up to 0.5-1.0 on
//     disocclusion).
//   - `mode == 1u` (Edge-aware à-trous spatial wavelet pass):
//     5x5 B3-spline kernel sampled at exponentially expanding `stride` (1, 2,
//     4, 8, 16) gated on depth and normal so irradiance never bleeds across
//     silhouettes.
//
// All bounds are derived from `params.width` / `params.height` (and previous
// frame dimensions) rather than `textureDimensions`, so zero-allocation DRS
// sub-viewports never read outside the active region.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
/// In temporal mode: current raw 1-spp sample buffer.
/// In spatial mode: previous à-trous ping-pong buffer.
@group(0) @binding(1) var signal_in: texture_2d<f32>;
/// Current frame G-buffer `position_depth` (`rgba32float`).
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
/// Current frame G-buffer `normal_material` (`rgba32uint`).
@group(0) @binding(3) var normal_material_in: texture_2d<u32>;
/// Output denoised buffer (`rgba16float`). Alpha stores accumulated temporal
/// sample count in temporal mode (1.0 in spatial mode).
@group(0) @binding(4) var signal_out: texture_storage_2d<rgba16float, write>;

struct DenoiseParams {
    stride: i32,
    /// `0u` = temporal reprojection + disocclusion clamp, `1u` = à-trous spatial.
    mode: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(5) var<uniform> denoise: DenoiseParams;
/// Previous frame temporally accumulated buffer (`rgba16float`, alpha = sample count).
@group(0) @binding(6) var history_in: texture_2d<f32>;
/// Current frame `rg16float` motion vector texture (`prev_uv - curr_uv`).
@group(0) @binding(7) var motion_in: texture_2d<f32>;
/// Previous frame G-buffer `position_depth` (`rgba32float`).
@group(0) @binding(8) var prev_pos_depth_in: texture_2d<f32>;
/// Previous frame G-buffer `normal_material` (`rgba32uint`).
@group(0) @binding(9) var prev_normal_material_in: texture_2d<u32>;

//!include "common/camera.wgsl"

/// B3-spline row, the standard à-trous kernel.
const KERNEL: array<f32, 5> = array<f32, 5>(1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0);

const NORMAL_SHARPNESS: f32 = 32.0;
const DEPTH_TOLERANCE: f32 = 0.02;
const MAX_HISTORY_SAMPLES: f32 = 20.0;

/// Full-resolution G-buffer texel a half-res pixel stands for. Must match
/// `gi.wgsl` and `reflect.wgsl`.
fn full_res_coord(half_coord: vec2<i32>, full_limit: vec2<i32>) -> vec2<i32> {
    return clamp(half_coord * 2 + vec2<i32>(1, 1), vec2<i32>(0, 0), full_limit);
}

fn safe_decode_normal(encoded: vec3<u32>) -> vec3<f32> {
    let n = decode_normal(encoded);
    let len = length(n);
    return select(vec3<f32>(0.0, 1.0, 0.0), n / len, len > 1e-4);
}

fn run_temporal(coord: vec2<i32>, half_size: vec2<i32>, full_limit: vec2<i32>) {
    let centre_full = full_res_coord(coord, full_limit);
    let centre_pd = textureLoad(pos_depth_in, centre_full, 0);
    let current = textureLoad(signal_in, coord, 0).rgb;

    if (centre_pd.w <= 0.0) {
        textureStore(signal_out, coord, vec4<f32>(current, 1.0));
        return;
    }

    if (params.history_valid == 0u) {
        textureStore(signal_out, coord, vec4<f32>(current, 1.0));
        return;
    }

    // Reproject using the full-res `rg16float` motion vector first so matte
    // pixels with zero current and zero previous signal (e.g. reflection buffer
    // on rough foliage/terrain) skip all 16-byte G-buffer neighbourhood loads.
    let uv = (vec2<f32>(coord) + vec2<f32>(0.5, 0.5)) / vec2<f32>(half_size);
    let motion = textureLoad(motion_in, centre_full, 0).xy;
    let prev_uv = uv + motion;

    if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv >= vec2<f32>(1.0))) {
        textureStore(signal_out, coord, vec4<f32>(current, 1.0));
        return;
    }

    let prev_full_size = vec2<i32>(i32(max(params.prev_width, 1u)), i32(max(params.prev_height, 1u)));
    let prev_full_limit = prev_full_size - vec2<i32>(1, 1);
    let prev_half_u = half_render_size(max(params.prev_width, 1u), max(params.prev_height, 1u));
    let prev_half_size = vec2<i32>(i32(prev_half_u.x), i32(prev_half_u.y));
    let prev_half_limit = prev_half_size - vec2<i32>(1, 1);

    let prev_pos = prev_uv * vec2<f32>(prev_half_size) - vec2<f32>(0.5, 0.5);
    let prev_base = vec2<i32>(floor(prev_pos));
    let frac = fract(prev_pos);

    if (all(current <= vec3<f32>(1e-5))) {
        let p00 = textureLoad(history_in, clamp(prev_base, vec2<i32>(0), prev_half_limit), 0).rgb;
        let p11 = textureLoad(history_in, clamp(prev_base + vec2<i32>(1, 1), vec2<i32>(0), prev_half_limit), 0).rgb;
        if (all(p00 <= vec3<f32>(1e-5)) && all(p11 <= vec3<f32>(1e-5))) {
            textureStore(signal_out, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
            return;
        }
    }

    let centre_n = safe_decode_normal(textureLoad(normal_material_in, centre_full, 0).xyz);
    let half_limit = half_size - vec2<i32>(1, 1);

    // 1. Gather 5-tap edge-consistent cross neighbourhood moments (hoisted
    //    centre + 4 cardinals) from the current 1-spp buffer for disocclusion
    //    & lighting-change clamping, cutting 16-byte G-buffer bandwidth ~2x.
    var m1 = current;
    var m2 = current * current;
    var nb_w = 1.0;
    let cross_offsets = array<vec2<i32>, 4>(
        vec2<i32>(-1, 0),
        vec2<i32>(1, 0),
        vec2<i32>(0, -1),
        vec2<i32>(0, 1),
    );
    for (var k = 0u; k < 4u; k += 1u) {
        let tap = clamp(coord + cross_offsets[k], vec2<i32>(0, 0), half_limit);
        let tap_full = full_res_coord(tap, full_limit);
        let tap_pd = textureLoad(pos_depth_in, tap_full, 0);
        if (tap_pd.w <= 0.0) {
            continue;
        }
        let tap_n = safe_decode_normal(textureLoad(normal_material_in, tap_full, 0).xyz);
        let depth_rel = abs(tap_pd.w - centre_pd.w) / max(centre_pd.w, 0.25);
        if (dot(centre_n, tap_n) > 0.9 && depth_rel < 0.08) {
            let c = textureLoad(signal_in, tap, 0).rgb;
            m1 += c;
            m2 += c * c;
            nb_w += 1.0;
        }
    }
    let mu = m1 / nb_w;
    let sigma = select(
        vec3<f32>(0.05),
        sqrt(max(m2 / nb_w - mu * mu, vec3<f32>(0.0))),
        nb_w > 1.0,
    );

    let cam_delta = camera_delta_from_prev();
    let expected_prev_depth = length(centre_pd.xyz + cam_delta);

    // 3. Depth- and normal-gated 2x2 bilateral history fetch.
    let weights = array<f32, 4>(
        (1.0 - frac.x) * (1.0 - frac.y),
        frac.x * (1.0 - frac.y),
        (1.0 - frac.x) * frac.y,
        frac.x * frac.y,
    );
    let offsets = array<vec2<i32>, 4>(
        vec2<i32>(0, 0),
        vec2<i32>(1, 0),
        vec2<i32>(0, 1),
        vec2<i32>(1, 1),
    );

    var hist_rgb = vec3<f32>(0.0);
    var hist_len = 0.0;
    var valid_w = 0.0;

    for (var i = 0u; i < 4u; i += 1u) {
        let tap = prev_base + offsets[i];
        if (any(tap < vec2<i32>(0, 0)) || any(tap > prev_half_limit)) {
            continue;
        }
        let tap_full = full_res_coord(tap, prev_full_limit);
        let prev_pd = textureLoad(prev_pos_depth_in, tap_full, 0);
        if (prev_pd.w <= 0.0) {
            continue;
        }
        let prev_n = safe_decode_normal(textureLoad(prev_normal_material_in, tap_full, 0).xyz);
        let n_dot = dot(centre_n, prev_n);
        let depth_diff = abs(prev_pd.w - expected_prev_depth) / max(expected_prev_depth, 0.5);
        if (n_dot > 0.9 && depth_diff < 0.12) {
            let h = textureLoad(history_in, tap, 0);
            let w = weights[i];
            hist_rgb += h.rgb * w;
            hist_len += h.a * w;
            valid_w += w;
        }
    }

    if (valid_w < 1e-3) {
        // Complete disocclusion: drop stale history immediately.
        textureStore(signal_out, coord, vec4<f32>(current, 1.0));
        return;
    }

    hist_rgb /= valid_w;
    hist_len = clamp(hist_len / valid_w, 1.0, MAX_HISTORY_SAMPLES);

    // 4. Disocclusion / variance clamping: tighten clamp and raise current
    //    frame weight up to 0.5 when only partial taps matched.
    let partial_disocclusion = valid_w < 0.75;
    let gamma = select(1.75, 0.85, partial_disocclusion);
    let clamp_pad = max(sigma * gamma, vec3<f32>(0.02));
    let clamped_hist = clamp(hist_rgb, max(mu - clamp_pad, vec3<f32>(0.0)), mu + clamp_pad);

    let next_len = select(
        min(hist_len + 1.0, MAX_HISTORY_SAMPLES),
        min(hist_len * 0.5 + 1.0, 2.0),
        partial_disocclusion,
    );
    // Converged steady-state weight reaches 0.05 current + 0.95 history;
    // partial disocclusion lifts current weight up to 0.5.
    let alpha = select(max(1.0 / next_len, 0.05), max(1.0 / next_len, 0.5), partial_disocclusion);
    let accumulated = mix(clamped_hist, current, alpha);

    textureStore(signal_out, coord, vec4<f32>(accumulated, next_len));
}

fn run_atrous(coord: vec2<i32>, half_size: vec2<i32>, full_limit: vec2<i32>) {
    let centre_full = full_res_coord(coord, full_limit);
    let centre_pos_depth = textureLoad(pos_depth_in, centre_full, 0);

    // Sky has no indirect bounce to filter, and its G-buffer entries carry no
    // usable normal or depth to compare against.
    if (centre_pos_depth.w <= 0.0) {
        textureStore(signal_out, coord, textureLoad(signal_in, coord, 0));
        return;
    }

    let centre_signal = textureLoad(signal_in, coord, 0).rgb;
    let half_limit = half_size - vec2<i32>(1, 1);
    // Fast skip for all-zero matte regions (e.g. reflection buffer on rough
    // surfaces): avoids loading 16-byte G-buffer neighbours when there is no
    // radiance to filter.
    if (all(centre_signal <= vec3<f32>(1e-5))) {
        let s_l = textureLoad(signal_in, clamp(coord + vec2<i32>(-denoise.stride, 0), vec2<i32>(0), half_limit), 0).rgb;
        let s_r = textureLoad(signal_in, clamp(coord + vec2<i32>(denoise.stride, 0), vec2<i32>(0), half_limit), 0).rgb;
        let s_u = textureLoad(signal_in, clamp(coord + vec2<i32>(0, -denoise.stride), vec2<i32>(0), half_limit), 0).rgb;
        let s_d = textureLoad(signal_in, clamp(coord + vec2<i32>(0, denoise.stride), vec2<i32>(0), half_limit), 0).rgb;
        if (all(max(max(s_l, s_r), max(s_u, s_d)) <= vec3<f32>(1e-5))) {
            textureStore(signal_out, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
            return;
        }
    }

    let centre_normal = safe_decode_normal(textureLoad(normal_material_in, centre_full, 0).xyz);
    let centre_depth = centre_pos_depth.w;
    let inv_depth_scale = 1.0 / (DEPTH_TOLERANCE * centre_depth + 1e-3);

    // 3x3 separable SVGF à-trous wavelet kernel [0.25, 0.5, 0.25]:
    // 9 taps per pass instead of 25 (~2.8x less G-buffer bandwidth) while
    // preserving crisp voxel normal/depth edges across multi-stride iterations.
    const K3 = array<f32, 3>(0.25, 0.5, 0.25);
    var sum = centre_signal * 0.25;
    var weight_sum = 0.25;

    for (var dy = -1; dy <= 1; dy += 1) {
        for (var dx = -1; dx <= 1; dx += 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            // Wide strides (>= 8 half-res px) skip diagonal corners (5-tap cross)
            // to cut cache-thrashing long-stride G-buffer reads in half.
            if (denoise.stride >= 8 && dx != 0 && dy != 0) {
                continue;
            }
            let tap = clamp(
                coord + vec2<i32>(dx, dy) * denoise.stride,
                vec2<i32>(0, 0),
                half_limit,
            );
            let tap_full = full_res_coord(tap, full_limit);
            let tap_pos_depth = textureLoad(pos_depth_in, tap_full, 0);
            if (tap_pos_depth.w <= 0.0) {
                continue;
            }
            let depth_err = abs(tap_pos_depth.w - centre_depth) * inv_depth_scale;
            if (depth_err > 5.0) {
                continue;
            }

            let tap_normal =
                safe_decode_normal(textureLoad(normal_material_in, tap_full, 0).xyz);
            let n_dot = max(dot(centre_normal, tap_normal), 0.0);
            if (n_dot < 0.75) {
                continue;
            }
            let normal_weight = pow(n_dot, NORMAL_SHARPNESS);
            let depth_weight = exp(-depth_err);
            let weight = K3[dx + 1] * K3[dy + 1] * normal_weight * depth_weight;
            sum += textureLoad(signal_in, tap, 0).rgb * weight;
            weight_sum += weight;
        }
    }

    // Every neighbour rejected: keep the raw sample rather than emitting black.
    let filtered = select(sum / weight_sum, centre_signal, weight_sum <= 0.0);
    textureStore(signal_out, coord, vec4<f32>(filtered, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_u = half_render_size(params.width, params.height);
    if (gid.x >= half_u.x || gid.y >= half_u.y) {
        return;
    }
    let half_size = vec2<i32>(i32(half_u.x), i32(half_u.y));
    let full_limit = vec2<i32>(max(i32(params.width) - 1, 0), max(i32(params.height) - 1, 0));
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));

    if (denoise.mode == 0u) {
        run_temporal(coord, half_size, full_limit);
    } else {
        run_atrous(coord, half_size, full_limit);
    }
}
