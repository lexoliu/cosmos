// Eye adaptation via 64-bin parallel log-luminance histogram reduction and
// dt-scaled asymmetric pupil dynamics (Spec 05):
//   - `histogram_main`: 16x16 workgroups pool 2x2 squares of scene radiance
//     into a workgroup-shared 64-bin log2-luminance histogram, then flush to
//     global `histogram` atomically.
//   - `main`: 64-thread parallel reduction computes the trimmed geometric-mean
//     log2 luminance and adapts the persisted pupil state with asymmetric time
//     constants: 1.0 s dark->bright contraction, 5.0 s bright->dark dilation.

//!include "common/types.wgsl"

struct ExposureState {
    value: f32,
    adapted_log_lum: f32,
    avg_luminance: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var hdr_in: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> state: ExposureState;
@group(0) @binding(3) var<storage, read_write> histogram: array<atomic<u32>, 64>;

@group(0) @binding(4) var linear_clamp: sampler;

const HISTOGRAM_BINS: u32 = 64u;
// Zero is reserved for black. Quantization and reconstruction use
// the same 63 equal intervals over the remaining luminance range.
const LOG_BINS = f32(HISTOGRAM_BINS - 1u);
const MIN_LOG_LUM: f32 = -8.0;
const MAX_LOG_LUM: f32 = 6.0;
const LOG_LUM_RANGE: f32 = 14.0;
const TARGET_GREY: f32 = 0.18;
/// Spec 05 pupil contraction time constant (dark -> bright): ~1.0 s.
const TAU_BRIGHT_S: f32 = 1.0;
/// Spec 05 pupil dilation + rhodopsin resynthesis time constant (bright -> dark): ~5.0 s.
const TAU_DARK_S: f32 = 5.0;
const MIN_EXPOSURE: f32 = 0.08;
const MAX_EXPOSURE: f32 = 12.0;

fn luminance(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn lum_to_bin(lum: f32) -> u32 {
    if (lum <= 1e-4) {
        return 0u;
    }
    let log_lum = clamp((log2(lum) - MIN_LOG_LUM) / LOG_LUM_RANGE, 0.0, 1.0);
    return min(u32(log_lum * LOG_BINS) + 1u, HISTOGRAM_BINS - 1u);
}

fn bin_to_log_lum(bin: u32) -> f32 {
    if (bin == 0u) {
        return MIN_LOG_LUM;
    }
    return MIN_LOG_LUM + ((f32(bin) - 0.5) / LOG_BINS) * LOG_LUM_RANGE;
}

var<workgroup> local_hist: array<atomic<u32>, 64>;

@compute @workgroup_size(16, 16, 1)
fn histogram_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    if (local_idx < HISTOGRAM_BINS) {
        atomicStore(&local_hist[local_idx], 0u);
    }
    workgroupBarrier();

    let px = gid.xy * 2u;
    if (px.x < params.width && px.y < params.height) {
        // A bilinear fetch integrates all four radiances before binning.
        // At odd extents the last footprint is a single row or column.
        // Its centre stays inside the active viewport of the DRS pool.
        let extent = vec2<u32>(params.width, params.height);
        let area = min(extent - px, vec2<u32>(2u));
        let center = vec2<f32>(px) + 0.5 * vec2<f32>(area);
        let uv = center / vec2<f32>(textureDimensions(hdr_in));
        let lum = luminance(textureSampleLevel(hdr_in, linear_clamp, uv, 0.0).rgb);
        let bin = lum_to_bin(lum);
        // Gentle center-weighted metering (1 at corners -> 3 in center) so
        // glancing toward bright sky does not crush foreground terrain.
        let norm = center / vec2<f32>(extent) - vec2<f32>(0.5);
        let center_w = 1u + u32(clamp((1.0 - dot(norm, norm) * 3.0) * 2.5, 0.0, 2.0));
        atomicAdd(&local_hist[bin], center_w * area.x * area.y);
    }
    workgroupBarrier();

    if (local_idx < HISTOGRAM_BINS) {
        let count = atomicLoad(&local_hist[local_idx]);
        if (count > 0u) {
            atomicAdd(&histogram[local_idx], count);
        }
    }
}

var<workgroup> wg_bin_counts: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_index) bin: u32) {
    let count = f32(atomicLoad(&histogram[bin]));
    // Exclude pure-black bin 0 from the trimmed histogram unless the whole frame is pitch black.
    wg_bin_counts[bin] = select(count, 0.0, bin == 0u);
    workgroupBarrier();

    if (bin == 0u) {
        var total = 0.0;
        for (var b = 1u; b < HISTOGRAM_BINS; b += 1u) {
            total += wg_bin_counts[b];
        }

        // Trim the darkest 20% deep-shadow tail and brightest 4% specular outliers
        // so standing beneath a shaded tree canopy does not crank exposure up and
        // blow out sunlit foliage or snow to pure white.
        var target_log_lum = MIN_LOG_LUM;
        if (total > 0.5) {
            let low_cut = total * 0.20;
            let high_cut = total * 0.96;
            var cum = 0.0;
            var weighted_log = 0.0;
            var kept = 0.0;
            for (var b = 1u; b < HISTOGRAM_BINS; b += 1u) {
                let c = wg_bin_counts[b];
                if (c > 0.0) {
                    let lo = max(cum, low_cut);
                    let hi = min(cum + c, high_cut);
                    let keep = max(hi - lo, 0.0);
                    if (keep > 0.0) {
                        weighted_log += keep * bin_to_log_lum(b);
                        kept += keep;
                    }
                    cum += c;
                }
            }
            target_log_lum = clamp(
                weighted_log / kept,
                MIN_LOG_LUM,
                MAX_LOG_LUM,
            );
        }

        let dt = params.delta_time_s;
        let prev_log_lum = state.adapted_log_lum;
        // Brightening (target > prev): fast 1 s pupil contraction.
        // Darkening (target < prev): slow 5 s pupil dilation + rhodopsin resynthesis.
        let tau = select(TAU_DARK_S, TAU_BRIGHT_S, target_log_lum > prev_log_lum);
        let alpha = 1.0 - exp(-dt / tau);
        let adapted_log_lum = clamp(
            mix(prev_log_lum, target_log_lum, alpha),
            MIN_LOG_LUM,
            MAX_LOG_LUM,
        );
        let avg_lum = max(exp2(adapted_log_lum), 0.0005);
        let exposure = clamp(TARGET_GREY / avg_lum, MIN_EXPOSURE, MAX_EXPOSURE);

        state.value = exposure;
        state.adapted_log_lum = adapted_log_lum;
        state.avg_luminance = avg_lum;
    }
}
