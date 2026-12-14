// Bloom bright-pass threshold + 13-tap Jimenez downsample with Karis
// luminance-weighted firefly suppression. Reads full-resolution HDR and writes
// mip 0 of the 4/6-mip bloom pyramid within the active DRS sub-viewport.

//!include "common/types.wgsl"

struct ExposureState {
    value: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var hdr_in: texture_2d<f32>;
@group(0) @binding(2) var bloom_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<storage, read> exposure: ExposureState;

const BLOOM_THRESHOLD: f32 = 1.15;
const BLOOM_KNEE: f32 = 0.55;

fn luminance(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn soft_threshold(color: vec3<f32>) -> vec3<f32> {
    let lum = luminance(color);
    let knee = BLOOM_KNEE * BLOOM_THRESHOLD;
    let soft = clamp(lum - BLOOM_THRESHOLD + knee, 0.0, 2.0 * knee);
    let soft_factor = soft * soft / (4.0 * knee + 0.0001);
    let contribution = max(soft_factor, lum - BLOOM_THRESHOLD) / max(lum, 0.0001);
    return max(color * contribution, vec3<f32>(0.0));
}

fn fetch_clamped(c: vec2<i32>, max_xy: vec2<i32>) -> vec3<f32> {
    return max(textureLoad(hdr_in, clamp(c, vec2<i32>(0, 0), max_xy), 0).rgb, vec3<f32>(0.0));
}

fn karis_weight(c: vec3<f32>) -> f32 {
    return 1.0 / (1.0 + luminance(c));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_w = max(params.width / 2u, 1u);
    let half_h = max(params.height / 2u, 1u);
    if (gid.x >= half_w || gid.y >= half_h) {
        return;
    }
    let max_xy = vec2<i32>(max(i32(params.width) - 1, 0), max(i32(params.height) - 1, 0));
    let center = vec2<i32>(i32(gid.x * 2u), i32(gid.y * 2u));

    // 13-tap Jimenez filter pattern around `center`.
    let a = fetch_clamped(center + vec2<i32>(-2, -2), max_xy);
    let b = fetch_clamped(center + vec2<i32>(0, -2), max_xy);
    let c = fetch_clamped(center + vec2<i32>(2, -2), max_xy);
    let d = fetch_clamped(center + vec2<i32>(-2, 0), max_xy);
    let e = fetch_clamped(center, max_xy);
    let f = fetch_clamped(center + vec2<i32>(2, 0), max_xy);
    let g = fetch_clamped(center + vec2<i32>(-2, 2), max_xy);
    let h = fetch_clamped(center + vec2<i32>(0, 2), max_xy);
    let i = fetch_clamped(center + vec2<i32>(2, 2), max_xy);
    let j = fetch_clamped(center + vec2<i32>(-1, -1), max_xy);
    let k = fetch_clamped(center + vec2<i32>(1, -1), max_xy);
    let l = fetch_clamped(center + vec2<i32>(-1, 1), max_xy);
    let m = fetch_clamped(center + vec2<i32>(1, 1), max_xy);

    // Threshold in post-exposure space so sunlit grass/snow never blooms milky
    // in bright daylight while torches, lava, and the sun glow cleanly at any EV,
    // then convert back to scene-linear radiance for `composite.wgsl`.
    let ev_scale = max(exposure.value * params.exposure, 1e-4);
    let inv_ev = 1.0 / ev_scale;

    // 5 overlapping 2x2 groups with Karis averaging to suppress single-pixel fireflies.
    let g0 = soft_threshold((j + k + l + m) * (0.25 * ev_scale));
    let g1 = soft_threshold((a + b + d + e) * (0.25 * ev_scale));
    let g2 = soft_threshold((b + c + e + f) * (0.25 * ev_scale));
    let g3 = soft_threshold((d + e + g + h) * (0.25 * ev_scale));
    let g4 = soft_threshold((e + f + h + i) * (0.25 * ev_scale));

    let w0 = 0.5 * karis_weight(g0);
    let w1 = 0.125 * karis_weight(g1);
    let w2 = 0.125 * karis_weight(g2);
    let w3 = 0.125 * karis_weight(g3);
    let w4 = 0.125 * karis_weight(g4);
    let w_sum = max(w0 + w1 + w2 + w3 + w4, 1e-5);
    let bloom = ((g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / w_sum) * inv_ev;

    textureStore(bloom_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(bloom, 1.0));
}
