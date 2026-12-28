// Extract bright sources in the active DRS sub-viewport. Keep the
// kernel linear so a bright point crossing a tap retains its energy.

//!include "common/radiance.wgsl"

struct ExposureState {
    value: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> mip: BloomMipParams;
@group(0) @binding(1) var bloom_in: texture_2d<f32>;
@group(0) @binding(2) var bloom_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<storage, read> exposure: ExposureState;
@group(0) @binding(4) var linear_sampler: sampler;

//!include "common/bloom.wgsl"

const BLOOM_THRESHOLD: f32 = 1.15;
const BLOOM_KNEE: f32 = 0.55;

fn soft_threshold(color: vec3<f32>) -> vec3<f32> {
    let lum = dot(color, LUMA_RGB);
    let knee = BLOOM_KNEE * BLOOM_THRESHOLD;
    let soft = clamp(lum - BLOOM_THRESHOLD + knee, 0.0, 2.0 * knee);
    let soft_factor = soft * soft / (4.0 * knee + 0.0001);
    let contribution = max(soft_factor, lum - BLOOM_THRESHOLD) / max(lum, 0.0001);
    return max(color * contribution, vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= mip.smaller)) {
        return;
    }

    // Threshold in post-exposure space so sunlit grass/snow never blooms milky
    // in bright daylight while torches, lava, and the sun glow cleanly at any EV,
    // then convert back to scene-linear radiance for `composite.wgsl`.
    let ev_scale = max(exposure.value * mip.exposure, 1e-4);
    let gain = mip.weight / ev_scale;

    // Filter radiance before thresholding. A moving, unresolved emitter
    // can put all its energy into a single tap.
    let light = scene_light(bloom_filter(gid.xy));
    let bloom = half_radiance(soft_threshold(light * ev_scale) * gain);

    textureStore(bloom_out, vec2<i32>(gid.xy), vec4<f32>(bloom, 1.0));
}
