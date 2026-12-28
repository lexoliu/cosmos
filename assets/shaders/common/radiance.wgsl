// Keep the chromaticity of a bright source when storing its radiance in
// binary16. Apply extinction and combine light paths in f32 before this step.
const HALF_MAX = 65504.0; // largest finite IEEE 754 binary16 value

fn half_radiance(rgb: vec3<f32>) -> vec3<f32> {
    let peak = max(rgb.r, max(rgb.g, rgb.b));
    return max(rgb, vec3<f32>(0.0)) * (HALF_MAX / max(peak, HALF_MAX));
}

// The opaque sky can be several times brighter than binary16. Store
// excess luminance in the otherwise unused alpha channel. Its *difference*
// is linear under bilinear filtering, unlike a per-texel multiplier.
const LUMA_RGB = vec3<f32>(0.2126, 0.7152, 0.0722);

fn pack_scene(rgb: vec3<f32>) -> vec4<f32> {
    let stored = half_radiance(rgb);
    let excess = max(dot(rgb - stored, LUMA_RGB), 0.0);
    return vec4<f32>(stored, 1.0 + excess / HALF_MAX);
}

fn scene_light(value: vec4<f32>) -> vec3<f32> {
    if (value.a > 1.0) {
        let excess = (value.a - 1.0) * HALF_MAX;
        return value.rgb * (1.0 + excess / max(dot(value.rgb, LUMA_RGB), 1e-5));
    }
    return value.rgb;
}
