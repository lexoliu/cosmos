// Keep the chromaticity of a bright source when storing its radiance in
// binary16. Apply extinction and combine light paths in f32 before this step.
fn half_radiance(rgb: vec3<f32>) -> vec3<f32> {
    let peak = max(rgb.r, max(rgb.g, rgb.b));
    let limit = 65504.0; // largest finite IEEE 754 binary16 value
    return max(rgb, vec3<f32>(0.0)) * (limit / max(peak, limit));
}
