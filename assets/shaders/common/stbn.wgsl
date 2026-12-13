// Spatiotemporal Blue Noise (STBN) sampling helpers.
//
// Reads the precomputed 128x128x64 Rgba8Unorm 3D texture bound by each
// stochastic pass at `@group(0) @binding(14)`. Every texel carries four
// decorrelated blue-noise channels so scalar, vec2, and vec3/vec4 samples come
// from a single lookup. Beyond the 64-slice cycle, irrational golden-ratio and
// plastic-constant shifts keep successive cycles decorrelated without
// destroying the spatial blue-noise spectrum.

@group(0) @binding(14) var stbn_tex: texture_3d<f32>;

const STBN_GOLDEN_RATIO: f32 = 0.6180339887498949;
const STBN_PLASTIC_X: f32 = 0.7548776662466927;
const STBN_PLASTIC_Y: f32 = 0.5698402909980532;
const STBN_PLASTIC_Z: f32 = 0.4301597090019468;

/// Sample four decorrelated spatiotemporal blue-noise values in `[0, 1)`.
fn stbn_sample4(pixel: vec2<u32>, frame: u32, salt: u32) -> vec4<f32> {
    let coord = vec3<i32>(
        i32((pixel.x + salt * 37u) & 127u),
        i32((pixel.y + salt * 91u) & 127u),
        i32((frame + salt * 17u) & 63u),
    );
    let raw = textureLoad(stbn_tex, coord, 0);
    let cycle = f32(frame >> 6u);
    if (cycle == 0.0) {
        return raw;
    }
    let shift = vec4<f32>(
        STBN_GOLDEN_RATIO,
        STBN_PLASTIC_X,
        STBN_PLASTIC_Y,
        STBN_PLASTIC_Z,
    ) * cycle;
    return fract(raw + shift);
}

fn stbn_scalar(pixel: vec2<u32>, frame: u32, salt: u32) -> f32 {
    return stbn_sample4(pixel, frame, salt).x;
}

fn stbn_vec2(pixel: vec2<u32>, frame: u32, salt: u32) -> vec2<f32> {
    return stbn_sample4(pixel, frame, salt).xy;
}

fn stbn_vec3(pixel: vec2<u32>, frame: u32, salt: u32) -> vec3<f32> {
    return stbn_sample4(pixel, frame, salt).xyz;
}
