// Final composite for sRGB-encoded swap chains (rgba8unorm view of a
// Bgra8UnormSrgb / Rgba8UnormSrgb surface). Reads hdr_b, applies AgX
// tone-mapping and a soft vignette, and writes the display-referred result.
//
// The HDR variant lives in composite_rgba16f.wgsl.

//!include "common/types.wgsl"
//!include "common/tonemap.wgsl"

struct ExposureState {
    value: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var hdr_in: texture_2d<f32>;
@group(0) @binding(2) var bloom_in: texture_2d<f32>;
@group(0) @binding(3) var vol_in: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> exposure: ExposureState;
@group(0) @binding(5) var ldr_out: texture_storage_2d<rgba8unorm, write>;

const BLOOM_INTENSITY: f32 = 0.045;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let hdr = textureLoad(hdr_in, coord, 0).rgb;
    // Bloom buffer is half-res; sample 4 neighbouring half-res pixels for a
    // cheap bilinear-style upsample without needing a sampler.
    let half_w = max(i32(params.width) / 2 - 1, 0);
    let half_h = max(i32(params.height) / 2 - 1, 0);
    let half_coord = vec2<i32>(min(i32(gid.x) / 2, half_w), min(i32(gid.y) / 2, half_h));
    let half_coord_n = vec2<i32>(min(half_coord.x + 1, half_w), min(half_coord.y + 1, half_h));
    let b00 = textureLoad(bloom_in, half_coord, 0).rgb;
    let b10 = textureLoad(bloom_in, vec2<i32>(half_coord_n.x, half_coord.y), 0).rgb;
    let b01 = textureLoad(bloom_in, vec2<i32>(half_coord.x, half_coord_n.y), 0).rgb;
    let b11 = textureLoad(bloom_in, half_coord_n, 0).rgb;
    let bloom = (b00 + b10 + b01 + b11) * 0.25;
    let v00 = textureLoad(vol_in, half_coord, 0).rgb;
    let v10 = textureLoad(vol_in, vec2<i32>(half_coord_n.x, half_coord.y), 0).rgb;
    let v01 = textureLoad(vol_in, vec2<i32>(half_coord.x, half_coord_n.y), 0).rgb;
    let v11 = textureLoad(vol_in, half_coord_n, 0).rgb;
    let vol = (v00 + v10 + v01 + v11) * 0.25;
    let combined = hdr + bloom * BLOOM_INTENSITY + vol;
    let exposed = combined * exposure.value * params.exposure;
    var ldr = agx_tonemap(exposed);
    let uv = vec2<f32>(
        (f32(gid.x) + 0.5) / f32(params.width),
        (f32(gid.y) + 0.5) / f32(params.height),
    );
    ldr *= vignette(uv);
    // No sRGB encode here. AgX's curve is display-referred: it already emits
    // the value the display should receive. Encoding it a second time lifted
    // middle grey from 128 to 182 and pushed the whole frame into the top of
    // the range with no shadows left — that double transfer is what made every
    // image look washed out and low contrast, whatever the scene.
    textureStore(ldr_out, coord, vec4<f32>(ldr, 1.0));
}
