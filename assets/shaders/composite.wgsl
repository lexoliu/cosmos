// Final composite for sRGB-encoded swap chains (rgba8unorm view of a
// Bgra8UnormSrgb / Rgba8UnormSrgb surface). Reads scene radiance, applies AgX
// tone-mapping and a soft vignette, and writes the display-referred result.
//
// The HDR variant lives in composite_rgba16f.wgsl.

//!include "common/types.wgsl"
//!include "common/radiance.wgsl"
//!include "common/tonemap.wgsl"
//!include "common/selection.wgsl"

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
@group(0) @binding(6) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(7) var normal_material_in: texture_2d<u32>;
@group(0) @binding(8) var linear_sampler: sampler;

const BLOOM_INTENSITY: f32 = 0.045;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let hdr = scene_light(textureLoad(hdr_in, coord, 0));
    // Hardware bilinear upsample of the half-res bloom and volumetric buffers,
    // clamped strictly inside the active DRS sub-viewport (2 TMU taps vs 8 loads).
    let half_size = vec2<f32>(
        f32(max(params.width / 2u, 1u)),
        f32(max(params.height / 2u, 1u)),
    );
    let half_px = clamp(
        (vec2<f32>(gid.xy) + vec2<f32>(0.5, 0.5)) / vec2<f32>(f32(params.width), f32(params.height))
            * half_size,
        vec2<f32>(0.5, 0.5),
        max(half_size - vec2<f32>(0.5, 0.5), vec2<f32>(0.5, 0.5)),
    );
    let bloom = textureSampleLevel(
        bloom_in,
        linear_sampler,
        half_px / vec2<f32>(textureDimensions(bloom_in, 0)),
        0.0,
    ).rgb;
    let quarter_size = vec2<f32>(
        f32(max(max(params.width / 2u, 1u) / 2u, 1u)),
        f32(max(max(params.height / 2u, 1u) / 2u, 1u)),
    );
    let quarter_px = clamp(
        (vec2<f32>(gid.xy) + vec2<f32>(0.5, 0.5)) / vec2<f32>(f32(params.width), f32(params.height))
            * quarter_size,
        vec2<f32>(0.5, 0.5),
        max(quarter_size - vec2<f32>(0.5, 0.5), vec2<f32>(0.5, 0.5)),
    );
    let vol = textureSampleLevel(
        vol_in,
        linear_sampler,
        quarter_px / vec2<f32>(textureDimensions(vol_in, 0)),
        0.0,
    ).rgb;
    let combined = hdr + bloom * BLOOM_INTENSITY + vol;
    let exposed = combined * exposure.value * params.exposure;
    var ldr = agx_tonemap(exposed);
    let uv = vec2<f32>(
        (f32(gid.x) + 0.5) / f32(params.width),
        (f32(gid.y) + 0.5) / f32(params.height),
    );
    ldr *= vignette(uv);
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    let normal_material = textureLoad(normal_material_in, coord, 0);
    ldr = apply_voxel_selection_outline(ldr, pos_depth, normal_material, false);
    // No sRGB encode here. AgX's curve is display-referred: it already emits
    // the value the display should receive. Encoding it a second time lifted
    // middle grey from 128 to 182 and pushed the whole frame into the top of
    // the range with no shadows left — that double transfer is what made every
    // image look washed out and low contrast, whatever the scene.
    textureStore(ldr_out, coord, vec4<f32>(ldr, 1.0));
}
