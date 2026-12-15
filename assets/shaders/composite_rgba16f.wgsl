// HDR-output variant of composite for Rgba16Float scRGB swap chains.
// Bypasses LDR [0, 1] AgX clamping and writes exposure-scaled linear scRGB
// radiance directly so highlights retain HDR headroom above 1.0.

//!include "common/types.wgsl"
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
@group(0) @binding(5) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(7) var normal_material_in: texture_2d<u32>;
@group(0) @binding(8) var linear_sampler: sampler;

const BLOOM_INTENSITY: f32 = 0.045;
const MAX_F16_RADIANCE: f32 = 65504.0;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let hdr = textureLoad(hdr_in, coord, 0).rgb;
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
    let exposed = max(combined * exposure.value * params.exposure, vec3<f32>(0.0));
    let uv = vec2<f32>(
        (f32(gid.x) + 0.5) / f32(params.width),
        (f32(gid.y) + 0.5) / f32(params.height),
    );
    var scrgb = clamp(exposed * vignette(uv), vec3<f32>(0.0), vec3<f32>(MAX_F16_RADIANCE));
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    let normal_material = textureLoad(normal_material_in, coord, 0);
    scrgb = apply_voxel_selection_outline(scrgb, pos_depth, normal_material, true);
    // Float swap chains composite in linear scRGB with uncapped HDR headroom.
    textureStore(hdr_out, coord, vec4<f32>(scrgb, 1.0));
}
