// Final composite for sRGB-encoded swap chains (rgba8unorm view of a
// Bgra8UnormSrgb / Rgba8UnormSrgb surface). Reads hdr_b, applies AgX
// tone-mapping and a soft vignette, and writes the display-referred result.
//
// The HDR variant lives in composite_rgba16f.wgsl.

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
@group(0) @binding(5) var ldr_out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(7) var normal_material_in: texture_2d<u32>;

const BLOOM_INTENSITY: f32 = 0.045;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let hdr = textureLoad(hdr_in, coord, 0).rgb;
    // True bilinear upsample of the half-res bloom and volumetric buffers so
    // 2x2 pixel blocks never stair-step across god rays or bright highlights.
    let half_size = vec2<f32>(
        f32(max(params.width / 2u, 1u)),
        f32(max(params.height / 2u, 1u)),
    );
    let half_max = vec2<i32>(max(i32(params.width) / 2 - 1, 0), max(i32(params.height) / 2 - 1, 0));
    let half_pos = (vec2<f32>(gid.xy) + vec2<f32>(0.5, 0.5)) / vec2<f32>(f32(params.width), f32(params.height))
        * half_size - vec2<f32>(0.5, 0.5);
    let half_base = vec2<i32>(floor(half_pos));
    let half_frac = fract(half_pos);
    let c00 = clamp(half_base, vec2<i32>(0, 0), half_max);
    let c10 = clamp(half_base + vec2<i32>(1, 0), vec2<i32>(0, 0), half_max);
    let c01 = clamp(half_base + vec2<i32>(0, 1), vec2<i32>(0, 0), half_max);
    let c11 = clamp(half_base + vec2<i32>(1, 1), vec2<i32>(0, 0), half_max);
    let b00 = textureLoad(bloom_in, c00, 0).rgb;
    let b10 = textureLoad(bloom_in, c10, 0).rgb;
    let b01 = textureLoad(bloom_in, c01, 0).rgb;
    let b11 = textureLoad(bloom_in, c11, 0).rgb;
    let bloom = mix(mix(b00, b10, half_frac.x), mix(b01, b11, half_frac.x), half_frac.y);
    let v00 = textureLoad(vol_in, c00, 0).rgb;
    let v10 = textureLoad(vol_in, c10, 0).rgb;
    let v01 = textureLoad(vol_in, c01, 0).rgb;
    let v11 = textureLoad(vol_in, c11, 0).rgb;
    let vol = mix(mix(v00, v10, half_frac.x), mix(v01, v11, half_frac.x), half_frac.y);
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
