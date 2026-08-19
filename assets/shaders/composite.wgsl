// Final composite for sRGB-encoded swap chains (rgba8unorm view of a
// Bgra8UnormSrgb / Rgba8UnormSrgb surface). Reads hdr_b, applies AgX
// tone-mapping and a soft vignette, encodes sRGB → rgba8unorm.
//
// The HDR variant lives in composite_rgba16f.wgsl.

struct Params {
    width: u32,
    height: u32,
    preset: u32,
    frame_index: u32,
    overlay_value: u32,
    overlay_max: u32,
    exposure: f32,
    _pad0: f32,
    camera_x: i32,
    camera_y: i32,
    camera_z: i32,
    _pad1: u32,
    camera_yaw: f32,
    camera_pitch: f32,
    camera_fov_degrees: f32,
    _pad2: u32,
    sun_dir_x: f32,
    sun_dir_y: f32,
    sun_dir_z: f32,
    _pad3: u32,
}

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

const AGX_INSET: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>(0.842479062253094,  0.0423282422610123, 0.0423756549057051),
    vec3<f32>(0.0784335999999992, 0.878468636469772,  0.0784336),
    vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
);

const AGX_OUTSET: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>( 1.19687900512017,   -0.0980208811401368, -0.0990297440797205),
    vec3<f32>(-0.0528968517574562,  1.15190312990417,   -0.0989611768448433),
    vec3<f32>(-0.0529716355144438, -0.0980434501171241,  1.15107367264116),
);

const AGX_MIN_EV: f32 = -12.47393;
const AGX_MAX_EV: f32 =   4.026069;

fn agx_default_curve(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    return  15.5    * x4 * x2
           - 40.14   * x4 * x
           + 31.96   * x4
           -  6.868  * x2 * x
           +  0.4298 * x2
           +  0.1191 * x
           -  0.00232;
}

fn agx_tonemap(color_in: vec3<f32>) -> vec3<f32> {
    var color = color_in;
    color = AGX_INSET * color;
    color = max(color, vec3<f32>(1e-10));
    color = clamp(log2(color), vec3<f32>(AGX_MIN_EV), vec3<f32>(AGX_MAX_EV));
    color = (color - vec3<f32>(AGX_MIN_EV)) / (AGX_MAX_EV - AGX_MIN_EV);
    color = vec3<f32>(
        agx_default_curve(color.x),
        agx_default_curve(color.y),
        agx_default_curve(color.z),
    );
    color = AGX_OUTSET * color;
    return clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn srgb_encode(linear: vec3<f32>) -> vec3<f32> {
    let cutoff = vec3<f32>(0.0031308);
    let lower = linear * 12.92;
    let upper = 1.055 * pow(linear, vec3<f32>(1.0 / 2.4)) - 0.055;
    let mask = step(cutoff, linear);
    return mix(lower, upper, mask);
}

fn vignette(uv: vec2<f32>) -> f32 {
    let centred = uv - vec2<f32>(0.5);
    let dist = length(centred);
    return 1.0 - smoothstep(0.55, 1.05, dist) * 0.45;
}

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
    textureStore(ldr_out, coord, vec4<f32>(srgb_encode(ldr), 1.0));
}
