struct Params {
    width: u32,
    height: u32,
    bytes_per_row: u32,
    format_kind: u32, // 0=BGRA8_SRGB
    preset: u32,      // 0=clear, 1=first_voxel, 2=large_voxel
    _padding0: u32,
    _padding1: u32,
    _padding2: u32,
}

@group(0) @binding(0)
var<storage, read_write> out_words: array<u32>;

@group(0) @binding(1)
var<uniform> params: Params;

@group(0) @binding(2)
var<storage, read> scene_words: array<u32>;

fn srgb_encode_approx(linear: f32) -> f32 {
    return pow(linear, 1.0 / 2.2);
}

fn background() -> vec4<f32> {
    return vec4<f32>(0.02, 0.02, 0.03, 1.0);
}

fn voxel_color() -> vec4<f32> {
    return vec4<f32>(0.85, 0.75, 0.55, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let y_base_words: u32 = (gid.y * params.bytes_per_row) / 4u;

    var color: vec4<f32> = background();

    let cx: u32 = params.width / 2u;
    let cy: u32 = params.height / 2u;
    let dx: u32 = select(cx - gid.x, gid.x - cx, gid.x >= cx);
    let dy: u32 = select(cy - gid.y, gid.y - cy, gid.y >= cy);

    let scene_nonempty: bool = scene_words[0] != 0u;

    if (params.preset == 1u && scene_nonempty) {
        if (dx <= 64u && dy <= 64u) {
            color = voxel_color();
        }
    } else if (params.preset == 2u) {
        if (dx <= 120u && dy <= 120u) {
            color = vec4<f32>(0.72, 0.82, 0.95, 1.0);
        }
    }

    let r: f32 = srgb_encode_approx(color.x);
    let g: f32 = srgb_encode_approx(color.y);
    let b: f32 = srgb_encode_approx(color.z);
    let a: f32 = color.w;

    let packed: u32 = pack4x8unorm(vec4<f32>(b, g, r, a));
    let offset_words: u32 = y_base_words + gid.x;
    out_words[offset_words] = packed;
}
