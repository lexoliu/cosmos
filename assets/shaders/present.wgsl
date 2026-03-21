enable f16;

struct Params {
    width: u32,
    height: u32,
    bytes_per_row: u32,
    format_kind: u32, // 0=BGRA8_SRGB, 1=RGBA16_FLOAT
    has_voxel: u32,
    _padding0: u32,
    _padding1: u32,
    _padding2: u32,
}

@group(0) @binding(0)
var<storage, read_write> out_words: array<u32>;

@group(0) @binding(1)
var<uniform> params: Params;

fn srgb_encode_approx(linear: f32) -> f32 {
    return pow(linear, 1.0 / 2.2);
}

fn background() -> vec4<f32> {
    return vec4<f32>(0.02, 0.02, 0.03, 1.0);
}

fn voxel_color() -> vec4<f32> {
    // warm-ish block for first visibility milestone
    return vec4<f32>(0.85, 0.75, 0.55, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let y_base_words: u32 = (gid.y * params.bytes_per_row) / 4u;

    var color: vec4<f32> = background();

    if (params.has_voxel != 0u) {
        // draw a centered square as the first voxel visibility milestone
        let cx: u32 = params.width / 2u;
        let cy: u32 = params.height / 2u;
        let dx: u32 = select(cx - gid.x, gid.x - cx, gid.x >= cx);
        let dy: u32 = select(cy - gid.y, gid.y - cy, gid.y >= cy);
        if (dx <= 64u && dy <= 64u) {
            color = voxel_color();
        }
    }

    if (params.format_kind == 0u) {
        let r: f32 = srgb_encode_approx(color.x);
        let g: f32 = srgb_encode_approx(color.y);
        let b: f32 = srgb_encode_approx(color.z);
        let a: f32 = color.w;

        let packed: u32 = pack4x8unorm(vec4<f32>(b, g, r, a));
        let offset_words: u32 = y_base_words + gid.x;
        out_words[offset_words] = packed;
    } else {
        let offset_words: u32 = y_base_words + gid.x * 2u;
        out_words[offset_words + 0u] = pack2x16float(vec2<f32>(color.x, color.y));
        out_words[offset_words + 1u] = pack2x16float(vec2<f32>(color.z, color.w));
    }
}
