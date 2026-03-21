enable f16;

struct Params {
    width: u32,
    height: u32,
    bytes_per_row: u32,
    format_kind: u32, // 0=BGRA8_SRGB, 1=RGBA16_FLOAT
}

@group(0) @binding(0)
var<storage, read_write> out_words: array<u32>;

@group(0) @binding(1)
var<uniform> params: Params;

fn srgb_encode_approx(linear: f32) -> f32 {
    // cheap-ish approximation is fine for our first-frame presenter
    return pow(linear, 1.0 / 2.2);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let y_base_words: u32 = (gid.y * params.bytes_per_row) / 4u;

    // deterministic color: very dark blue-ish
    let r_lin: f32 = 0.02;
    let g_lin: f32 = 0.02;
    let b_lin: f32 = 0.03;
    let a: f32 = 1.0;

    if (params.format_kind == 0u) {
        // Surface is BGRA8 (sRGB). Write bytes in BGRA order.
        let r: f32 = srgb_encode_approx(r_lin);
        let g: f32 = srgb_encode_approx(g_lin);
        let b: f32 = srgb_encode_approx(b_lin);

        let packed: u32 = pack4x8unorm(vec4<f32>(b, g, r, a));
        let offset_words: u32 = y_base_words + gid.x;
        out_words[offset_words] = packed;
    } else {
        // Surface is RGBA16 float. Pack two f16 per u32.
        let offset_words: u32 = y_base_words + gid.x * 2u;
        out_words[offset_words + 0u] = pack2x16float(vec2<f32>(r_lin, g_lin));
        out_words[offset_words + 1u] = pack2x16float(vec2<f32>(b_lin, a));
    }
}
