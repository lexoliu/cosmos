//!include "common/tonemap.wgsl"

// Distinct from the graph-wide `Params`: this is the present-time upscale
// block, mirroring `UpscaleParams` in `render/src/present.rs`.
struct UpscaleParams {
    render_width: u32,
    render_height: u32,
    output_width: u32,
    output_height: u32,
    output_bytes_per_row: u32,
    map_to_sdr: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0)
var input_image: texture_2d<f32>;

@group(0) @binding(1)
var<uniform> params: UpscaleParams;

@group(0) @binding(2)
var<storage, read_write> out_words: array<u32>;

@group(0) @binding(3)
var surface: texture_storage_2d<rgba16float, write>;

fn clamp_coord(coord: vec2<i32>) -> vec2<i32> {
    return vec2<i32>(
        clamp(coord.x, 0, i32(params.render_width) - 1),
        clamp(coord.y, 0, i32(params.render_height) - 1),
    );
}

fn sample_color(coord: vec2<i32>) -> vec4<f32> {
    return textureLoad(input_image, clamp_coord(coord), 0);
}

fn bilinear_color(output_coord: vec2<u32>) -> vec4<f32> {
    let render_size = vec2<f32>(f32(params.render_width), f32(params.render_height));
    let output_size = vec2<f32>(f32(params.output_width), f32(params.output_height));
    let sample_pos = (vec2<f32>(output_coord) + vec2<f32>(0.5, 0.5)) / output_size * render_size - vec2<f32>(0.5, 0.5);
    let base = vec2<i32>(floor(sample_pos));
    let frac = fract(sample_pos);
    let c00 = sample_color(base);
    let c10 = sample_color(base + vec2<i32>(1, 0));
    let c01 = sample_color(base + vec2<i32>(0, 1));
    let c11 = sample_color(base + vec2<i32>(1, 1));
    let top = mix(c00, c10, frac.x);
    let bottom = mix(c01, c11, frac.x);
    return mix(top, bottom, frac.y);
}

/// Resolve the render target to one output pixel.
///
/// Below native the render target has fewer pixels than the window and a
/// bilinear tap is the right filter. At or above native — supersampling — the
/// footprint covers several source texels, and averaging them is the whole
/// point: a bilinear tap would just pick two of the samples and throw the
/// anti-aliasing away.
fn resolve_color(output_coord: vec2<u32>) -> vec4<f32> {
    if (params.render_width == params.output_width && params.render_height == params.output_height) {
        return textureLoad(input_image, vec2<i32>(output_coord), 0);
    }
    let render_size = vec2<f32>(f32(params.render_width), f32(params.render_height));
    let output_size = vec2<f32>(f32(params.output_width), f32(params.output_height));
    let scale = render_size / output_size;
    if (scale.x <= 1.0 && scale.y <= 1.0) {
        return bilinear_color(output_coord);
    }

    let lo = vec2<f32>(output_coord) * scale;
    let hi = lo + scale;
    let first = vec2<i32>(floor(lo));
    let last = vec2<i32>(ceil(hi)) - vec2<i32>(1, 1);
    var sum = vec4<f32>(0.0);
    var weight_sum = 0.0;
    for (var y = first.y; y <= last.y; y += 1) {
        let wy = max(min(f32(y + 1), hi.y) - max(f32(y), lo.y), 0.0);
        for (var x = first.x; x <= last.x; x += 1) {
            let wx = max(min(f32(x + 1), hi.x) - max(f32(x), lo.x), 0.0);
            let w = wx * wy;
            sum += sample_color(vec2<i32>(x, y)) * w;
            weight_sum += w;
        }
    }
    return sum / max(weight_sum, 1e-5);
}

fn display_color(coord: vec2<u32>) -> vec4<f32> {
    var color = resolve_color(coord);
    if (params.map_to_sdr != 0u) {
        // The float surface composites in linear light even at SDR range.
        let display = agx_tonemap(color.rgb);
        color = vec4<f32>(agx_display_to_linear(display), color.a);
    }
    return color;
}

// Writable float surfaces consume the result of the same resolve as readback.
@compute @workgroup_size(8, 8, 1)
fn present(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < params.output_width && gid.y < params.output_height) {
        textureStore(surface, vec2<i32>(gid.xy), display_color(gid.xy));
    }
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.output_width || gid.y >= params.output_height) {
        return;
    }
    let color = display_color(gid.xy);
    let y_base_words = (gid.y * params.output_bytes_per_row) / 4u;
    let offset_words = y_base_words + gid.x * 2u;
    out_words[offset_words + 0u] = pack2x16float(vec2<f32>(color.x, color.y));
    out_words[offset_words + 1u] = pack2x16float(vec2<f32>(color.z, color.w));
}
