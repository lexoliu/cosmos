// Overlay shader for non-game presets (0 clear, 2 placeholder, 3 start menu,
// 4 loading, 5 settings). The in-game (preset 1) branch lives in the
// dedicated multi-pass graph (raymarch → shadow → shade → atmosphere →
// composite); this shader is no longer dispatched in that case.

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

@group(0) @binding(0) var out_image: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<uniform> params: Params;

fn srgb_encode_approx(linear: f32) -> f32 {
    return pow(linear, 1.0 / 2.2);
}

fn shell_gradient(y: f32) -> vec4<f32> {
    let top = vec3<f32>(0.03, 0.05, 0.10);
    let bottom = vec3<f32>(0.005, 0.008, 0.015);
    return vec4<f32>(mix(bottom, top, clamp(1.0 - y, 0.0, 1.0)), 1.0);
}

fn draw_panel(
    color: ptr<function, vec4<f32>>,
    uv: vec2<f32>,
    min_uv: vec2<f32>,
    max_uv: vec2<f32>,
    fill: vec3<f32>,
) {
    if (all(uv >= min_uv) && all(uv <= max_uv)) {
        let edge = min(min(uv.x - min_uv.x, max_uv.x - uv.x), min(uv.y - min_uv.y, max_uv.y - uv.y));
        let border = select(0.0, 1.0, edge < 0.004);
        (*color) = vec4<f32>(mix(fill, vec3<f32>(0.80, 0.88, 1.0), border), 1.0);
    }
}

fn draw_progress(color: ptr<function, vec4<f32>>, uv: vec2<f32>) {
    let min_uv = vec2<f32>(0.26, 0.68);
    let max_uv = vec2<f32>(0.74, 0.73);
    if (all(uv >= min_uv) && all(uv <= max_uv)) {
        let denom = max(f32(params.overlay_max), 1.0);
        let progress = clamp(f32(params.overlay_value) / denom, 0.0, 1.0);
        let fill_limit = mix(min_uv.x, max_uv.x, progress);
        let pulse = 0.85 + 0.15 * sin(f32(params.frame_index) * 0.12);
        let filled = select(0.0, 1.0, uv.x <= fill_limit);
        let edge = min(min(uv.x - min_uv.x, max_uv.x - uv.x), min(uv.y - min_uv.y, max_uv.y - uv.y));
        let border = select(0.0, 1.0, edge < 0.003);
        let fill_color = vec3<f32>(0.24, 0.68, 1.0) * pulse;
        let empty_color = vec3<f32>(0.10, 0.12, 0.18);
        let bar = mix(empty_color, fill_color, filled);
        (*color) = vec4<f32>(mix(bar, vec3<f32>(0.95, 0.97, 1.0), border), 1.0);
    }
}

fn draw_spinner(color: ptr<function, vec4<f32>>, uv: vec2<f32>) {
    let center = vec2<f32>(0.5, 0.50);
    let delta = uv - center;
    let dist = length(delta);
    if (dist < 0.11 && dist > 0.075) {
        let angle = atan2(delta.y, delta.x);
        let normalized = fract((angle + 3.14159265) / (2.0 * 3.14159265));
        let segment = floor(normalized * 4.0);
        let active_segment = f32(params.frame_index % 4u);
        let highlight = select(0.25, 1.0, segment == active_segment);
        (*color) = vec4<f32>(vec3<f32>(0.30, 0.72, 1.0) * highlight, 1.0);
    }
}

fn background() -> vec4<f32> {
    return vec4<f32>(0.02, 0.02, 0.03, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let uv = vec2<f32>(f32(gid.x) / f32(params.width), f32(gid.y) / f32(params.height));
    var color: vec4<f32> = background();

    if (params.preset == 2u) {
        let cx: u32 = params.width / 2u;
        let cy: u32 = params.height / 2u;
        let dx: u32 = select(cx - gid.x, gid.x - cx, gid.x >= cx);
        let dy: u32 = select(cy - gid.y, gid.y - cy, gid.y >= cy);
        if (dx <= 120u && dy <= 120u) {
            color = vec4<f32>(0.72, 0.82, 0.95, 1.0);
        }
    } else if (params.preset == 3u) {
        color = shell_gradient(uv.y);
        draw_panel(&color, uv, vec2<f32>(0.26, 0.24), vec2<f32>(0.74, 0.76), vec3<f32>(0.10, 0.12, 0.18));
        let selection_band = f32(params.overlay_value) * 0.09;
        draw_panel(
            &color,
            uv,
            vec2<f32>(0.31, 0.39 + selection_band),
            vec2<f32>(0.69, 0.45 + selection_band),
            vec3<f32>(0.20, 0.34, 0.58),
        );
    } else if (params.preset == 4u) {
        color = shell_gradient(uv.y);
        draw_panel(&color, uv, vec2<f32>(0.20, 0.18), vec2<f32>(0.80, 0.82), vec3<f32>(0.08, 0.10, 0.16));
        draw_spinner(&color, uv);
        draw_progress(&color, uv);
    } else if (params.preset == 5u) {
        color = shell_gradient(uv.y);
        draw_panel(&color, uv, vec2<f32>(0.24, 0.24), vec2<f32>(0.76, 0.76), vec3<f32>(0.10, 0.12, 0.18));
        let selection_band = f32(params.overlay_value) * 0.12;
        draw_panel(
            &color,
            uv,
            vec2<f32>(0.32, 0.42 + selection_band),
            vec2<f32>(0.68, 0.50 + selection_band),
            vec3<f32>(0.18, 0.30, 0.54),
        );
    }

    let r: f32 = srgb_encode_approx(color.x);
    let g: f32 = srgb_encode_approx(color.y);
    let b: f32 = srgb_encode_approx(color.z);
    let a: f32 = color.w;
    let encoded = vec4<f32>(b, g, r, a);
    textureStore(out_image, vec2<i32>(i32(gid.x), i32(gid.y)), encoded);
}
