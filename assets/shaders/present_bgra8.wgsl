struct Params {
    width: u32,
    height: u32,
    bytes_per_row: u32,
    format_kind: u32, // 0=BGRA8_SRGB
    preset: u32,      // 0=clear, 1=first_voxel, 2=large_voxel, 3=start_menu, 4=loading, 5=settings
    frame_index: u32,
    overlay_value: u32,
    overlay_max: u32,
}

@group(0) @binding(0)
var<storage, read_write> out_words: array<u32>;

@group(0) @binding(1)
var<uniform> params: Params;

@group(0) @binding(2)
var<storage, read> scene_words: array<u32>;

struct InteractionProbe {
    hit_x: i32,
    hit_y: i32,
    hit_z: i32,
    place_x: i32,
    place_y: i32,
    place_z: i32,
    face: u32,
    material: u32,
    has_hit: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(3)
var<storage, read_write> interaction_probe: InteractionProbe;

fn srgb_encode_approx(linear: f32) -> f32 {
    return pow(linear, 1.0 / 2.2);
}

fn background() -> vec4<f32> {
    return vec4<f32>(0.02, 0.02, 0.03, 1.0);
}

fn voxel_color() -> vec4<f32> {
    return vec4<f32>(0.85, 0.75, 0.55, 1.0);
}

fn shell_gradient(y: f32) -> vec4<f32> {
    let top = vec3<f32>(0.03, 0.05, 0.10);
    let bottom = vec3<f32>(0.005, 0.008, 0.015);
    return vec4<f32>(mix(bottom, top, clamp(1.0 - y, 0.0, 1.0)), 1.0);
}

fn draw_panel(color: ptr<function, vec4<f32>>, uv: vec2<f32>, min_uv: vec2<f32>, max_uv: vec2<f32>, fill: vec3<f32>) {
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

fn scene_chunk_count() -> u32 {
    return scene_words[0];
}

fn chunk_base(index: u32) -> u32 {
    return 1u + index * 5u;
}

fn payload_base() -> u32 {
    return 1u + scene_chunk_count() * 5u;
}

fn is_chunk_solid(coord: vec3<i32>) -> bool {
    let chunk_count = scene_chunk_count();
    for (var index = 0u; index < chunk_count; index += 1u) {
        let base = chunk_base(index);
        if (i32(scene_words[base + 0u]) == coord.x
            && i32(scene_words[base + 1u]) == coord.y
            && i32(scene_words[base + 2u]) == coord.z)
        {
            let offset_words = scene_words[base + 3u];
            let word_count = scene_words[base + 4u];
            for (var word = 0u; word < word_count; word += 1u) {
                if (scene_words[payload_base() + offset_words + word] != 0u) {
                    return true;
                }
            }
            return false;
        }
    }
    return false;
}

fn update_interaction_probe() {
    interaction_probe.has_hit = 0u;
    interaction_probe.hit_x = 0;
    interaction_probe.hit_y = 0;
    interaction_probe.hit_z = 0;
    interaction_probe.place_x = 0;
    interaction_probe.place_y = 0;
    interaction_probe.place_z = 0;
    interaction_probe.face = 0u;
    interaction_probe.material = 0u;
    for (var y = 8; y >= -64; y -= 1) {
        let world = vec3<i32>(0, y, 0);
        let chunk = vec3<i32>(world.x / 32, world.y / 32, world.z / 32);
        if (is_chunk_solid(chunk)) {
            interaction_probe.hit_x = world.x;
            interaction_probe.hit_y = world.y;
            interaction_probe.hit_z = world.z;
            interaction_probe.place_x = world.x;
            interaction_probe.place_y = world.y + 1;
            interaction_probe.place_z = world.z;
            interaction_probe.face = 2u;
            interaction_probe.material = 5u;
            interaction_probe.has_hit = 1u;
            return;
        }
    }
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x == 0u && gid.y == 0u) {
        update_interaction_probe();
    }
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let y_base_words: u32 = (gid.y * params.bytes_per_row) / 4u;
    let uv = vec2<f32>(f32(gid.x) / f32(params.width), f32(gid.y) / f32(params.height));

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

    let packed: u32 = pack4x8unorm(vec4<f32>(b, g, r, a));
    let offset_words: u32 = y_base_words + gid.x;
    out_words[offset_words] = packed;
}
