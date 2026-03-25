struct Params {
    width: u32,
    height: u32,
    bytes_per_row: u32,
    format_kind: u32, // 0=BGRA8_SRGB
    preset: u32,      // 0=clear, 1=first_voxel, 2=large_voxel, 3=start_menu, 4=loading, 5=settings
    frame_index: u32,
    overlay_value: u32,
    overlay_max: u32,
    camera_x: i32,
    camera_y: i32,
    camera_z: i32,
    camera_yaw: f32,
    camera_pitch: f32,
    camera_fov_degrees: f32,
    _pad0: u32,
    _pad1: u32,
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

fn div_floor_32(value: i32) -> i32 {
    let quotient = value / 32;
    let remainder = value % 32;
    if (remainder < 0) {
        return quotient - 1;
    }
    return quotient;
}

fn mod_floor_32(value: i32) -> u32 {
    return u32(value - div_floor_32(value) * 32);
}

fn chunk_payload(coord: vec3<i32>) -> vec2<u32> {
    let chunk_count = scene_chunk_count();
    for (var index = 0u; index < chunk_count; index += 1u) {
        let base = chunk_base(index);
        if (i32(scene_words[base + 0u]) == coord.x
            && i32(scene_words[base + 1u]) == coord.y
            && i32(scene_words[base + 2u]) == coord.z)
        {
            return vec2<u32>(scene_words[base + 3u], scene_words[base + 4u]);
        }
    }
    return vec2<u32>(0u, 0u);
}

fn voxel_occupied(world: vec3<i32>) -> bool {
    let chunk = vec3<i32>(div_floor_32(world.x), div_floor_32(world.y), div_floor_32(world.z));
    let payload = chunk_payload(chunk);
    let offset_words = payload.x;
    let word_count = payload.y;
    if (word_count == 0u) {
        return false;
    }
    let local_x = mod_floor_32(world.x);
    let local_y = mod_floor_32(world.y);
    let local_z = mod_floor_32(world.z);
    let voxel_index = local_x + local_y * 32u + local_z * 1024u;
    let pair_index = offset_words + (voxel_index / 64u) * 2u;
    let bit = voxel_index % 64u;
    if (pair_index + 1u >= offset_words + word_count) {
        return false;
    }
    let lo = scene_words[payload_base() + pair_index];
    let hi = scene_words[payload_base() + pair_index + 1u];
    if (bit < 32u) {
        return (lo & (1u << bit)) != 0u;
    }
    return (hi & (1u << (bit - 32u))) != 0u;
}

struct RayHit {
    hit: bool,
    pos: vec3<i32>,
    normal: vec3<i32>,
    distance: f32,
}

fn camera_origin() -> vec3<f32> {
    return vec3<f32>(
        f32(params.camera_x) + 0.5,
        f32(params.camera_y) + 1.62,
        f32(params.camera_z) + 0.5,
    );
}

fn forward_dir() -> vec3<f32> {
    let cp = cos(params.camera_pitch);
    return normalize(vec3<f32>(
        sin(params.camera_yaw) * cp,
        sin(params.camera_pitch),
        -cos(params.camera_yaw) * cp,
    ));
}

fn sky_color(ray_dir: vec3<f32>) -> vec4<f32> {
    let horizon = clamp(ray_dir.y * 0.5 + 0.5, 0.0, 1.0);
    let low = vec3<f32>(0.10, 0.13, 0.19);
    let high = vec3<f32>(0.48, 0.66, 0.90);
    return vec4<f32>(mix(low, high, horizon), 1.0);
}

fn ray_step(component: f32) -> i32 {
    if (component > 0.0001) {
        return 1;
    }
    if (component < -0.0001) {
        return -1;
    }
    return 0;
}

fn ray_delta(component: f32) -> f32 {
    if (abs(component) < 0.0001) {
        return 1e20;
    }
    return abs(1.0 / component);
}

fn initial_side(origin: f32, voxel: i32, step: i32, delta: f32) -> f32 {
    if (step > 0) {
        return (f32(voxel) + 1.0 - origin) * delta;
    }
    if (step < 0) {
        return (origin - f32(voxel)) * delta;
    }
    return 1e20;
}

fn face_id(normal: vec3<i32>) -> u32 {
    if (normal.x > 0) {
        return 0u;
    }
    if (normal.x < 0) {
        return 1u;
    }
    if (normal.y > 0) {
        return 2u;
    }
    if (normal.y < 0) {
        return 3u;
    }
    if (normal.z > 0) {
        return 4u;
    }
    return 5u;
}

fn trace_scene(origin: vec3<f32>, ray_dir: vec3<f32>, max_distance: f32) -> RayHit {
    var voxel = vec3<i32>(floor(origin));
    let step = vec3<i32>(
        ray_step(ray_dir.x),
        ray_step(ray_dir.y),
        ray_step(ray_dir.z),
    );
    let delta = vec3<f32>(
        ray_delta(ray_dir.x),
        ray_delta(ray_dir.y),
        ray_delta(ray_dir.z),
    );
    var side = vec3<f32>(
        initial_side(origin.x, voxel.x, step.x, delta.x),
        initial_side(origin.y, voxel.y, step.y, delta.y),
        initial_side(origin.z, voxel.z, step.z, delta.z),
    );
    var normal = vec3<i32>(0, 0, 0);
    var distance = 0.0;

    for (var step_index = 0u; step_index < 192u; step_index += 1u) {
        if (side.x <= side.y && side.x <= side.z) {
            voxel.x += step.x;
            distance = side.x;
            side.x += delta.x;
            normal = vec3<i32>(-step.x, 0, 0);
        } else if (side.y <= side.z) {
            voxel.y += step.y;
            distance = side.y;
            side.y += delta.y;
            normal = vec3<i32>(0, -step.y, 0);
        } else {
            voxel.z += step.z;
            distance = side.z;
            side.z += delta.z;
            normal = vec3<i32>(0, 0, -step.z);
        }

        if (distance > max_distance) {
            break;
        }
        if (voxel_occupied(voxel)) {
            return RayHit(true, voxel, normal, distance);
        }
    }

    return RayHit(false, vec3<i32>(0, 0, 0), vec3<i32>(0, 0, 0), 0.0);
}

fn view_ray(uv: vec2<f32>) -> vec3<f32> {
    let aspect = f32(params.width) / f32(params.height);
    let half_fov = 0.5 * radians(params.camera_fov_degrees);
    let screen = vec2<f32>(
        (uv.x * 2.0 - 1.0) * aspect * tan(half_fov),
        (1.0 - uv.y * 2.0) * tan(half_fov),
    );
    let forward = forward_dir();
    let world_up = vec3<f32>(0.0, 1.0, 0.0);
    let right = normalize(cross(forward, world_up));
    let up = normalize(cross(right, forward));
    return normalize(forward + right * screen.x + up * screen.y);
}

fn shade_hit(hit: RayHit, ray_dir: vec3<f32>) -> vec4<f32> {
    let sky = sky_color(ray_dir);
    let base = mix(
        vec3<f32>(0.24, 0.30, 0.18),
        vec3<f32>(0.78, 0.72, 0.58),
        clamp((f32(hit.pos.y) + 32.0) / 320.0, 0.0, 1.0),
    );
    let sun_dir = normalize(vec3<f32>(0.45, 0.80, 0.35));
    let normal = normalize(vec3<f32>(hit.normal));
    let lambert = max(dot(normal, sun_dir), 0.0);
    let face_boost = select(1.18, 1.0, hit.normal.y <= 0);
    let ambient = 0.28;
    let lit = base * face_boost * (ambient + lambert * 0.72);
    let fog = exp(-hit.distance * 0.025);
    return vec4<f32>(mix(sky.xyz, lit, fog), 1.0);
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
    if (params.preset != 1u || scene_words[0] == 0u) {
        return;
    }
    let origin = camera_origin();
    let hit = trace_scene(origin, forward_dir(), 96.0);
    if (!hit.hit) {
        return;
    }
    let place = vec3<i32>(
        hit.pos.x + hit.normal.x,
        hit.pos.y + hit.normal.y,
        hit.pos.z + hit.normal.z,
    );
    interaction_probe.hit_x = hit.pos.x;
    interaction_probe.hit_y = hit.pos.y;
    interaction_probe.hit_z = hit.pos.z;
    interaction_probe.place_x = place.x;
    interaction_probe.place_y = place.y;
    interaction_probe.place_z = place.z;
    interaction_probe.face = face_id(hit.normal);
    interaction_probe.material = 1u;
    interaction_probe.has_hit = 1u;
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
        let ray_dir = view_ray(uv);
        let hit = trace_scene(camera_origin(), ray_dir, 96.0);
        color = select(sky_color(ray_dir), shade_hit(hit, ray_dir), hit.hit);
        if (dx <= 1u || dy <= 1u) {
            color = vec4<f32>(1.0, 1.0, 1.0, 1.0);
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
