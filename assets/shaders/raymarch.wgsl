// Primary ray-march. Walks a DDA traversal of the voxel scene, writes the
// G-buffer (relative position + depth, encoded normal + material) for every
// hit, and updates the interaction probe for the centre pixel.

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

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> scene_words: array<u32>;
@group(0) @binding(2) var<storage, read_write> interaction_probe: InteractionProbe;
@group(0) @binding(3) var pos_depth_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var normal_material_out: texture_storage_2d<rgba32uint, write>;

const RAY_MAX_DISTANCE: f32 = 256.0;
const RAY_MAX_STEPS: u32 = 384u;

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

fn ray_step(component: f32) -> i32 {
    if (component > 0.0001) { return 1; }
    if (component < -0.0001) { return -1; }
    return 0;
}

fn ray_delta(component: f32) -> f32 {
    if (abs(component) < 0.0001) { return 1e20; }
    return abs(1.0 / component);
}

fn initial_side(origin: f32, voxel: i32, step: i32, delta: f32) -> f32 {
    if (step > 0) { return (f32(voxel) + 1.0 - origin) * delta; }
    if (step < 0) { return (origin - f32(voxel)) * delta; }
    return 1e20;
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

    for (var step_index = 0u; step_index < RAY_MAX_STEPS; step_index += 1u) {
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

        if (distance > max_distance) { break; }
        if (voxel_occupied(voxel)) {
            return RayHit(true, voxel, normal, distance);
        }
    }

    return RayHit(false, vec3<i32>(0, 0, 0), vec3<i32>(0, 0, 0), 0.0);
}

fn face_id(normal: vec3<i32>) -> u32 {
    if (normal.x > 0) { return 0u; }
    if (normal.x < 0) { return 1u; }
    if (normal.y > 0) { return 2u; }
    if (normal.y < 0) { return 3u; }
    if (normal.z > 0) { return 4u; }
    return 5u;
}

fn encode_normal(normal: vec3<i32>) -> vec3<u32> {
    // Map {-1, 0, 1} -> {0, 1, 2} so the unsigned channel preserves sign.
    return vec3<u32>(u32(normal.x + 1), u32(normal.y + 1), u32(normal.z + 1));
}

fn update_interaction_probe(scene_nonempty: bool) {
    interaction_probe.has_hit = 0u;
    interaction_probe.hit_x = 0;
    interaction_probe.hit_y = 0;
    interaction_probe.hit_z = 0;
    interaction_probe.place_x = 0;
    interaction_probe.place_y = 0;
    interaction_probe.place_z = 0;
    interaction_probe.face = 0u;
    interaction_probe.material = 0u;
    if (!scene_nonempty) {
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
    let scene_nonempty = scene_chunk_count() != 0u;
    if (gid.x == 0u && gid.y == 0u) {
        update_interaction_probe(scene_nonempty);
    }
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    var pos_depth = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    var normal_material = vec4<u32>(1u, 1u, 1u, 0u);

    if (scene_nonempty) {
        let uv = vec2<f32>(
            (f32(gid.x) + 0.5) / f32(params.width),
            (f32(gid.y) + 0.5) / f32(params.height),
        );
        let ray_dir = view_ray(uv);
        let origin = camera_origin();
        let hit = trace_scene(origin, ray_dir, RAY_MAX_DISTANCE);
        if (hit.hit) {
            let world = vec3<f32>(
                f32(hit.pos.x) + 0.5,
                f32(hit.pos.y) + 0.5,
                f32(hit.pos.z) + 0.5,
            );
            let relative = world - origin;
            pos_depth = vec4<f32>(relative, hit.distance);
            let n = encode_normal(hit.normal);
            // Material id derived from hit y until the scene buffer carries
            // material data: 1 = grass / canopy, 2 = soil / sand, 3 = stone.
            var material: u32 = 3u;
            let y = hit.pos.y;
            if (y >= 64) { material = 1u; }
            else if (y >= -8) { material = 2u; }
            normal_material = vec4<u32>(n.x, n.y, n.z, material);
        }
    }

    textureStore(pos_depth_out, vec2<i32>(i32(gid.x), i32(gid.y)), pos_depth);
    textureStore(normal_material_out, vec2<i32>(i32(gid.x), i32(gid.y)), normal_material);
}
