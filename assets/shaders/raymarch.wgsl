// Primary ray-march. Traces the voxel scene, writes the G-buffer (camera-
// relative position + depth, encoded normal + material id) for every hit, and
// updates the interaction probe for the centre pixel.
//
// The traversal itself lives in common/scene.wgsl so the shadow, GI, reflection
// and volumetric passes march the identical hierarchy.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var<storage, read_write> interaction_probe: InteractionProbe;
@group(0) @binding(3) var pos_depth_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var normal_material_out: texture_storage_2d<rgba32uint, write>;

//!include "common/camera.wgsl"

const RAY_MAX_DISTANCE: f32 = 4096.0;
/// Reach of the block-targeting ray, in voxels.
const PROBE_MAX_DISTANCE: f32 = 96.0;

fn clear_interaction_probe() {
    interaction_probe.has_hit = 0u;
    interaction_probe.hit_x = 0;
    interaction_probe.hit_y = 0;
    interaction_probe.hit_z = 0;
    interaction_probe.place_x = 0;
    interaction_probe.place_y = 0;
    interaction_probe.place_z = 0;
    interaction_probe.face = 0u;
    interaction_probe.material = 0u;
}

/// Trace down the view axis and record what the player is looking at, so the
/// client can target a block without re-tracing on the CPU.
fn update_interaction_probe() {
    clear_interaction_probe();
    let hit = trace_scene(camera_origin(), forward_dir(), PROBE_MAX_DISTANCE);
    if (!hit.hit) {
        return;
    }
    // Copy out of the struct before doing arithmetic. Naga lays struct members
    // of vector type out as Metal `packed_int3`, and adding two of them
    // directly generates an `as_type` cast between differently sized vectors,
    // which the Metal compiler rejects outright — the pipeline then fails to
    // build and the client dies on startup.
    let hit_voxel = vec3<i32>(hit.voxel.x, hit.voxel.y, hit.voxel.z);
    let hit_normal = vec3<i32>(hit.local_normal.x, hit.local_normal.y, hit.local_normal.z);
    let place = hit_voxel + hit_normal;
    interaction_probe.hit_x = hit_voxel.x;
    interaction_probe.hit_y = hit_voxel.y;
    interaction_probe.hit_z = hit_voxel.z;
    interaction_probe.place_x = place.x;
    interaction_probe.place_y = place.y;
    interaction_probe.place_z = place.z;
    interaction_probe.face = face_id(hit_normal);
    interaction_probe.material = hit.material;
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

    // Depth <= 0 marks a sky pixel for the later passes.
    var pos_depth = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    var normal_material = vec4<u32>(0u, 0u, 0u, 0u);

    let uv = vec2<f32>(
        (f32(gid.x) + 0.5) / f32(params.width),
        (f32(gid.y) + 0.5) / f32(params.height),
    );
    let origin = camera_origin();
    let dir = view_ray(uv);
    let hit = trace_scene(origin, dir, RAY_MAX_DISTANCE);
    if (hit.hit) {
        // Store exact camera-relative surface hit position so shadow, GI,
        // reflection, and shading passes work accurately on both static chunks
        // and arbitrarily rotated dynamic VoxelBody faces.
        pos_depth = vec4<f32>(dir * hit.distance, hit.distance);
        let world_normal = vec3<f32>(hit.normal.x, hit.normal.y, hit.normal.z);
        let n = encode_normal(world_normal);
        let body_slot = select(hit.body_index + 1u, 0u, hit.body_index == SCENE_NO_BODY);
        let packed_mat_body = pack_gbuffer_material_body(hit.material, body_slot);
        normal_material = vec4<u32>(n.x, n.y, n.z, packed_mat_body);
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    textureStore(pos_depth_out, coord, pos_depth);
    textureStore(normal_material_out, coord, normal_material);
}
