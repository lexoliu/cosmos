// Primary ray-march. Traces the voxel scene with Halton sub-pixel jitter,
// writes the G-buffer (camera-relative position + depth, encoded normal +
// material id, and camera-/body-relative rg16float motion vectors), and updates
// the unjittered centre-pixel interaction probe.
//
// The traversal itself lives in common/scene.wgsl so the shadow, GI, reflection
// and volumetric passes march the identical hierarchy.

//!include "common/types.wgsl"

override SUBMERGED: bool = false;

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/material.wgsl"
//!include "common/scene.wgsl"
@group(0) @binding(2) var<storage, read_write> interaction_probe: InteractionProbe;
@group(0) @binding(3) var pos_depth_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var normal_material_out: texture_storage_2d<rgba32uint, write>;
/// Row-aligned packed `rg16float` (`pack2x16float`) motion vector buffer copied
/// via DMA into the `Rg16Float` G-buffer attachment (keeps pure WebGPU core
/// WGSL validation without adapter-specific storage texture extensions).
@group(0) @binding(5) var<storage, read_write> motion_pack_out: array<u32>;
/// Dynamic `VoxelBody` motion regions for body-relative velocity emission.
@group(0) @binding(6) var<storage, read> body_motions: array<BodyMotionRegion>;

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
    interaction_probe.hit_offset_x = 0.0;
    interaction_probe.hit_offset_y = 0.0;
    interaction_probe.hit_offset_z = 0.0;
    interaction_probe.body_id_low = 0u;
    interaction_probe.body_id_high = 0u;
}

/// Trace down the unjittered view axis and record what the player is looking at,
/// so the client can target a block without re-tracing on the CPU.
fn update_interaction_probe() {
    clear_interaction_probe();
    // The free surface is visible, but only the solid behind it can be mined.
    let hit = trace_scene_solid(camera_origin(), forward_dir(), PROBE_MAX_DISTANCE, true);
    if (!hit.hit) {
        return;
    }
    let base = vec3<i32>(params.camera_x, params.camera_y, params.camera_z);
    let eye = vec3<f32>(params.camera_frac_x, params.camera_frac_y, params.camera_frac_z);
    let point = eye + forward_dir() * hit.distance;
    var hit_voxel = hit.voxel;
    var hit_normal = hit.local_normal;
    if (hit.body_index != SCENE_NO_BODY) {
        // Dynamic hits use scaled, rotated model coordinates. Return the
        // actual world contact and stable identity even if the BVH is rebuilt.
        let body = dynamic_bodies[hit.body_index];
        interaction_probe.body_id_low = bitcast<u32>(body.chunk_min_id.w);
        interaction_probe.body_id_high = body.payload_meta.z;
        hit_voxel = base + vec3<i32>(floor(point));
        hit_normal = -default_face_normal(hit.normal, vec3<i32>(sign(hit.normal)));
    }
    let place = hit_voxel + hit_normal;
    interaction_probe.hit_x = hit_voxel.x;
    interaction_probe.hit_y = hit_voxel.y;
    interaction_probe.hit_z = hit_voxel.z;
    interaction_probe.place_x = place.x;
    interaction_probe.place_y = place.y;
    interaction_probe.place_z = place.z;
    interaction_probe.face = face_id(hit_normal);
    interaction_probe.material = hit.material;
    let contact = clamp(vec3<f32>(base - hit_voxel) + point, vec3<f32>(0.0), vec3<f32>(1.0));
    interaction_probe.hit_offset_x = contact.x;
    interaction_probe.hit_offset_y = contact.y;
    interaction_probe.hit_offset_z = contact.z;
    interaction_probe.has_hit = select(1u, 2u, hit.body_index != SCENE_NO_BODY);
}

/// Query dynamic `VoxelBody` world-space displacement `(curr - prev)` in metres
/// for a hit point. Returns `vec3(0.0)` for static world geometry.
fn body_displacement_at(world_hit_pos: vec3<f32>) -> vec3<f32> {
    let count = arrayLength(&body_motions);
    for (var i = 0u; i < count; i += 1u) {
        let region = body_motions[i];
        if (region.max_world_and_active.w < 0.5) {
            continue;
        }
        let lo = region.min_world_and_id.xyz;
        let hi = region.max_world_and_active.xyz;
        if (all(world_hit_pos >= lo) && all(world_hit_pos <= hi)) {
            return region.displacement_m.xyz;
        }
    }
    return vec3<f32>(0.0, 0.0, 0.0);
}

fn leaf_displacement(voxel: vec3<i32>, prev_t: f32) -> vec3<f32> {
    return foliage_wind_offset_at(voxel, params.time_s) - foliage_wind_offset_at(voxel, prev_t);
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

    let uv = jittered_screen_uv(gid.xy);
    let ray_dir = view_ray(uv);
    let origin = camera_origin();
    // An eye inside a liquid sees the bed, a moving body or the exit
    // interface. A zero-length hit on the eye's own water voxel would
    // give every pixel sky depth and invalidate translational motion.
    var hit: RayHit;
    if (SUBMERGED) {
        hit = trace_water_medium(origin, ray_dir, MAX_WATER_TRACE_DIST);
    } else {
        hit = trace_scene(origin, ray_dir, RAY_MAX_DISTANCE);
        // On a miss, x carries the resident scene exit to the sky pass.
        pos_depth.x = hit.distance;
    }

    var motion = vec2<f32>(0.0, 0.0);
    if (hit.hit) {
        // Store exact camera-relative surface hit position so shadow, GI,
        // reflection, motion, and shading passes work accurately on both static
        // chunks and arbitrarily rotated dynamic VoxelBody faces.
        let surf_rel_curr = ray_dir * hit.distance;
        pos_depth = vec4<f32>(surf_rel_curr, hit.distance);
        let world_normal = vec3<f32>(hit.normal.x, hit.normal.y, hit.normal.z);
        let n = encode_normal(world_normal);
        let body_slot = select(hit.body_index + 1u, 0u, hit.body_index == SCENE_NO_BODY);
        let packed_mat_body = pack_gbuffer_material_body(hit.material, body_slot);
        normal_material = vec4<u32>(n.x, n.y, n.z, packed_mat_body);

        if (params.history_valid != 0u) {
            var body_disp = vec3<f32>(0.0, 0.0, 0.0);
            if (hit.body_index != SCENE_NO_BODY) {
                body_disp = dynamic_body_world_displacement(hit.body_index, surf_rel_curr);
            }
            if (material_is_porous_foliage(hit.material) && params.time_s > 0.0 && params.wind_strength > 1e-4) {
                let prev_t = max(params.time_s - params.delta_time_s, 0.0);
                if (hit.body_index == SCENE_NO_BODY) {
                    body_disp = leaf_displacement(hit.voxel, prev_t);
                } else {
                    let body = dynamic_bodies[hit.body_index];
                    if (body.payload_meta.w != 0u) {
                        let rest = terrain_source(body) + hit.voxel;
                        body_disp += quat_rotate(body.prev_rotation, leaf_displacement(rest, prev_t));
                    }
                }
            } else if (hit.body_index == SCENE_NO_BODY && material_surface_class(hit.material) == 3u && params.wind_strength > 0.0
                       && params.time_s > 0.0 && hit.distance < MEADOW_RANGE) {
                let up = growth_frame(voxel_radial(hit.voxel))[1];
                let h = blade_height(dot(origin + surf_rel_curr, up));
                if (h > 0.0 && dot(world_normal, up) > 0.5) {
                    let prev_t = max(params.time_s - params.delta_time_s, 0.0);
                    let delta = leaf_displacement(hit.voxel, prev_t);
                    body_disp = (delta - up * dot(up, delta)) * meadow_flex(h);
                }
            } else if (hit.body_index == SCENE_NO_BODY) {
                body_disp = body_displacement_at(origin + surf_rel_curr);
            }
            // Express the previous-frame surface position relative to the
            // previous camera origin: `p_prev - cam_prev = (p_curr - body_disp) - cam_prev
            // = surf_rel_curr + (cam_curr - cam_prev) - body_disp`.
            let surf_rel_prev = surf_rel_curr + camera_delta_from_prev() - body_disp;
            let prev_uv = project_to_prev_uv(surf_rel_prev);
            if (prev_uv.x < -1.5) {
                motion = vec2<f32>(2.0, 2.0);
            } else {
                // Subtracting `uv` (which matches `project_to_prev_uv(ray_dir)`
                // when camera & scene are static) cancels sub-pixel jitter so
                // static surfaces emit exact zero velocity.
                motion = prev_uv - uv;
            }
        }
    } else if (params.history_valid != 0u) {
        // Sky sits at infinity: only camera rotation/FOV moves it.
        let prev_uv = project_to_prev_uv(ray_dir);
        if (prev_uv.x < -1.5) {
            motion = vec2<f32>(2.0, 2.0);
        } else {
            motion = prev_uv - uv;
        }
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    textureStore(pos_depth_out, coord, pos_depth);
    textureStore(normal_material_out, coord, normal_material);
    motion_pack_out[gid.y * params.motion_stride_words + gid.x] = pack2x16float(motion);
}
