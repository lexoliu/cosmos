// Direct lighting. Reads the G-buffer plus the shadow mask, GI and reflection
// buffers, and resolves each hit against the material palette.
//
// Two things changed here relative to the pass this replaces. Materials now
// come from `assets/materials.toml` by way of the palette buffer instead of
// being guessed from hit altitude, so stone, iron and ice no longer shade
// identically. And ambient occlusion queries the shared hash-indexed
// traversal: the old copy walked every loaded chunk linearly, eight times per
// pixel, which is what made this the most expensive pass in the graph.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var normal_material_in: texture_2d<u32>;
@group(0) @binding(4) var shadow_in: texture_2d<f32>;
@group(0) @binding(5) var gi_in: texture_2d<f32>;
@group(0) @binding(6) var reflect_in: texture_2d<f32>;
@group(0) @binding(7) var hdr_out: texture_storage_2d<rgba16float, write>;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
//!include "common/material.wgsl"
//!include "common/noise.wgsl"
//!include "common/brdf.wgsl"

/// Corner ambient occlusion: count occupied neighbours around the hit face.
///
/// Eight traversal queries per shaded pixel, so this is only affordable
/// because `voxel_occupied` is a hash lookup plus a couple of bit tests.
fn voxel_ao(hit_voxel: vec3<i32>, normal: vec3<f32>) -> f32 {
    let face_axis = vec3<i32>(
        i32(round(normal.x)),
        i32(round(normal.y)),
        i32(round(normal.z)),
    );
    var tangent_a = vec3<i32>(1, 0, 0);
    var tangent_b = vec3<i32>(0, 1, 0);
    if (face_axis.y != 0) {
        tangent_a = vec3<i32>(1, 0, 0);
        tangent_b = vec3<i32>(0, 0, 1);
    } else if (face_axis.x != 0) {
        tangent_a = vec3<i32>(0, 1, 0);
        tangent_b = vec3<i32>(0, 0, 1);
    }

    let root = hit_voxel + face_axis;
    var occupied: i32 = 0;
    if (voxel_occupied(root + tangent_a)) { occupied += 1; }
    if (voxel_occupied(root - tangent_a)) { occupied += 1; }
    if (voxel_occupied(root + tangent_b)) { occupied += 1; }
    if (voxel_occupied(root - tangent_b)) { occupied += 1; }
    if (voxel_occupied(root + tangent_a + tangent_b)) { occupied += 1; }
    if (voxel_occupied(root + tangent_a - tangent_b)) { occupied += 1; }
    if (voxel_occupied(root - tangent_a + tangent_b)) { occupied += 1; }
    if (voxel_occupied(root - tangent_a - tangent_b)) { occupied += 1; }
    return mix(1.0, 0.55, f32(occupied) / 8.0);
}

/// Bilinear-ish 4-tap upsample of a half-resolution buffer within the active
/// DRS sub-viewport.
fn upsample_half(tex: texture_2d<f32>, coord: vec2<i32>) -> vec3<f32> {
    let size = half_render_size(params.width, params.height);
    let limit = vec2<i32>(max(i32(size.x) - 1, 0), max(i32(size.y) - 1, 0));
    let lo = vec2<i32>(min(coord.x / 2, limit.x), min(coord.y / 2, limit.y));
    let hi = vec2<i32>(min(lo.x + 1, limit.x), min(lo.y + 1, limit.y));
    let a = textureLoad(tex, lo, 0).rgb;
    let b = textureLoad(tex, vec2<i32>(hi.x, lo.y), 0).rgb;
    let c = textureLoad(tex, vec2<i32>(lo.x, hi.y), 0).rgb;
    let d = textureLoad(tex, hi, 0).rgb;
    return (a + b + c + d) * 0.25;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    if (pos_depth.w <= 0.0) {
        // Sky pixel — leave transparent for the atmosphere pass to fill in.
        textureStore(hdr_out, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let normal_material = textureLoad(normal_material_in, coord, 0);
    let geometric = normalize(decode_normal(normal_material.xyz));
    let material = unpack_gbuffer_material(normal_material.w);
    let body_slot = unpack_gbuffer_body_slot(normal_material.w);
    let is_dynamic = body_slot != 0u;
    let world_pos = camera_origin() + pos_depth.xyz;
    let voxel_pos = vec3<i32>(floor(world_pos - geometric * 0.01));

    // Evaluate procedural albedo at the voxel centre for static voxels (matching
    // `reference_pathtrace.wgsl`) and in body-local coordinates for dynamic bodies
    // so textures stay locked to moving/rotating hulls without swimming.
    var sample_pos = vec3<f32>(voxel_pos) + vec3<f32>(0.5);
    var sample_normal = geometric;
    if (is_dynamic) {
        let body = dynamic_bodies[body_slot - 1u];
        let local_hit = quat_rotate(body.inv_rotation, pos_depth.xyz - body.pos_rel_radius.xyz);
        sample_normal = normalize(quat_rotate(body.inv_rotation, geometric));
        sample_pos = local_hit - sample_normal * 0.01;
    }

    let roughness = material_roughness_of(material);
    let metallic = material_metallic_of(material);
    let f0 = material_f0(material);
    let albedo = shaded_albedo(material, sample_pos, sample_normal);
    // Metals have no diffuse lobe.
    let diffuse_albedo = albedo * (1.0 - metallic);

    let n = perturbed_normal(geometric, sample_pos, 0.18);
    let v = -normalize(pos_depth.xyz);
    let l = sun_dir();
    let h = normalize(l + v);
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 1e-4);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);

    let lit = textureLoad(shadow_in, coord, 0).r;
    let sun = SUN_RADIANCE * sun_strength() * n_dot_l * lit;

    // Direct sun: Lambert diffuse plus a GGX lobe. The specular highlight is
    // what makes metal and ice read as different surfaces from stone; without
    // it every material shaded as a matte block.
    let fresnel = fresnel_schlick(v_dot_h, f0);
    let specular = fresnel
        * distribution_ggx(n_dot_h, roughness)
        * visibility_smith(max(n_dot_l, 1e-4), n_dot_v, roughness);
    let direct = (diffuse_albedo / 3.14159265 + specular) * sun;

    // Hemisphere ambient, sampled from the same sky the atmosphere pass draws
    // so a surface is not lit by one sky and seen against another. Static voxel
    // corner AO applies to near-field static L2 geometry only; dynamic bodies
    // and distant L1/L0 macro-voxels shade cleanly without static neighbour probes.
    let ao = select(1.0, voxel_ao(voxel_pos, geometric), !is_dynamic && pos_depth.w <= 256.0);
    let sky_ambient = sky_radiance_indirect(n);
    let ground_ambient = sky_radiance_indirect(vec3<f32>(n.x, -abs(n.y) - 0.2, n.z)) * 0.35;
    let hemisphere = mix(ground_ambient, sky_ambient, clamp(0.5 + 0.5 * n.y, 0.0, 1.0));
    let ambient = diffuse_albedo * hemisphere * ao * 0.35;

    // Single-bounce GI and specular reflection, both traced at half res.
    let gi = diffuse_albedo * upsample_half(gi_in, coord) * ao * 0.85;
    let reflection = upsample_half(reflect_in, coord)
        * fresnel_schlick(n_dot_v, f0)
        * mix(1.0, 0.35, roughness);

    let emission = albedo * material_emission_of(material);

    textureStore(
        hdr_out,
        coord,
        vec4<f32>(direct + ambient + gi + reflection + emission, 1.0),
    );
}
