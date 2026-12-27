// Depth-occluded 3D voxel selection outline evaluated directly from the
// primary G-buffer (`pos_depth`, `normal_material`) during final composite.
//
// Only pixels belonging to visible outer faces of `target_voxel` receive a
// thin (~1.1 px) anti-aliased perimeter hairline; buried edges, back faces,
// and foreground-occluded corners are naturally excluded, and the interior of
// every block face stays untouched so procedural surface materials remain clear.

fn apply_voxel_selection_outline(
    color: vec3<f32>,
    pos_depth: vec4<f32>,
    normal_material: vec4<u32>,
    is_hdr: bool,
) -> vec3<f32> {
    if ((params.scene_flags & SCENE_SELECTION) == 0u || pos_depth.w <= 0.0) {
        return color;
    }
    if (unpack_gbuffer_body_slot(normal_material.w) != 0u) {
        return color;
    }

    let raw_n = decode_normal(normal_material.xyz);
    let n_len_sq = dot(raw_n, raw_n);
    if (n_len_sq < 0.25) {
        return color;
    }
    let geom_n = raw_n * inverseSqrt(n_len_sq);

    // Integer subtraction from camera origin preserves sub-millimetre precision
    // anywhere in the planetary coordinate space.
    let target_rel_i = vec3<i32>(
        params.target_voxel_x - params.camera_x,
        params.target_voxel_y - params.camera_y,
        params.target_voxel_z - params.camera_z,
    );
    let cam_frac = vec3<f32>(
        params.camera_frac_x,
        params.camera_frac_y,
        params.camera_frac_z,
    );
    let hit_rel = cam_frac + pos_depth.xyz;
    let hit_voxel_rel = vec3<i32>(floor(hit_rel - geom_n * 0.005));
    if (!all(hit_voxel_rel == target_rel_i)) {
        return color;
    }

    let local = clamp(hit_rel - vec3<f32>(target_rel_i), vec3<f32>(0.0), vec3<f32>(1.0));
    let an = abs(geom_n);
    var u = local.x;
    var v = local.z;
    var w = local.y;
    var axis_a = vec3<f32>(1.0, 0.0, 0.0);
    var axis_b = vec3<f32>(0.0, 0.0, 1.0);
    if (an.x >= an.y && an.x >= an.z) {
        u = local.y;
        v = local.z;
        w = local.x;
        axis_a = vec3<f32>(0.0, 1.0, 0.0);
        axis_b = vec3<f32>(0.0, 0.0, 1.0);
    } else if (an.z >= an.x && an.z >= an.y) {
        u = local.x;
        v = local.y;
        w = local.z;
        axis_a = vec3<f32>(1.0, 0.0, 0.0);
        axis_b = vec3<f32>(0.0, 1.0, 0.0);
    }

    // Ignore internal micro-voxel faces inside porous foliage blocks; only outline
    // faces lying on the voxel's outer cube boundary.
    if (min(w, 1.0 - w) > 0.04) {
        return color;
    }

    // Exact projective screen-space pixel distance to each of the 4 face edges
    // so grazing and perpendicular edges both render as a uniform ~1.1 px hairline.
    let view = normalize(pos_depth.xyz);
    let px_m = pos_depth.w * (2.0 * tan(0.5 * radians(params.camera_fov_degrees)))
        / max(f32(params.height), 1.0);
    let du_m = min(u, 1.0 - u);
    let dv_m = min(v, 1.0 - v);
    let dot_a = dot(view, axis_a);
    let dot_b = dot(view, axis_b);
    let sin_a = sqrt(max(1.0 - dot_a * dot_a, 0.04));
    let sin_b = sqrt(max(1.0 - dot_b * dot_b, 0.04));
    let edge_px = min(du_m * sin_a, dv_m * sin_b) / max(px_m, 1e-4);
    let edge_world = min(du_m, dv_m);

    let edge_mask = (1.0 - smoothstep(0.55, 1.45, edge_px))
        * (1.0 - smoothstep(0.028, 0.042, edge_world));
    if (edge_mask <= 1e-4) {
        return color;
    }

    // Subtle charcoal hairline on lit surfaces, softly adapting to pale silver on
    // very dark surfaces (caves / night) without clashing with surface textures.
    let luma = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    let dark_lo = select(0.05, 0.015, is_hdr);
    let dark_hi = select(0.14, 0.05, is_hdr);
    let dark_surface = 1.0 - smoothstep(dark_lo, dark_hi, luma);
    let dark_ink = vec3<f32>(0.02, 0.025, 0.03);
    let light_ink = select(vec3<f32>(0.88, 0.91, 0.95), vec3<f32>(0.75, 0.80, 0.86), is_hdr);
    let ink = mix(dark_ink, light_ink, dark_surface);
    let alpha = mix(0.55, 0.42, dark_surface) * edge_mask;
    return mix(color, ink, alpha);
}
