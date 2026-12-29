fn ao_occluder_weight(world: vec3<i32>, cache: ptr<function, ChunkCache>) -> f32 {
    let mat = sample_scene_cached_lod(world, cache, SCENE_LOD_L2).material;
    return occluder_weight(mat);
}

fn occluder_weight(mat: u32) -> f32 {
    // Optical depth through the water is integrated separately.
    if (mat == 0u || is_liquid_water(mat)) {
        return 0.0;
    }
    let op = material_opacity_of(mat);
    if (op < 0.95) {
        return op * 0.35;
    }
    return 1.0;
}

fn corner_ao_term(side_a: f32, side_b: f32, corner: f32) -> f32 {
    let occ = select(side_a + side_b + corner, 3.0, side_a >= 0.99 && side_b >= 0.99);
    return mix(1.0, 0.72, occ / 3.0);
}

/// Smooth bilinear 4-corner voxel ambient occlusion using a single shared
/// `ChunkCache` across all eight face-plane neighbours. Transparent and porous
/// materials contribute reduced occlusion so foliage and glass never darken
/// adjacent ground like solid bricks.
fn voxel_ao(hit_voxel: vec3<i32>, surface_world: vec3<f32>, normal: vec3<f32>) -> f32 {
    let face_axis = vec3<i32>(
        i32(round(normal.x)),
        i32(round(normal.y)),
        i32(round(normal.z)),
    );
    var tangent_a = vec3<i32>(1, 0, 0);
    var tangent_b = vec3<i32>(0, 1, 0);
    var u = fract(surface_world.x);
    var v = fract(surface_world.y);
    if (face_axis.y != 0) {
        tangent_a = vec3<i32>(1, 0, 0);
        tangent_b = vec3<i32>(0, 0, 1);
        u = fract(surface_world.x);
        v = fract(surface_world.z);
    } else if (face_axis.x != 0) {
        tangent_a = vec3<i32>(0, 1, 0);
        tangent_b = vec3<i32>(0, 0, 1);
        u = fract(surface_world.y);
        v = fract(surface_world.z);
    }

    let root = hit_voxel + face_axis;
    var cache = empty_chunk_cache();
    // The far corner and its opposite bound all eight samples.
    // Only air and full water can have a skip span larger than one.
    let diagonal = tangent_a + tangent_b;
    let corner = sample_scene_cached(root + diagonal, &cache);
    let mask = vec3<i32>(~(corner.skip - 1));
    if (all(((root - diagonal) & mask) == ((root + diagonal) & mask))) {
        return 1.0;
    }
    let pp = occluder_weight(corner.material);
    let pa = ao_occluder_weight(root + tangent_a, &cache);
    let na = ao_occluder_weight(root - tangent_a, &cache);
    let pb = ao_occluder_weight(root + tangent_b, &cache);
    let nb = ao_occluder_weight(root - tangent_b, &cache);
    let pn = ao_occluder_weight(root + tangent_a - tangent_b, &cache);
    let np = ao_occluder_weight(root - tangent_a + tangent_b, &cache);
    let nn = ao_occluder_weight(root - tangent_a - tangent_b, &cache);

    let c00 = corner_ao_term(na, nb, nn);
    let c10 = corner_ao_term(pa, nb, pn);
    let c01 = corner_ao_term(na, pb, np);
    let c11 = corner_ao_term(pa, pb, pp);
    return mix(mix(c00, c10, u), mix(c01, c11, u), v);
}

// The four corner samples resolve one-metre neighbours up close.
// Leave porous self-shadowing and dynamic bodies to their own geometry.
fn contact_visibility(voxel: vec3<i32>, position: vec3<f32>, normal: vec3<f32>,
                      distance_m: f32, material: u32, dynamic: bool) -> f32 {
    if (dynamic || distance_m >= 24.0 || material_is_porous_foliage(material)) {
        return 1.0;
    }
    let fade = 1.0 - smoothstep(18.0, 24.0, distance_m);
    return mix(1.0, voxel_ao(voxel, position, normal), fade);
}
