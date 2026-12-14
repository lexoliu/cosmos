// Seamless 3D triplanar procedural material textures, isotropic finite-difference
// normal perturbation, and parallax occlusion mapping (POM).
//
// Replaces 2D axis-projected value noise (which jumped abruptly across voxel
// corners and edges) with a C^2-continuous 3D quintic FBM + ridged height field
// evaluated in continuous world space, triplanar-blended micro-strata, ray-marched
// parallax occlusion offset, and tetrahedral 3D gradient normal perturbation.
//
// Callers must include `common/material.wgsl` before this module.

struct ProceduralSurface {
    /// Procedurally modulated surface albedo.
    albedo: vec3<f32>,
    /// Procedurally modulated perceptual roughness.
    roughness: f32,
    /// Perturbed shading normal in world space (guaranteed upper-hemisphere).
    normal: vec3<f32>,
    /// POM-resolved surface height in `[0, 1]` (1 = ridge, 0 = groove/crack).
    height: f32,
}

/// Bit-mixed integer lattice hash in `[0, 1)`. Avoids `sin()` precision banding
/// kilometres from the world origin.
fn proc_hash3_i32(cell: vec3<i32>) -> f32 {
    var h = (u32(cell.x) * 0x9E3779B1u)
        ^ (u32(cell.y) * 0x85EBCA77u)
        ^ (u32(cell.z) * 0xC2B2AE3Du);
    h = (h ^ (h >> 16u)) * 0x45D9F3Bu;
    h = h ^ (h >> 16u);
    return f32(h & 0x00FFFFFFu) / 16777216.0;
}

/// C^2-continuous 3D value noise in `[0, 1]` using quintic Hermite interpolation
/// so finite-difference normal gradients never show lattice-face creases.
fn value_noise_3d(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    let n000 = proc_hash3_i32(i + vec3<i32>(0, 0, 0));
    let n100 = proc_hash3_i32(i + vec3<i32>(1, 0, 0));
    let n010 = proc_hash3_i32(i + vec3<i32>(0, 1, 0));
    let n110 = proc_hash3_i32(i + vec3<i32>(1, 1, 0));
    let n001 = proc_hash3_i32(i + vec3<i32>(0, 0, 1));
    let n101 = proc_hash3_i32(i + vec3<i32>(1, 0, 1));
    let n011 = proc_hash3_i32(i + vec3<i32>(0, 1, 1));
    let n111 = proc_hash3_i32(i + vec3<i32>(1, 1, 1));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);

    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);

    return mix(nxy0, nxy1, u.z);
}

/// Three-octave 3D fractal Brownian motion in `[0, 1]`.
fn fbm_3d(p: vec3<f32>) -> f32 {
    let o0 = value_noise_3d(p);
    let o1 = value_noise_3d(p * 2.03 + vec3<f32>(17.3, 31.7, 11.1));
    let o2 = value_noise_3d(p * 4.07 + vec3<f32>(43.1, 7.9, 29.3));
    return o0 * 0.55 + o1 * 0.30 + o2 * 0.15;
}

/// Ridged 3D cellular/crack field in `[0, 1]` where narrow valleys form stone
/// cracks and brick-like micro-grooves, balanced around mean ~0.5.
fn ridged_3d(p: vec3<f32>) -> f32 {
    let v = abs(value_noise_3d(p) * 2.0 - 1.0) * 2.0;
    return smoothstep(0.0, 0.65, v);
}

/// Smooth triplanar axis blend weights (exponent 4) for directional surface
/// projections without branch discontinuities.
fn triplanar_weights(n: vec3<f32>) -> vec3<f32> {
    let a = pow(max(abs(n), vec3<f32>(1e-4)), vec3<f32>(4.0));
    return a / (a.x + a.y + a.z);
}

/// Seamless 3D triplanar height field in `[0, 1]` with octave band-limiting.
///
/// Evaluated strictly in continuous 3D world space (isotropic 3D FBM + ridged
/// cracks + fine micro-grain) so any two adjacent voxel faces meeting at a
/// shared 90-degree edge or corner evaluate the identical scalar field with
/// zero seam discontinuity. High-frequency octaves relax smoothly toward 0.5
/// with distance (`fine_w`, `crack_w`) to prevent Nyquist aliasing on mid/far
/// terrain at native resolution.
fn procedural_height_3d_lod(
    world_pos: vec3<f32>,
    material: u32,
    fine_w: f32,
    crack_w: f32,
) -> f32 {
    let mat_phase = vec3<f32>(
        f32(material & 15u) * 13.7,
        f32((material >> 4u) & 15u) * 23.1,
        f32(material) * 5.3,
    );
    let p = world_pos + mat_phase;
    let broad = fbm_3d(p * 2.6);
    var cracks = 0.5;
    if (crack_w > 1e-3) {
        cracks = mix(0.5, ridged_3d(p * 5.8 + vec3<f32>(3.1, 5.7, 9.2)), crack_w);
    }
    var fine = 0.5;
    if (fine_w > 1e-3) {
        fine = mix(0.5, value_noise_3d(p * 11.5), fine_w);
    }
    return clamp(broad * 0.52 + cracks * 0.34 + fine * 0.14, 0.0, 1.0);
}

/// Full-detail seamless 3D height field in `[0, 1]`.
fn procedural_height_3d(world_pos: vec3<f32>, material: u32) -> f32 {
    return procedural_height_3d_lod(world_pos, material, 1.0, 1.0);
}

/// Orthonormal tangent frame `(T, B)` for a surface normal `n`.
fn procedural_tangent_basis(n: vec3<f32>) -> mat2x3<f32> {
    let helper = select(
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(1.0, 0.0, 0.0),
        abs(n.y) > 0.95,
    );
    let t = normalize(cross(helper, n));
    return mat2x3<f32>(t, cross(n, t));
}

struct PomResult {
    pos: vec3<f32>,
    height: f32,
}

/// Parallax Occlusion Mapping (POM) in 3D tangent space.
///
/// Marches adaptively (8-16 layers depending on viewing angle) along the
/// projected view ray against `procedural_height_3d`, then linearly
/// interpolates the bracketing layers to eliminate height-stepping artifacts.
fn parallax_occlusion_3d(
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    view_dir: vec3<f32>,
    material: u32,
    height_scale: f32,
    fine_w: f32,
    crack_w: f32,
) -> PomResult {
    if (height_scale <= 1e-4) {
        return PomResult(world_pos, procedural_height_3d_lod(world_pos, material, fine_w, crack_w));
    }

    let n_dot_v = clamp(dot(geom_n, view_dir), 0.0, 1.0);
    let basis = procedural_tangent_basis(geom_n);
    let v_t = dot(view_dir, basis[0]);
    let v_b = dot(view_dir, basis[1]);
    // Cap grazing parallax stretch so shallow silhouettes stay stable.
    let v_z = max(n_dot_v, 0.25);
    let max_offset = (basis[0] * v_t + basis[1] * v_b) * (height_scale / v_z);

    let layer_count = round(mix(16.0, 8.0, n_dot_v));
    let step_depth = 1.0 / layer_count;
    let delta_pos = max_offset * step_depth;

    var curr_pos = world_pos;
    var curr_layer = 0.0;
    var curr_depth = 1.0 - procedural_height_3d_lod(curr_pos, material, fine_w, crack_w);
    var prev_depth = curr_depth;
    var prev_pos = curr_pos;

    for (var i = 0u; i < 16u; i += 1u) {
        if (f32(i) >= layer_count || curr_layer >= curr_depth) {
            break;
        }
        prev_pos = curr_pos;
        prev_depth = curr_depth;
        curr_pos -= delta_pos;
        curr_layer += step_depth;
        curr_depth = 1.0 - procedural_height_3d_lod(curr_pos, material, fine_w, crack_w);
    }

    // Linear interpolation between the hit layer and the previous layer.
    let after_diff = curr_depth - curr_layer;
    let before_diff = prev_depth - max(curr_layer - step_depth, 0.0);
    let denom = after_diff - before_diff;
    let weight = select(0.0, clamp(after_diff / denom, 0.0, 1.0), abs(denom) > 1e-5);
    let final_pos = mix(curr_pos, prev_pos, weight);
    let final_height = procedural_height_3d_lod(final_pos, material, fine_w, crack_w);
    return PomResult(final_pos, final_height);
}

/// Isotropic 4-tap tetrahedral finite-difference 3D normal perturbation.
///
/// Computes the 3D gradient of `procedural_height_3d_lod`, projects it onto the
/// tangent plane of `geom_n` (guaranteeing zero tangent-axis seams), and tilts
/// the normal by `bump_strength`.
fn procedural_normal_3d(
    pos: vec3<f32>,
    geom_n: vec3<f32>,
    material: u32,
    bump_strength: f32,
    fine_w: f32,
    crack_w: f32,
) -> vec3<f32> {
    if (bump_strength <= 1e-4) {
        return geom_n;
    }
    const K0: vec3<f32> = vec3<f32>(1.0, -1.0, -1.0);
    const K1: vec3<f32> = vec3<f32>(-1.0, -1.0, 1.0);
    const K2: vec3<f32> = vec3<f32>(-1.0, 1.0, -1.0);
    const K3: vec3<f32> = vec3<f32>(1.0, 1.0, 1.0);
    const EPS: f32 = 0.022;

    let h0 = procedural_height_3d_lod(pos + K0 * EPS, material, fine_w, crack_w);
    let h1 = procedural_height_3d_lod(pos + K1 * EPS, material, fine_w, crack_w);
    let h2 = procedural_height_3d_lod(pos + K2 * EPS, material, fine_w, crack_w);
    let h3 = procedural_height_3d_lod(pos + K3 * EPS, material, fine_w, crack_w);
    let grad = (K0 * h0 + K1 * h1 + K2 * h2 + K3 * h3) / (4.0 * EPS);

    // Project onto surface tangent plane so normal never inverts or tilts axially,
    // and cap extreme ridge slopes so micro-detail preserves diffuse energy balance.
    let tangent_grad = grad - geom_n * dot(grad, geom_n);
    var offset = tangent_grad * bump_strength;
    let slope_len = length(offset);
    if (slope_len > 0.38) {
        offset *= 0.38 / slope_len;
    }
    let perturbed = normalize(geom_n - offset);
    return select(geom_n, perturbed, dot(perturbed, geom_n) > 0.1);
}

/// Seamless 3D anisotropic tree-bark height field in `[0, 1]`.
///
/// Combines vertically stretched meandering bark ridges/fissures, scaly plate
/// cross-cracks, and fine fibrous bark grain evaluated in continuous world space
/// so adjacent trunk voxels share seamless bark plates across corners.
fn wood_bark_height_3d(world_pos: vec3<f32>, fine_w: f32) -> f32 {
    let warp_a = (fbm_3d(world_pos * vec3<f32>(2.1, 0.55, 2.1) + vec3<f32>(3.7, 11.3, 7.9)) - 0.5) * 0.55;
    let warp_b = (fbm_3d(world_pos * vec3<f32>(2.3, 0.60, 2.3) + vec3<f32>(19.1, 2.7, 13.5)) - 0.5) * 0.55;
    let p_bark = vec3<f32>(
        world_pos.x * 5.8 + warp_a * 2.4,
        world_pos.y * 1.15,
        world_pos.z * 5.8 + warp_b * 2.4,
    );
    // Primary deep longitudinal bark fissures & raised plates.
    let furrow_primary = ridged_3d(p_bark);
    // Secondary narrower sub-furrows along the bark plates.
    let furrow_sub = ridged_3d(p_bark * vec3<f32>(2.05, 1.45, 2.05) + vec3<f32>(11.2, 4.3, 8.7));
    // Horizontal scaly plate breaks (lenticels / bark cracks).
    let plate_break = smoothstep(
        0.16,
        0.82,
        value_noise_3d(vec3<f32>(world_pos.x * 6.5, world_pos.y * 4.4, world_pos.z * 6.5) + vec3<f32>(5.1, 17.3, 2.9)),
    );
    var fibers = 0.5;
    if (fine_w > 1e-3) {
        let grain = value_noise_3d(vec3<f32>(world_pos.x * 18.0, world_pos.y * 4.8, world_pos.z * 18.0));
        fibers = mix(0.5, grain, fine_w);
    }
    let h = furrow_primary * 0.54 + furrow_sub * 0.22 + plate_break * 0.14 + fibers * 0.10;
    return clamp(h, 0.0, 1.0);
}

/// Isotropic 4-tap tetrahedral normal perturbation from `wood_bark_height_3d`.
fn wood_bark_normal_3d(
    pos: vec3<f32>,
    geom_n: vec3<f32>,
    bump_strength: f32,
    fine_w: f32,
) -> vec3<f32> {
    if (bump_strength <= 1e-4) {
        return geom_n;
    }
    const K0: vec3<f32> = vec3<f32>(1.0, -1.0, -1.0);
    const K1: vec3<f32> = vec3<f32>(-1.0, -1.0, 1.0);
    const K2: vec3<f32> = vec3<f32>(-1.0, 1.0, -1.0);
    const K3: vec3<f32> = vec3<f32>(1.0, 1.0, 1.0);
    const EPS: f32 = 0.016;

    let h0 = wood_bark_height_3d(pos + K0 * EPS, fine_w);
    let h1 = wood_bark_height_3d(pos + K1 * EPS, fine_w);
    let h2 = wood_bark_height_3d(pos + K2 * EPS, fine_w);
    let h3 = wood_bark_height_3d(pos + K3 * EPS, fine_w);
    let grad = (K0 * h0 + K1 * h1 + K2 * h2 + K3 * h3) / (4.0 * EPS);

    let tangent_grad = grad - geom_n * dot(grad, geom_n);
    var offset = tangent_grad * bump_strength;
    let slope_len = length(offset);
    if (slope_len > 0.48) {
        offset *= 0.48 / slope_len;
    }
    let perturbed = normalize(geom_n - offset);
    return select(geom_n, perturbed, dot(perturbed, geom_n) > 0.15);
}

/// Evaluate realistic 3D tree-trunk bark (vertical furrows, scaly plates, subtle
/// moss flecks) on side faces and concentric growth rings on cut top/bottom faces.
fn evaluate_wood_bark_surface(
    base_albedo: vec3<f32>,
    base_roughness: f32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    view_dir: vec3<f32>,
    distance: f32,
) -> ProceduralSurface {
    let fine_fade = 1.0 - smoothstep(5.0, 14.0, distance);
    let bark_fade = 1.0 - smoothstep(18.0, 56.0, distance);
    let pom_fade = 1.0 - smoothstep(8.0, 22.0, distance);

    // Cut end-grain face (+Y / -Y): concentric heartwood/sapwood rings + bark rim.
    if (abs(geom_n.y) >= 0.72) {
        let local_xz = fract(world_pos.xz) - vec2<f32>(0.5, 0.5);
        let radius = length(local_xz);
        let ring_warp = (fbm_3d(world_pos * 3.6 + vec3<f32>(4.1, 8.3, 1.7)) - 0.5) * 0.085;
        let r_w = max(radius + ring_warp, 0.0);
        let ring_wave = 0.5 + 0.5 * sin(r_w * 54.0);
        let ring_dark = smoothstep(0.12, 0.78, ring_wave);
        let radial_ray = value_noise_3d(vec3<f32>(
            atan2(local_xz.y, local_xz.x) * 6.0,
            world_pos.y * 2.0,
            r_w * 10.0,
        ));
        let heartwood = mix(
            vec3<f32>(0.84, 0.72, 0.56),
            vec3<f32>(1.24, 1.12, 0.92),
            smoothstep(0.12, 0.36, r_w),
        );
        let ring_col = base_albedo * heartwood * mix(0.68, 1.12, ring_dark) * mix(0.92, 1.06, radial_ray);
        let outer_bark_mask = smoothstep(0.41, 0.47, r_w);
        let bark_edge = base_albedo * vec3<f32>(0.42, 0.38, 0.34);
        let final_albedo = mix(ring_col, bark_edge, outer_bark_mask);
        let end_n = procedural_normal_3d(world_pos, geom_n, 6u, 0.028 * bark_fade, fine_fade, 0.0);
        let end_rough = clamp(mix(base_roughness - 0.08, 0.97, outer_bark_mask), 0.35, 0.98);
        return ProceduralSurface(final_albedo, end_rough, end_n, mix(ring_dark, 0.2, outer_bark_mask));
    }

    // Side trunk faces: light single-step tangent relief + deep furrowed bark.
    let n_dot_v = clamp(dot(geom_n, view_dir), 0.0, 1.0);
    let basis = procedural_tangent_basis(geom_n);
    let v_t = dot(view_dir, basis[0]);
    let v_b = dot(view_dir, basis[1]);
    let v_z = max(n_dot_v, 0.35);
    var sample_pos = world_pos;
    var h = wood_bark_height_3d(sample_pos, fine_fade);
    if (pom_fade > 1e-3) {
        let offset = (basis[0] * v_t + basis[1] * v_b) * ((1.0 - h) * 0.042 * pom_fade / v_z);
        sample_pos = world_pos - offset;
        h = wood_bark_height_3d(sample_pos, fine_fade);
    }

    let bark_n = wood_bark_normal_3d(sample_pos, geom_n, 0.095 * bark_fade, fine_fade);

    // Rich botanical bark shading: dark espresso fissures, warm brown plates,
    // sun-weathered silvery-tan ridges, and subtle low-frequency moss flecks.
    let fissure_mask = smoothstep(0.18, 0.56, h);
    let ridge_highlight = smoothstep(0.68, 0.94, h);
    let macro_var = fbm_3d(sample_pos * vec3<f32>(0.9, 0.45, 0.9) + vec3<f32>(13.3, 2.1, 6.7));
    let moss_patch = smoothstep(0.66, 0.84, fbm_3d(sample_pos * 1.15 + vec3<f32>(29.4, 7.2, 41.8)))
        * (1.0 - fissure_mask * 0.55)
        * 0.32;

    let crevice_col = base_albedo * vec3<f32>(0.34, 0.29, 0.24);
    let plate_col = base_albedo * vec3<f32>(1.06, 0.98, 0.88) * mix(0.84, 1.18, macro_var);
    let ridge_col = base_albedo * vec3<f32>(1.26, 1.18, 1.08);
    var bark_albedo = mix(crevice_col, plate_col, fissure_mask);
    bark_albedo = mix(bark_albedo, ridge_col, ridge_highlight * 0.45);
    bark_albedo = mix(bark_albedo, vec3<f32>(0.18, 0.30, 0.14), moss_patch);
    bark_albedo = mix(base_albedo * 0.85, bark_albedo, 0.35 + 0.65 * bark_fade);

    // Fissures are maximally matte; weathered bark ridges catch subtle grazing light.
    let bark_rough = clamp(mix(0.98, max(base_roughness - 0.10, 0.72), fissure_mask), 0.65, 0.99);
    return ProceduralSurface(bark_albedo, bark_rough, bark_n, h);
}

/// Evaluate complete seamless 3D triplanar procedural texture, POM, and normal
/// perturbation for a voxel surface hit.
fn evaluate_procedural_surface(
    material: u32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    view_dir: vec3<f32>,
    distance: f32,
) -> ProceduralSurface {
    let base_albedo = material_albedo_of(material);
    let base_roughness = material_roughness_of(material);
    let metallic = material_metallic_of(material);

    // Distance-based octave band-limiting keeps close-up stone/wood crisp while
    // eliminating sub-pixel Nyquist aliasing on mid- and far-field terrain.
    let fine_fade = 1.0 - smoothstep(4.0, 9.0, distance);
    let crack_fade = 1.0 - smoothstep(6.0, 14.0, distance);
    let detail_fade = 1.0 - smoothstep(10.0, 28.0, distance);
    let pom_fade = 1.0 - smoothstep(8.0, 22.0, distance);

    // Tree trunks and timber use seamless 3D furrowed vertical bark + end-grain growth rings.
    if (material_is_wood_bark(material)) {
        return evaluate_wood_bark_surface(
            base_albedo,
            base_roughness,
            world_pos,
            geom_n,
            view_dir,
            distance,
        );
    }

    // Porous foliage uses soft organic leaf-cluster color variation and wind-
    // advected micro-leaf normal flutter instead of rock-crack POM relief.
    if (material_is_porous_foliage(material)) {
        let p_sway = world_pos - foliage_wind_offset_at(world_pos, params.time_s);
        let canopy_macro = fbm_3d(p_sway * 0.75);
        let leaf_cluster = value_noise_3d(p_sway * 4.2 + vec3<f32>(7.3, 13.1, 5.9));
        let leaf_vein = select(
            0.5,
            value_noise_3d(p_sway * 10.5 + vec3<f32>(21.7, 3.3, 17.1)),
            fine_fade > 1e-3,
        );
        // Sunlit warm-chartreuse tips vs rich deep emerald interior tufts.
        let tip_weight = smoothstep(0.32, 0.78, canopy_macro * 0.55 + leaf_cluster * 0.45);
        let shade_tint = mix(
            vec3<f32>(0.72, 0.84, 0.76),
            vec3<f32>(1.24, 1.18, 0.80),
            tip_weight,
        );
        let fine_mod = 1.0 + (leaf_vein - 0.5) * 0.22 * fine_fade;
        let leaf_albedo = base_albedo * mix(vec3<f32>(1.0), shade_tint, 0.65 + 0.35 * detail_fade) * fine_mod;
        let leaf_n = procedural_normal_3d(
            p_sway,
            geom_n,
            material,
            0.032 * detail_fade,
            fine_fade,
            0.0,
        );
        let leaf_rough = clamp(base_roughness + (0.5 - tip_weight) * 0.10, 0.35, 0.96);
        return ProceduralSurface(leaf_albedo, leaf_rough, leaf_n, tip_weight);
    }

    // Rough matte materials (stone, dirt, wood) get full craggy POM + bump detail;
    // polished metals and smooth ice keep reflections crisp.
    let surface_relief = smoothstep(0.15, 0.85, base_roughness) * (1.0 - metallic * 0.75);
    let height_scale = 0.065 * surface_relief * pom_fade;
    // Scaled for the ~4-8x spatial frequency of `procedural_height_3d` so surface
    // normals tilt realistically (~10-18 deg) without darkening diffuse lighting.
    let bump_strength = 0.055 * surface_relief * detail_fade;

    let pom = parallax_occlusion_3d(
        world_pos,
        geom_n,
        view_dir,
        material,
        height_scale,
        fine_fade,
        crack_fade,
    );
    let shaded_n = procedural_normal_3d(
        pom.pos,
        geom_n,
        material,
        bump_strength,
        fine_fade,
        crack_fade,
    );

    // Seamless 3D macro + micro albedo variation (mean-preserving around 1.0,
    // with zero per-voxel step discontinuities).
    let macro_var = (fbm_3d(pom.pos * 0.85) - 0.5) * 2.0;
    let height_centered = (pom.height - 0.5) * 2.0;
    let tri_w = triplanar_weights(geom_n);
    // Subtle triplanar micro-grain consistent with the 3D field, band-limited in
    // mid/far distance to avoid pixel-to-pixel shimmer at native resolution.
    var micro_3d = 0.0;
    if (fine_fade > 1e-3) {
        micro_3d = ((value_noise_3d(pom.pos * (vec3<f32>(7.5) + tri_w * 0.5)) - 0.5) * 2.0) * fine_fade;
    }

    let albedo_amp = mix(0.05, 0.28, base_roughness) * (1.0 - metallic * 0.85) * detail_fade;
    let cavity_ao = mix(1.0, mix(0.93, 1.07, pom.height), surface_relief * detail_fade);
    let albedo_mod = clamp(
        (1.0 + (macro_var * 0.45 + height_centered * 0.35 + micro_3d * 0.20) * albedo_amp)
            * cavity_ao,
        0.55,
        1.40,
    );

    // Grooves are slightly rougher than raised ridges; metals keep exact authored
    // roughness so rough-conductor furnace behavior stays predictable.
    let rough_amp = 0.08 * (1.0 - metallic) * detail_fade;
    let modulated_roughness = clamp(
        base_roughness - height_centered * rough_amp,
        0.03,
        1.0,
    );

    return ProceduralSurface(
        base_albedo * albedo_mod,
        modulated_roughness,
        shaded_n,
        pom.height,
    );
}
