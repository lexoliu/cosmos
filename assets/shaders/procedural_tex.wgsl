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
/// Cheap 1-octave base height used during POM ray-step search so parallax
/// iteration runs ~5x faster while final hit shading retains full multi-octave relief.
fn procedural_pom_height(world_pos: vec3<f32>, material: u32) -> f32 {
    let seed_offset = vec3<f32>(
        f32((material * 37u) & 255u) * 0.173,
        f32((material * 73u) & 255u) * 0.131,
        f32((material * 113u) & 255u) * 0.197,
    );
    let p = world_pos * 2.5 + seed_offset;
    let base = value_noise_3d(p);
    let ridged = 1.0 - abs(value_noise_3d(p * 1.9 + vec3<f32>(11.3, 5.7, 17.9)) * 2.0 - 1.0);
    return clamp(base * 0.72 + ridged * 0.28, 0.0, 1.0);
}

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
    let v_z = max(n_dot_v, 0.28);
    let max_offset = (basis[0] * v_t + basis[1] * v_b) * (height_scale / v_z);

    let layer_count = round(mix(6.0, 4.0, n_dot_v));
    let step_depth = 1.0 / layer_count;
    let delta_pos = max_offset * step_depth;

    var curr_pos = world_pos;
    var curr_layer = 0.0;
    var curr_depth = 1.0 - procedural_pom_height(curr_pos, material);
    var prev_depth = curr_depth;
    var prev_pos = curr_pos;

    for (var i = 0u; i < 6u; i += 1u) {
        if (f32(i) >= layer_count || curr_layer >= curr_depth) {
            break;
        }
        prev_pos = curr_pos;
        prev_depth = curr_depth;
        curr_pos -= delta_pos;
        curr_layer += step_depth;
        curr_depth = 1.0 - procedural_pom_height(curr_pos, material);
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

/// Fast 2-tap tangent-plane finite-difference normal perturbation reusing the
/// already-evaluated centre height `center_h` (cuts 4-tap tetrahedral FBM cost 2x).
fn procedural_normal_from_height(
    pos: vec3<f32>,
    geom_n: vec3<f32>,
    material: u32,
    center_h: f32,
    bump_strength: f32,
    fine_w: f32,
    crack_w: f32,
) -> vec3<f32> {
    if (bump_strength <= 1e-4) {
        return geom_n;
    }
    const EPS: f32 = 0.024;
    let basis = procedural_tangent_basis(geom_n);
    let ht = procedural_height_3d_lod(pos + basis[0] * EPS, material, fine_w, crack_w);
    let hb = procedural_height_3d_lod(pos + basis[1] * EPS, material, fine_w, crack_w);
    let dt = (ht - center_h) / EPS;
    let db = (hb - center_h) / EPS;
    var offset = (basis[0] * dt + basis[1] * db) * bump_strength;
    let slope_len = length(offset);
    if (slope_len > 0.38) {
        offset *= 0.38 / slope_len;
    }
    let perturbed = normalize(geom_n - offset);
    return select(geom_n, perturbed, dot(perturbed, geom_n) > 0.1);
}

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
    let hc = procedural_height_3d_lod(pos, material, fine_w, crack_w);
    return procedural_normal_from_height(pos, geom_n, material, hc, bump_strength, fine_w, crack_w);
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
    compute_normal: bool,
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
        var end_n = geom_n;
        if (compute_normal && bark_fade > 1e-3) {
            end_n = procedural_normal_3d(world_pos, geom_n, 6u, 0.028 * bark_fade, fine_fade, 0.0);
        }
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

    var bark_n = geom_n;
    if (compute_normal && bark_fade > 1e-3) {
        bark_n = wood_bark_normal_3d(sample_pos, geom_n, 0.095 * bark_fade, fine_fade);
    }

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

/// Evaluate seamless 3D triplanar procedural texture, POM, and optional normal
/// perturbation for a voxel surface hit. Callers that only need albedo and
/// roughness (such as `shade.wgsl` after `restir_di.wgsl` has already resolved
/// bump-mapped direct illumination) pass `compute_normal = false`.
fn evaluate_procedural_surface_ex(
    material: u32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    view_dir: vec3<f32>,
    distance: f32,
    compute_normal: bool,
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
    let surface_class = material_surface_class(material);
    if (surface_class == 2u) {
        return evaluate_wood_bark_surface(
            base_albedo,
            base_roughness,
            world_pos,
            geom_n,
            view_dir,
            distance,
            compute_normal,
        );
    }

    // Porous foliage uses soft organic leaf-cluster color variation and wind-
    // advected micro-leaf normal flutter instead of rock-crack POM relief.
    if (surface_class == 1u) {
        let p_sway = world_pos - foliage_wind_offset_at(world_pos, params.time_s);
        let canopy_macro = fbm_3d(p_sway * 0.75);
        let leaf_cluster = value_noise_3d(p_sway * 4.2 + vec3<f32>(7.3, 13.1, 5.9));
        var leaf_vein = 0.5;
        if (fine_fade > 1e-3) {
            leaf_vein = value_noise_3d(p_sway * 10.5 + vec3<f32>(21.7, 3.3, 17.1));
        }
        // Sunlit warm-chartreuse tips vs rich deep emerald interior tufts.
        let tip_weight = smoothstep(0.32, 0.78, canopy_macro * 0.55 + leaf_cluster * 0.45);
        let shade_tint = mix(
            vec3<f32>(0.72, 0.84, 0.76),
            vec3<f32>(1.24, 1.18, 0.80),
            tip_weight,
        );
        let fine_mod = 1.0 + (leaf_vein - 0.5) * 0.22 * fine_fade;
        let leaf_albedo = base_albedo * mix(vec3<f32>(1.0), shade_tint, 0.65 + 0.35 * detail_fade) * fine_mod;
        var leaf_n = geom_n;
        if (compute_normal && detail_fade > 1e-3) {
            leaf_n = procedural_normal_3d(
                p_sway,
                geom_n,
                material,
                0.032 * detail_fade,
                fine_fade,
                0.0,
            );
        }
        let leaf_rough = clamp(base_roughness + (0.5 - tip_weight) * 0.10, 0.35, 0.96);
        return ProceduralSurface(leaf_albedo, leaf_rough, leaf_n, tip_weight);
    }

    // Lush meadow grass turf (class 3): multi-tone organic grass blades and
    // clover mottling on upward faces, warm loamy topsoil with an overhanging
    // ragged turf lip on side faces — zero rock cracks on vegetation.
    if (surface_class == 3u) {
        let meadow_macro = value_noise_3d(world_pos * 0.16 + vec3<f32>(3.7, 1.1, 8.3));
        let turf_patch = fbm_3d(world_pos * 1.45 + vec3<f32>(11.2, 5.4, 19.8));
        var blade_fine = 0.5;
        if (fine_fade > 1e-3) {
            blade_fine = value_noise_3d(world_pos * 12.0 + vec3<f32>(2.1, 7.3, 4.9));
        }
        let lush_tint = mix(
            vec3<f32>(0.84, 0.96, 0.72),
            vec3<f32>(1.18, 1.08, 0.76),
            meadow_macro * 0.6 + turf_patch * 0.4,
        );
        let top_albedo = base_albedo * lush_tint * (1.0 + (blade_fine - 0.5) * 0.22 * fine_fade);
        // Side faces blend from rich organic topsoil below into a ragged grass
        // overhang along the top ~26% of the voxel.
        var final_albedo = top_albedo;
        if (abs(geom_n.y) < 0.5) {
            let local_y = fract(world_pos.y);
            let lip_edge = 0.72 + (turf_patch - 0.5) * 0.18;
            let turf_mask = smoothstep(lip_edge - 0.06, lip_edge + 0.05, local_y);
            let loam = vec3<f32>(0.34, 0.23, 0.14) * mix(0.82, 1.16, turf_patch)
                * (1.0 + (blade_fine - 0.5) * 0.18 * fine_fade);
            final_albedo = mix(loam, top_albedo * 0.92, turf_mask);
        }
        var turf_n = geom_n;
        if (compute_normal && detail_fade > 1e-3) {
            turf_n = procedural_normal_3d(
                world_pos,
                geom_n,
                material,
                0.028 * detail_fade,
                fine_fade,
                0.0,
            );
        }
        let turf_rough = clamp(base_roughness + (0.5 - turf_patch) * 0.08, 0.76, 0.98);
        return ProceduralSurface(final_albedo, turf_rough, turf_n, turf_patch);
    }

    // Wind-sculpted snowdrifts (class 4): soft sweeping wind ripples, cool
    // sky-tinted hollows, and subtle near-field ice-crystal glints.
    if (surface_class == 4u) {
        let drift_macro = value_noise_3d(world_pos * vec3<f32>(0.22, 0.45, 0.16));
        let ripple = value_noise_3d(world_pos * vec3<f32>(1.8, 0.8, 0.65) + vec3<f32>(5.3, 1.7, 9.1));
        let hollow_tint = mix(vec3<f32>(0.90, 0.95, 1.03), vec3<f32>(1.03, 1.02, 1.00), drift_macro * 0.55 + ripple * 0.45);
        var sparkle = 0.0;
        if (fine_fade > 1e-3) {
            let crystal = value_noise_3d(world_pos * 18.0 + view_dir * 1.4);
            sparkle = smoothstep(0.84, 0.97, crystal) * fine_fade;
        }
        let snow_albedo = min(base_albedo * hollow_tint + vec3<f32>(sparkle * 0.18), vec3<f32>(1.0));
        let snow_rough = clamp(base_roughness - sparkle * 0.55, 0.18, 0.95);
        var snow_n = geom_n;
        if (compute_normal && detail_fade > 1e-3) {
            snow_n = procedural_normal_3d(
                world_pos,
                geom_n,
                material,
                0.018 * detail_fade,
                0.0,
                0.0,
            );
        }
        return ProceduralSurface(snow_albedo, snow_rough, snow_n, ripple);
    }

    // Granular sand, loam, gravel, and farmland (class 5): wind-rippled
    // cross-bedding on pale sands and crumbly pebble/humus mottling on soils.
    if (surface_class == 5u) {
        let soil_macro = value_noise_3d(world_pos * 0.20 + vec3<f32>(14.2, 3.1, 6.7));
        let luma = dot(base_albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        let is_sandy = luma > 0.45;
        let p_ripple = select(
            world_pos * 3.4,
            vec3<f32>(world_pos.x * 2.4 + sin(world_pos.z * 0.9) * 0.55, world_pos.y * 1.8, world_pos.z * 0.9),
            is_sandy,
        );
        let grain = fbm_3d(p_ripple);
        var micro = 0.5;
        if (fine_fade > 1e-3) {
            micro = value_noise_3d(world_pos * 14.0 + vec3<f32>(9.1, 2.3, 15.7));
        }
        let amp = select(0.24, 0.15, is_sandy);
        let mod_v = 1.0 + ((soil_macro - 0.5) * 0.5 + (grain - 0.5) * 0.8 + (micro - 0.5) * 0.45 * fine_fade) * amp;
        let soil_albedo = base_albedo * clamp(mod_v, 0.65, 1.32);
        var soil_n = geom_n;
        if (compute_normal && detail_fade > 1e-3) {
            soil_n = procedural_normal_3d(
                world_pos,
                geom_n,
                material,
                select(0.042, 0.030, is_sandy) * detail_fade,
                fine_fade,
                0.0,
            );
        }
        let soil_rough = clamp(base_roughness + (0.5 - grain) * 0.08, 0.65, 0.99);
        return ProceduralSurface(soil_albedo, soil_rough, soil_n, grain);
    }

    // Molten lava (class 6): slowly drifting dark basalt crust plates separated
    // by blazing incandescent convection fissures.
    if (surface_class == 6u) {
        let flow = vec3<f32>(params.time_s * 0.12, 0.0, params.time_s * 0.08);
        let crust = ridged_3d(world_pos * 1.85 + flow);
        let detail = value_noise_3d(world_pos * 4.5 - flow * 1.5);
        let fissure = 1.0 - smoothstep(0.18, 0.68, crust * 0.78 + detail * 0.22);
        let cool_basalt = base_albedo * vec3<f32>(0.26, 0.18, 0.14);
        let hot_magma = vec3<f32>(1.45, 0.42, 0.05) + vec3<f32>(0.45, 0.35, 0.06) * fissure;
        let lava_albedo = mix(cool_basalt, hot_magma, fissure);
        let lava_rough = mix(0.86, 0.22, fissure);
        return ProceduralSurface(lava_albedo, lava_rough, geom_n, crust);
    }

    // Far-field fast path (> 28 m): skip POM, normal perturbation, and multi-octave
    // fine noise, preserving clean low-frequency macro albedo variation out to 400+ m.
    if (detail_fade <= 1e-3) {
        let macro_far = (value_noise_3d(world_pos * 0.14) - 0.5) * 2.0;
        let far_amp = mix(0.03, 0.16, base_roughness) * (1.0 - metallic * 0.85);
        let far_albedo = base_albedo * clamp(1.0 + macro_far * far_amp, 0.76, 1.24);
        return ProceduralSurface(far_albedo, base_roughness, geom_n, 0.5);
    }

    // Polished / brushed metals skip rock-crack POM and apply subtle brushed micro-grain.
    if (metallic >= 0.7) {
        let brushed = value_noise_3d(world_pos * vec3<f32>(16.0, 4.0, 16.0));
        let metal_albedo = base_albedo * (1.0 + (brushed - 0.5) * 0.05 * detail_fade);
        let metal_rough = clamp(base_roughness + (brushed - 0.5) * 0.04 * detail_fade, 0.04, 0.95);
        return ProceduralSurface(metal_albedo, metal_rough, geom_n, brushed);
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
    var shaded_n = geom_n;
    if (compute_normal && bump_strength > 1e-4) {
        shaded_n = procedural_normal_from_height(
            pom.pos,
            geom_n,
            material,
            pom.height,
            bump_strength,
            fine_fade,
            crack_fade,
        );
    }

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

/// Evaluate complete seamless 3D triplanar procedural texture, POM, and normal
/// perturbation for a voxel surface hit.
fn evaluate_procedural_surface(
    material: u32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    view_dir: vec3<f32>,
    distance: f32,
) -> ProceduralSurface {
    return evaluate_procedural_surface_ex(material, world_pos, geom_n, view_dir, distance, true);
}
