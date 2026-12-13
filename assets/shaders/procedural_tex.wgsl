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
