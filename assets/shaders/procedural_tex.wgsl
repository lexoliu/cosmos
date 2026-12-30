// Photorealistic procedural material textures, analytical micro-normal
// perturbation, domain-warped organic multi-scale grain, and parallax occlusion
// mapping (POM) across every solid block family.
//
// Combines continuous 3D world-space macro variation with high-frequency
// face-aligned analytical-derivative FBM (`value_noise_2d_grad` / `fbm_2d_grad`
// up to ~96 cycles/m with distance band-limiting) and domain-warped cellular
// structure where physically appropriate (rounded gravel pebbles, fractured ice,
// mineral ore clusters, riveted metal panels, refractory brickwork).
//
// Callers must include `common/material.wgsl` before this module.

struct ProceduralSurface {
    /// Procedurally modulated surface albedo.
    albedo: vec3<f32>,
    /// Procedurally modulated perceptual roughness.
    roughness: f32,
    /// Perturbed shading normal in world space (guaranteed upper-hemisphere).
    normal: vec3<f32>,
    /// Resolved surface height in `[0, 1]` (1 = ridge/grain crown, 0 = groove/crack).
    height: f32,
}

struct Voronoi2D {
    /// Euclidean distance to the nearest feature centre.
    f1: f32,
    /// Distance to the nearest Voronoi cell boundary (`f2 - f1`).
    edge: f32,
    /// Deterministic per-cell hash in `[0, 1)`.
    cell_id: f32,
    /// Vector from sample point to nearest feature centre (gives analytical dome slope).
    to_center: vec2<f32>,
    /// Spatial derivative of the distance difference, pointing into the cell.
    edge_grad: vec2<f32>,
}

struct FaceFrame {
    /// Continuous world-space 2D tangent coordinates (seamless across voxel boundaries).
    uv: vec2<f32>,
    /// Unit tangent axis matching `+uv.x`.
    t: vec3<f32>,
    /// Unit bitangent axis matching `+uv.y`.
    b: vec3<f32>,
    /// Constant plane index along the face normal so parallel terraces vary naturally.
    slice: f32,
}

/// Bit-mixed 2D integer lattice hash in `[0, 1)`.
fn proc_hash2_1(cell: vec2<i32>) -> f32 {
    var h = (u32(cell.x) * 0x9E3779B1u) ^ (u32(cell.y) * 0x85EBCA77u);
    h = (h ^ (h >> 16u)) * 0x45D9F3Bu;
    h = h ^ (h >> 16u);
    return f32(h & 0x00FFFFFFu) / 16777216.0;
}

/// Bit-mixed 2D integer lattice hash returning two independent `[0, 1)` lanes.
fn proc_hash2_2(cell: vec2<i32>) -> vec2<f32> {
    var h1 = (u32(cell.x) * 0x9E3779B1u) ^ (u32(cell.y) * 0x85EBCA77u);
    h1 = (h1 ^ (h1 >> 16u)) * 0x45D9F3Bu;
    h1 = h1 ^ (h1 >> 16u);
    var h2 = (u32(cell.x) * 0xC2B2AE3Du) ^ (u32(cell.y) * 0x27D4EB2Fu) ^ 0x165667B1u;
    h2 = (h2 ^ (h2 >> 16u)) * 0x45D9F3Bu;
    h2 = h2 ^ (h2 >> 16u);
    return vec2<f32>(
        f32(h1 & 0x00FFFFFFu) / 16777216.0,
        f32(h2 & 0x00FFFFFFu) / 16777216.0,
    );
}

/// Three-octave 3D fractal Brownian motion in `[0, 1]`.
fn fbm_3d(p: vec3<f32>) -> f32 {
    let o0 = value_noise_3d(p);
    let o1 = value_noise_3d(p * 2.03 + vec3<f32>(17.3, 31.7, 11.1));
    let o2 = value_noise_3d(p * 4.07 + vec3<f32>(43.1, 7.9, 29.3));
    return o0 * 0.55 + o1 * 0.30 + o2 * 0.15;
}

/// Ridged 3D cellular/crack field in `[0, 1]`.
fn ridged_3d(p: vec3<f32>) -> f32 {
    let v = abs(value_noise_3d(p) * 2.0 - 1.0) * 2.0;
    return smoothstep(0.0, 0.65, v);
}

/// C^2-continuous 2D value noise returning `vec3(value, d_value/du, d_value/dv)`
/// using 4 lattice hashes, giving exact analytical micro-normals for free.
fn value_noise_2d_grad(p: vec2<f32>) -> vec3<f32> {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);

    let a = proc_hash2_1(i + vec2<i32>(0, 0));
    let b = proc_hash2_1(i + vec2<i32>(1, 0));
    let c = proc_hash2_1(i + vec2<i32>(0, 1));
    let d = proc_hash2_1(i + vec2<i32>(1, 1));

    let k0 = a;
    let k1 = b - a;
    let k2 = c - a;
    let k3 = a - b - c + d;

    let val = k0 + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
    let grad = du * vec2<f32>(k1 + k3 * u.y, k2 + k3 * u.x);
    return vec3<f32>(val, grad.x, grad.y);
}

/// Rotated 2D matrix (37 degrees) to break axis-alignment across FBM octaves.
fn rot2_oct(p: vec2<f32>) -> vec2<f32> {
    // Keep one rounding order for the octave rotation. At planetary
    // coordinates a different contraction can shift a narrow crack.
    return fma(p.yy, vec2<f32>(-0.6018, 0.7986), p.xx * vec2<f32>(0.7986, 0.6018));
}

/// Inverse rotation to map octave gradients back into face `(u, v)` space.
fn rot2_oct_inv(g: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(g.x * 0.7986 + g.y * 0.6018, -g.x * 0.6018 + g.y * 0.7986);
}

/// Band-limited rotated 4-octave 2D FBM returning `vec3(height, dh/du, dh/dv)`.
/// Rotating each octave eliminates axis-aligned grid artifacts completely.
fn fbm_2d_grad(p: vec2<f32>, fine_w: f32, micro_w: f32) -> vec3<f32> {
    let n0 = value_noise_2d_grad(p);
    var v = n0.x * 0.46;
    var g = n0.yz * 0.46;

    let p1 = rot2_oct(p * 2.13) + vec2<f32>(17.3, 31.7);
    let n1 = value_noise_2d_grad(p1);
    v += n1.x * 0.27;
    g += rot2_oct_inv(n1.yz) * (0.27 * 1.45);

    if (fine_w > 1e-3) {
        let p2 = rot2_oct(p1 * 2.09) + vec2<f32>(43.1, 11.9);
        let n2 = value_noise_2d_grad(p2);
        let g2 = rot2_oct_inv(rot2_oct_inv(n2.yz));
        v += mix(0.5, n2.x, fine_w) * 0.17;
        g += g2 * (0.17 * fine_w * 2.0);

        if (micro_w > 1e-3) {
            let p3 = rot2_oct(p2 * 2.11) + vec2<f32>(71.7, 23.3);
            let n3 = value_noise_2d_grad(p3);
            let g3 = rot2_oct_inv(rot2_oct_inv(rot2_oct_inv(n3.yz)));
            v += mix(0.5, n3.x, micro_w) * 0.10;
            g += g3 * (0.10 * micro_w * 2.6);
        } else {
            v += 0.05;
        }
    } else {
        v += 0.135;
    }
    return vec3<f32>(clamp(v, 0.0, 1.0), g.x, g.y);
}

/// Organic ridged 2D crack/fissure field returning `vec3(ridge, dr/du, dr/dv)`.
/// Values near `0.0` are narrow irregular crevices; values near `1.0` are ridges.
fn ridged_2d_grad(p: vec2<f32>) -> vec3<f32> {
    let n = value_noise_2d_grad(p);
    let s = n.x * 2.0 - 1.0;
    let ridge = abs(s);
    let t = min(ridge / 0.72, 1.0);
    // Differentiate both the absolute-value fold and the cubic smoothstep.
    let slope = sign(s) * (12.0 / 0.72) * t * (1.0 - t);
    return vec3<f32>(t * t * (3.0 - 2.0 * t), n.yz * slope);
}

/// Fast single-pass 3x3 2D Voronoi returning `f1`, crevice `edge = f2 - f1`,
/// per-cell hash `cell_id`, and analytical dome vector `to_center`.
fn voronoi_2d(p: vec2<f32>) -> Voronoi2D {
    let base = vec2<i32>(floor(p));
    let f = fract(p);

    var d1 = 8.0;
    var d2 = 8.0;
    var best_vec = vec2<f32>(0.0, 0.0);
    var next_vec = best_vec;
    var best_id = 0.5;

    for (var dy = -1; dy <= 1; dy += 1) {
        for (var dx = -1; dx <= 1; dx += 1) {
            let cell = base + vec2<i32>(dx, dy);
            let rnd = proc_hash2_2(cell);
            let offset = vec2<f32>(f32(dx), f32(dy)) + (0.12 + rnd * 0.76) - f;
            let dist2 = dot(offset, offset);
            let closer = dist2 < d1;
            let next = dist2 < d2;
            d2 = select(d2, select(dist2, d1, closer), next);
            next_vec = select(next_vec, select(offset, best_vec, closer), next);
            d1 = min(d1, dist2);
            best_vec = select(best_vec, offset, closer);
            best_id = select(best_id, rnd.x, closer);
        }
    }

    let f1 = sqrt(d1);
    let f2 = sqrt(d2);
    let edge_grad = best_vec / max(f1, 1e-5) - next_vec / max(f2, 1e-5);
    return Voronoi2D(f1, max(f2 - f1, 0.0), best_id, best_vec, edge_grad);
}

/// Continuous world-space 2D face coordinates and matching orthonormal tangent
/// basis for any voxel face, free of per-voxel integer boundary seams.
fn face_frame(world_pos: vec3<f32>, geom_n: vec3<f32>) -> FaceFrame {
    let an = abs(geom_n);
    if (an.y >= an.x && an.y >= an.z) {
        return FaceFrame(
            world_pos.xz,
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
            floor(world_pos.y + 0.5),
        );
    }
    if (an.x >= an.z) {
        return FaceFrame(
            world_pos.zy,
            vec3<f32>(0.0, 0.0, 1.0),
            vec3<f32>(0.0, 1.0, 0.0),
            floor(world_pos.x + 0.5),
        );
    }
    return FaceFrame(
        world_pos.xy,
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        floor(world_pos.z + 0.5),
    );
}

/// Perturb `geom_n` along `(t, b)` from an analytical 2D height gradient `grad_uv`,
/// clamping extreme grazing slopes while keeping the result strictly upper-hemisphere.
fn apply_tangent_grad_normal(
    geom_n: vec3<f32>,
    t: vec3<f32>,
    b: vec3<f32>,
    grad_uv: vec2<f32>,
    strength: f32,
    max_slope: f32,
) -> vec3<f32> {
    if (strength <= 1e-4) {
        return geom_n;
    }
    var offset = (t * grad_uv.x + b * grad_uv.y) * strength;
    let slope_len = length(offset);
    if (slope_len > max_slope) {
        offset *= max_slope / slope_len;
    }
    let perturbed = normalize(geom_n - offset);
    return select(geom_n, perturbed, dot(perturbed, geom_n) > 0.12);
}

/// Smooth triplanar axis blend weights (exponent 4).
fn triplanar_weights(n: vec3<f32>) -> vec3<f32> {
    let a = pow(max(abs(n), vec3<f32>(1e-4)), vec3<f32>(4.0));
    return a / (a.x + a.y + a.z);
}

/// Seamless 3D triplanar height field in `[0, 1]` with octave band-limiting.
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

    let after_diff = curr_depth - curr_layer;
    let before_diff = prev_depth - max(curr_layer - step_depth, 0.0);
    let denom = after_diff - before_diff;
    let weight = select(0.0, clamp(after_diff / denom, 0.0, 1.0), abs(denom) > 1e-5);
    let final_pos = mix(curr_pos, prev_pos, weight);
    let final_height = procedural_height_3d_lod(final_pos, material, fine_w, crack_w);
    return PomResult(final_pos, final_height);
}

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
    const EPS: f32 = 0.020;
    let basis = procedural_tangent_basis(geom_n);
    let ht = procedural_height_3d_lod(pos + basis[0] * EPS, material, fine_w, crack_w);
    let hb = procedural_height_3d_lod(pos + basis[1] * EPS, material, fine_w, crack_w);
    let dt = (ht - center_h) / EPS;
    let db = (hb - center_h) / EPS;
    var offset = (basis[0] * dt + basis[1] * db) * bump_strength;
    let slope_len = length(offset);
    if (slope_len > 0.42) {
        offset *= 0.42 / slope_len;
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

// Birch sheds its papery outer bark in horizontal strips, interrupted by
// short, dark lenticels. The cut face shares the timber end-grain model.
fn birch_surface(color: vec3<f32>, rough: f32, p: vec3<f32>, n: vec3<f32>,
                 fine: f32, detail: f32) -> ProceduralSurface {
    let ff = face_frame(p, n);
    let plate = value_noise_2d_grad(ff.uv * vec2<f32>(2.0, 5.0) + ff.slice);
    let uv = vec2<f32>(ff.uv.x, ff.uv.y + plate.x * 0.03);
    let pores = value_noise_2d_grad(uv * vec2<f32>(7.0, 55.0));
    let peel = value_noise_2d_grad(uv * vec2<f32>(1.8, 17.0));
    let slit = smoothstep(0.72, 0.86, pores.x) * fine;
    let seam = smoothstep(0.79, 0.92, peel.x) * detail;
    let scar = max(slit, seam);
    let paper = color * mix(0.80, 1.10, plate.x);
    let albedo = mix(paper, vec3<f32>(0.064, 0.042, 0.029), scar);
    let grad = -peel.yz * vec2<f32>(0.22, 1.0) - pores.yz * vec2<f32>(0.14, 1.0) * fine;
    let normal = apply_tangent_grad_normal(n, ff.t, ff.b, grad, 0.09 * detail, 0.30);
    return ProceduralSurface(albedo, mix(rough, 0.96, scar), normal, 1.0 - scar);
}

// Water-storing ribs meet in a radial rosette at the growing tip. Stagger
// the areoles along the ridges and band-limit the spines to close views.
fn cactus_surface(color: vec3<f32>, rough: f32, p: vec3<f32>, n: vec3<f32>,
                  fine: f32, detail: f32) -> ProceduralSurface {
    let ff = face_frame(p, n);
    let bloom = value_noise_2d_grad(ff.uv * 3.0 + ff.slice);
    let wax = color * mix(0.83, 1.13, bloom.x);
    let across = fract(ff.uv.x) * 6.0 + bloom.x * 0.1;
    let row = ff.uv.y * 9.0 + proc_hash2_1(vec2<i32>(i32(floor(across)), i32(ff.slice)));
    let crown = abs(n.y) > 0.5;
    let r = fract(ff.uv) - 0.5;
    var phase = across * TAU_BRDF;
    if (crown) {
        phase = atan2(r.y, r.x) * 18.0;
    }
    let ridge = 0.5 + 0.5 * cos(phase);
    let spot = vec2<f32>(fract(across + 0.5) - 0.5, fract(row) - 0.5);
    let areole = select(1.0 - smoothstep(0.055, 0.14, length(spot)), 0.0, crown) * fine;
    let albedo = mix(wax * mix(0.55, 1.12, ridge), vec3<f32>(0.64, 0.52, 0.29), areole);
    let tangent = select(vec2<f32>(1.0, 0.0), vec2<f32>(-r.y, r.x) / max(length(r), 0.08), crown);
    let normal = apply_tangent_grad_normal(n, ff.t, ff.b, -sin(phase) * tangent,
        0.44 * detail, 0.48);
    return ProceduralSurface(albedo, mix(rough, 0.88, areole), normal, ridge);
}

/// Evaluate realistic 3D tree-trunk bark (vertical furrows, scaly plates, moss
/// flecks, fine bark fibers) on side faces and concentric growth rings on cut faces.
fn evaluate_wood_bark_surface(
    base_albedo: vec3<f32>,
    base_roughness: f32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    view_dir: vec3<f32>,
    distance: f32,
) -> ProceduralSurface {
    let n_dot_v = max(dot(geom_n, view_dir), 0.05);
    let footprint = 2.0 * pixel_radius_m(distance) / n_dot_v;
    let fine_fade = 1.0 - smoothstep(0.008, 0.024, footprint);
    let bark_fade = 1.0 - smoothstep(22.0, 64.0, distance);
    let pom_fade = 1.0 - smoothstep(8.0, 22.0, distance);

    // Cut end-grain face (+Y / -Y): concentric growth rings + radial medullary rays.
    if (abs(geom_n.y) >= 0.72) {
        let local_xz = fract(world_pos.xz) - vec2<f32>(0.5, 0.5);
        let radius = length(local_xz);
        let ring_warp = (fbm_3d(world_pos * 3.6 + vec3<f32>(4.1, 8.3, 1.7)) - 0.5) * 0.085;
        let r_w = max(radius + ring_warp, 0.0);
        // Finer earlywood and latewood bands sit over the broad growth rings.
        let ring_phase = r_w * 58.0;
        let ring_wave = 0.5 + 0.35 * sin(ring_phase)
            + 0.15 * sin(4.0 * ring_phase + ring_warp * 25.0) * fine_fade;
        let ring_dark = smoothstep(0.10, 0.76, ring_wave);
        let radial_ray = value_noise_2d_grad(vec2<f32>(
            atan2(local_xz.y, local_xz.x) * 8.0,
            r_w * 18.0,
        ));
        let heartwood = mix(
            vec3<f32>(0.82, 0.69, 0.52),
            vec3<f32>(1.26, 1.14, 0.94),
            smoothstep(0.12, 0.36, r_w),
        );
        let ring_col = base_albedo * heartwood * mix(0.64, 1.14, ring_dark) * mix(0.88, 1.10, radial_ray.x);
        let outer_bark_mask = smoothstep(0.41, 0.47, r_w);
        let bark_edge = base_albedo * vec3<f32>(0.40, 0.35, 0.31);
        let final_albedo = mix(ring_col, bark_edge, outer_bark_mask);
        var end_n = geom_n;
        if (bark_fade > 1e-3) {
            let ff = face_frame(world_pos, geom_n);
            let micro = fbm_2d_grad(ff.uv * 16.0, fine_fade, fine_fade);
            let ring_slope = cos(ring_phase) * local_xz / max(radius, 1e-4) * 0.45;
            end_n = apply_tangent_grad_normal(
                geom_n,
                ff.t,
                ff.b,
                micro.yz * 0.8 + ring_slope,
                0.045 * bark_fade,
                0.35,
            );
        }
        let end_rough = clamp(mix(base_roughness - 0.10, 0.97, outer_bark_mask), 0.35, 0.98);
        return ProceduralSurface(final_albedo, end_rough, end_n, mix(ring_dark, 0.2, outer_bark_mask));
    }

    // Wrap the growth coordinate across adjoining faces. Low-frequency
    // 3D warp separates parallel trunks without a seam per metre of height.
    let ff = face_frame(world_pos, geom_n);
    let u = world_pos.x + world_pos.z;
    let warp = value_noise_3d(world_pos * vec3<f32>(2.3, 1.2, 2.3));
    let uv = vec2<f32>(u + (warp - 0.5) * 0.095, world_pos.y);
    let grain = value_noise_2d_grad(uv * vec2<f32>(4.2, 2.7));
    var st = uv + vec2<f32>(grain.x * 0.038, grain.y * 0.012);
    // Narrow, staggered plates split along the grain. Displace the sample
    // into each fissure, limited by the 14 mm depth of the bark layer.
    // The underlying flutes run much farther along the trunk than individual
    // plates. Their wider cross section remains visible after cracks filter out.
    let fluting = value_noise_2d_grad(st * vec2<f32>(7.0, 0.90) + 3.7);
    let flute_weight = 1.0 - smoothstep(0.06, 0.14, footprint);
    let plate_scale = vec2<f32>(10.0, 2.3);
    let relief = 1.0 - smoothstep(0.010, 0.042, footprint);
    let groove = 0.18;
    var plate = voronoi_2d(st * plate_scale);
    if (pom_fade > 0.0 && plate.edge < groove) {
        let depth = 1.0 - smoothstep(0.0, groove, plate.edge);
        st -= vec2<f32>(dot(view_dir, ff.t), dot(view_dir, ff.b))
            * (depth * 0.014 * pom_fade / max(n_dot_v, 0.35));
        plate = voronoi_2d(st * plate_scale);
    }
    let segment = value_noise_2d_grad(st * vec2<f32>(7.4, 9.5) + 9.6);
    let secondary = value_noise_2d_grad(st * vec2<f32>(34.5, 5.1) + segment.x * 0.32);
    let fibres_w = 1.0 - smoothstep(0.003, 0.008, footprint);
    var fibres = vec3<f32>(0.5, 0.0, 0.0);
    if (fibres_w > 0.0) {
        fibres = value_noise_2d_grad(st * vec2<f32>(87.0, 13.0));
    }
    let bevel = clamp(plate.edge / groove, 0.0, 1.0);
    let cracks = mix(0.24, 1.0 - smoothstep(0.0, 1.0, bevel), relief) * (0.55 + 0.45 * segment.x);
    let flakes = (secondary.x - 0.5) * fine_fade;
    let threads = (fibres.x - 0.5) * fibres_w;
    let flute = (fluting.x - 0.5) * flute_weight;
    let h = clamp(0.72 + flute * 0.45 - cracks * 0.62 + flakes * 0.25 + threads * 0.12, 0.0, 1.0);
    // Differentiate the smooth bevel and convert from plate units to metres.
    let edge_slope = plate.edge_grad * plate_scale * (0.014 / groove)
        * (6.0 * bevel * (1.0 - bevel) * relief);
    let slope = edge_slope + fluting.yz * vec2<f32>(0.26, 0.034) * flute_weight
        + secondary.yz * vec2<f32>(0.22, 0.032) * fine_fade
        + fibres.yz * vec2<f32>(0.20, 0.044) * fibres_w
        + segment.yz * (0.064 * relief);
    let bark_n = apply_tangent_grad_normal(geom_n, ff.t, ff.b, slope, bark_fade, 0.62);
    let age = mix(grain.x, plate.cell_id, 0.50 * relief);
    let sapwood = base_albedo * vec3<f32>(0.86, 0.94, 1.01);
    let weathered = mix(sapwood, vec3<f32>(0.155, 0.136, 0.110), age * 0.66);
    let plates = weathered * (0.98 + 0.58 * flute + (segment.x - 0.5) * 0.36 * relief
                             + 0.46 * flakes + 0.58 * threads);
    let bark = mix(plates, base_albedo * vec3<f32>(0.24, 0.23, 0.22), cracks);
    let moss = smoothstep(0.70, 0.94, warp) * smoothstep(0.4, 0.9, grain.x);
    let color = mix(bark, vec3<f32>(0.087, 0.105, 0.042), moss * 0.6);
    let rough = clamp(base_roughness + 0.11 * cracks - 0.12 * threads, 0.60, 0.99);
    return ProceduralSurface(mix(base_albedo, color, bark_fade), rough, bark_n, h);
}

/// Shared photorealistic organic soil / dirt / clay / farmland / ash shader.
/// Uses domain-warped multi-scale fractal earth crumbs (3x -> 96x cycles/m),
/// organic humus moisture pockets, fine mineral grit speckles, and analytical
/// granular micro-normals — completely free of artificial polygon cells or dots.
fn evaluate_crumbly_soil(
    kind: u32,
    saturation: f32,
    base_albedo: vec3<f32>,
    base_roughness: f32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    micro_fade: f32,
    fine_fade: f32,
    detail_fade: f32,
) -> ProceduralSurface {
    let ff = face_frame(world_pos, geom_n);
    let slice_off = vec2<f32>(ff.slice * 7.3, ff.slice * 13.1);
    let macro_3d = value_noise_3d(world_pos * 0.32 + vec3<f32>(14.2, 3.1, 6.7));
    // The aggregate layer is about 15 cm across. Keep the warp smaller
    // than a clod so the fine grains never stretch into stone-like veins.
    let warp_a = value_noise_2d_grad(ff.uv * 2.6 + slice_off);
    let uv_earth = ff.uv + warp_a.yz * 0.012;
    let lumps = fbm_2d_grad(uv_earth * 6.5 + vec2<f32>(11.4, 3.7) + slice_off, fine_fade, micro_fade);
    let grit = fbm_2d_grad(ff.uv * 18.0 + vec2<f32>(29.1, 17.3) + slice_off * 0.5, fine_fade, micro_fade);
    // Filter the centimetre-scale pores before they become subpixel.
    var pores = vec3<f32>(0.5, 0.0, 0.0);
    if (micro_fade > 1e-3) {
        pores = value_noise_2d_grad(rot2_oct(ff.uv * 62.0) + vec2<f32>(37.2, 9.8));
    }

    // Organic matter collects between the larger clods. Silica chips
    // stand proud of the soil and have a lower local roughness.
    let aggregate = mix(lumps.x, grit.x, 0.35 * fine_fade);
    let humus = (1.0 - smoothstep(0.25, 0.53, aggregate)) * detail_fade;
    let grain = (grit.x - 0.5) * fine_fade + (pores.x - 0.5) * micro_fade;
    let fleck = smoothstep(0.47, 0.66, grain);
    let compact = mix(vec3<f32>(1.18, 1.12, 0.99), vec3<f32>(0.44, 0.34, 0.27), humus);
    let variation = mix(0.78, 1.22, macro_3d) * (1.0 + (aggregate - 0.5) * 0.55 + grain * 0.64);
    var soil_albedo = mix(base_albedo * compact * variation, vec3<f32>(0.58, 0.52, 0.43), fleck);
    let height = clamp(aggregate + grain * 0.18 - humus * 0.10, 0.0, 1.0);
    var grad_uv = lumps.yz * (1.65 * detail_fade) + grit.yz * (1.85 * fine_fade)
        + rot2_oct_inv(pores.yz) * (1.25 * micro_fade);
    var soil_rough = clamp(base_roughness + humus * 0.04 - fleck * 0.22 - grain * 0.10, 0.58, 0.99);

    if (kind == TILLED_SOIL && geom_n.y >= 0.5) {
        // Tilled farmland: deep parallel plow furrows with moist dark troughs.
        let furrow_phase = ff.uv.x * 18.85 + (warp_a.x - 0.5) * 0.75;
        let furrow = 0.5 + 0.5 * sin(furrow_phase);
        soil_albedo *= mix(0.56, 1.22, smoothstep(0.10, 0.90, furrow));
        soil_rough = clamp(mix(0.46, 0.96, furrow), 0.42, 0.99);
        grad_uv.x += cos(furrow_phase) * 2.1 * detail_fade;
    } else if (kind == CLAY) {
        // Swelling closes shrinkage cracks as clay saturates. Fine silt
        // laminae remain visible on a bank cut across the bedding plane.
        let crumb_crack = ridged_2d_grad(uv_earth * 11.5 + vec2<f32>(5.3, 19.7) + slice_off);
        let open = (1.0 - smoothstep(0.04, 0.22, crumb_crack.x)) * (1.0 - saturation) * detail_fade;
        let lamina = value_noise_3d(world_pos * vec3<f32>(0.65, 14.0, 0.65) + (macro_3d - 0.5));
        let deposit = (lamina - 0.5) * fine_fade + (grit.x - 0.5) * micro_fade;
        let tone = mix(1.10, 1.0, saturation) - 0.54 * open + 0.16 * deposit;
        soil_albedo = base_albedo * tone * mix(0.84, 1.16, lumps.x) * mix(0.88, 1.12, macro_3d);
        soil_rough = 0.68 + 0.26 * open;
        grad_uv = lumps.yz * (0.45 * detail_fade)
            + mix(crumb_crack.yz * 0.85, grit.yz * 0.32, saturation) * fine_fade;
    } else if (kind == ASH) {
        // Powdery charcoal & soft wood-ash micro-speckles.
        let speck = smoothstep(0.62, 0.88, grit.x * 0.6 + pores.x * 0.4);
        soil_albedo = base_albedo * mix(0.58, 1.52, speck) * mix(0.82, 1.14, lumps.x);
        grad_uv *= 0.60;
    }

    var soil_n = geom_n;
    if (detail_fade > 1e-3) {
        soil_n = apply_tangent_grad_normal(
            geom_n,
            ff.t,
            ff.b,
            grad_uv,
            0.125 * detail_fade,
            0.46,
        );
    }
    return ProceduralSurface(soil_albedo, soil_rough, soil_n, height);
}

/// The turf skirt hangs down the sides. Only soil is visible from below.
fn evaluate_grass_turf_surface(
    base_albedo: vec3<f32>,
    base_roughness: f32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    micro_fade: f32,
    fine_fade: f32,
    detail_fade: f32,
    bend: vec2<f32>,
) -> ProceduralSurface {
    let local_y = select(fract(world_pos.y), 0.0, geom_n.y < -0.5);
    if (geom_n.y < 0.5 && local_y < 0.48) {
        // Even the longest skirt and its contact shadow end above mid-height.
        return evaluate_crumbly_soil(5u, 0.0, rooted_soil(local_y), 0.97, world_pos, geom_n,
            micro_fade, fine_fade, detail_fade);
    }
    let ff = face_frame(world_pos, geom_n);
    let meadow_macro = value_noise_3d(world_pos * 0.16 + vec3<f32>(3.7, 1.1, 8.3));
    let h = blade_height(world_pos.y);
    if (geom_n.y > 0.5 && h > 0.0) {
        let tip = smoothstep(0.0, MEADOW_HEIGHT, h);
        let fibre = value_noise_2d_grad((ff.uv - bend * meadow_flex(h)) * 32.0);
        let green = base_albedo * mix(vec3<f32>(0.32, 0.42, 0.26), vec3<f32>(1.68, 1.57, 0.91), tip);
        let gold = smoothstep(0.63, 0.94, meadow_macro) * smoothstep(0.25, 0.82, fibre.x);
        let color = mix(green, params.turf.rgb, gold) * (0.76 + 0.52 * fibre.x);
        let normal = apply_tangent_grad_normal(geom_n, ff.t, ff.b, fibre.yz, 0.52, 0.85);
        return ProceduralSurface(color, mix(0.89, 0.58, tip), normal, tip);
    }
    let patch_var = fbm_2d_grad(ff.uv * 2.4 + vec2<f32>(11.2, 19.8), fine_fade, 0.0);

    // A finer ground mat remains between the upright clumps.
    // The root field is stationary. Only the finer blade layers bend, up to
    // a tenth of the crown displacement for short meadow grasses.
    let blade_uv = ff.uv - bend * (0.10 * patch_var.x * fine_fade);
    let uv_w = blade_uv + patch_var.yz * 0.06;
    let blade_a = fbm_2d_grad(vec2<f32>(uv_w.x * 34.0, uv_w.y * 11.0) + vec2<f32>(3.1, 7.7), fine_fade, micro_fade);
    let uv_r1 = vec2<f32>(uv_w.x * 0.50 - uv_w.y * 0.866, uv_w.x * 0.866 + uv_w.y * 0.50);
    let blade_b = fbm_2d_grad(vec2<f32>(uv_r1.x * 38.0, uv_r1.y * 12.0) + vec2<f32>(19.4, 5.2), fine_fade, micro_fade);
    var micro_tuft = vec3<f32>(0.5, 0.0, 0.0);
    if (micro_fade > 1e-3) {
        micro_tuft = value_noise_2d_grad(rot2_oct(blade_uv * 62.0) + vec2<f32>(41.3, 13.7));
    }

    let blade_h = clamp(blade_a.x * 0.44 + blade_b.x * 0.40 + micro_tuft.x * 0.16, 0.0, 1.0);
    // Natural botanical chlorophyll palette: deep shaded under-turf -> lush meadow green -> sunlit blade tips.
    let deep_root = base_albedo * vec3<f32>(0.34, 0.50, 0.28);
    let mid_turf = base_albedo * mix(
        vec3<f32>(0.76, 0.96, 0.66),
        vec3<f32>(1.18, 1.06, 0.64),
        meadow_macro * 0.55 + patch_var.x * 0.45,
    );
    let bright_tip = base_albedo * vec3<f32>(1.44, 1.38, 0.70);

    var turf_albedo = mix(deep_root, mid_turf, smoothstep(0.14, 0.54, blade_h));
    turf_albedo = mix(turf_albedo, bright_tip, smoothstep(0.62, 0.88, blade_h) * (0.45 + 0.55 * fine_fade));
    // Subtle organic dry golden grass stalks & tiny soil glimpses in sparse patches.
    let dry_straw = smoothstep(0.74, 0.90, patch_var.x) * smoothstep(0.60, 0.82, blade_a.x) * fine_fade;
    turf_albedo = mix(turf_albedo, vec3<f32>(0.46, 0.42, 0.18), dry_straw * 0.45);
    let sparse_soil = (1.0 - smoothstep(0.14, 0.34, patch_var.x)) * (1.0 - smoothstep(0.18, 0.42, blade_h)) * fine_fade;
    turf_albedo = mix(turf_albedo, vec3<f32>(0.24, 0.16, 0.10), sparse_soil * 0.55);

    let turf_rough = clamp(base_roughness + (0.5 - blade_h) * 0.16, 0.64, 0.98);
    let grad_b = vec2<f32>(
        blade_b.y * 0.50 + blade_b.z * 0.866,
        -blade_b.y * 0.866 + blade_b.z * 0.50,
    );
    let blade_grad = blade_a.yz * 1.35 + grad_b * 1.25 + rot2_oct_inv(micro_tuft.yz) * (0.95 * micro_fade) + patch_var.yz * 0.5;

    if (geom_n.y >= 0.5) {
        var top_n = geom_n;
        if (detail_fade > 1e-3) {
            top_n = apply_tangent_grad_normal(
                geom_n,
                ff.t,
                ff.b,
                blade_grad,
                0.105 * detail_fade,
                0.44,
            );
        }
        // Deeper layers see less sky through the clumps overhead.
        let shade = mix(0.48, 0.86, patch_var.x);
        return ProceduralSurface(turf_albedo * shade, turf_rough, top_n, blade_h);
    }

    // Side faces: photorealistic organic topsoil underneath a shaggy overhanging
    // grass turf lip with vertical hanging blade fibers and real contact shadow.
    let dirt_surf = evaluate_crumbly_soil(
        5u, 0.0,
        rooted_soil(local_y),
        0.97,
        world_pos,
        geom_n,
        micro_fade,
        fine_fade,
        detail_fade,
    );

    let wrap_u = world_pos.x + world_pos.z;
    let row_seed = floor(world_pos.y);
    let lip_wave = value_noise_2d_grad(vec2<f32>(wrap_u * 3.0, row_seed * 5.7)).x;
    let lip_tufts = value_noise_2d_grad(vec2<f32>(wrap_u * 12.5, row_seed * 13.1)).x;
    let lip_blades = value_noise_2d_grad(vec2<f32>(wrap_u * 34.0, row_seed * 23.3)).x;
    // Longer bunches expose a ragged mat of finer roots at the lip.
    let lip_edge = 0.80
        + (lip_wave - 0.5) * 0.14
        + (lip_tufts - 0.5) * 0.13
        + (lip_blades - 0.5) * 0.11 * fine_fade;

    // Crisp overhanging turf edge (~2.4cm ragged blade fringe).
    let turf_mask = smoothstep(lip_edge - 0.014, lip_edge + 0.010, local_y);
    // Dark overhang contact shadow cast by the turf skirt onto the soil directly below.
    let under_lip = clamp((lip_edge - local_y) / 0.12, 0.0, 1.0);
    let overhang_ao = mix(0.58, 1.0, smoothstep(0.0, 1.0, under_lip));
    // Vertical hanging grass-blade strands along the overhang skirt.
    let hang_blades = fbm_2d_grad(vec2<f32>(wrap_u * 36.0, local_y * 6.5), fine_fade, micro_fade);
    let green = smoothstep(lip_edge, 1.0, local_y);
    let roots = (1.0 - green) * smoothstep(0.46, 0.72, hang_blades.x) * fine_fade;
    let skirt_shade = mix(0.42, 1.44, hang_blades.x) * mix(0.58, 1.04, green);
    let skirt_albedo = mix(mid_turf, ROOT_SOIL, roots) * skirt_shade;

    let side_albedo = mix(dirt_surf.albedo * overhang_ao, skirt_albedo, turf_mask);
    let side_rough = mix(dirt_surf.roughness, turf_rough, turf_mask);
    var side_n = dirt_surf.normal;
    if (detail_fade > 1e-3 && turf_mask > 0.02) {
        let lip_rim = exp(-pow((local_y - lip_edge) / 0.026, 2.0)) * 2.4;
        let skirt_grad = vec2<f32>(hang_blades.y * 1.6, hang_blades.z * 0.45 + lip_rim);
        let skirt_n = apply_tangent_grad_normal(
            geom_n,
            ff.t,
            ff.b,
            skirt_grad,
            0.095 * detail_fade,
            0.44,
        );
        side_n = normalize(mix(dirt_surf.normal, skirt_n, turf_mask));
    }
    return ProceduralSurface(side_albedo, side_rough, side_n, mix(dirt_surf.height, blade_h, turf_mask));
}

/// Evaluate stratified sedimentary rock / stone (and angular fractured coal).
/// Uses domain-warped geological bedding, organic hairline fissures (no polygon
/// grid!), fine granite salt-and-pepper mineral speckles, and POM relief.
fn evaluate_rock_stone_surface(
    material: u32,
    base_albedo: vec3<f32>,
    base_roughness: f32,
    metallic: f32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    view_dir: vec3<f32>,
    micro_fade: f32,
    fine_fade: f32,
    detail_fade: f32,
    pom_fade: f32,
) -> ProceduralSurface {
    let surface_relief = smoothstep(0.15, 0.85, base_roughness) * (1.0 - metallic * 0.75);
    let height_scale = 0.055 * surface_relief * pom_fade;
    let pom = parallax_occlusion_3d(
        world_pos,
        geom_n,
        view_dir,
        material,
        height_scale,
        fine_fade,
        detail_fade,
    );

    let ff = face_frame(pom.pos, geom_n);
    let mat_seed = vec2<f32>(f32(material & 15u) * 13.7, f32((material >> 4u) & 15u) * 23.1);

    // Strong organic geological domain warp breaks any geometric regularity.
    let warp_a = fbm_2d_grad(ff.uv * 1.9 + mat_seed, fine_fade, 0.0);
    let uv_rock = ff.uv + warp_a.yz * 0.22;

    // Two rotated organic rock fissure networks (razor-thin hairline geological fractures).
    let fissure_a = ridged_2d_grad(uv_rock * 4.4 + mat_seed);
    let fissure_b = ridged_2d_grad(rot2_oct(uv_rock * 7.8) + mat_seed + vec2<f32>(19.3, 7.1));
    let crack_mask = smoothstep(0.02, 0.16, min(fissure_a.x, fissure_b.x * 1.15));

    // Continuous 3D sedimentary horizontal bedding strata + mineral mottling (mean = 1.0).
    let strata = fbm_3d(vec3<f32>(pom.pos.x * 0.9, pom.pos.y * 4.8, pom.pos.z * 0.9) + vec3<f32>(warp_a.x * 1.6));
    let strata_mod = mix(1.0, mix(0.88, 1.12, strata), surface_relief);

    // Fine granite crystalline salt-and-pepper mineral grain (14x..88x, mean = 0.5).
    let grain = fbm_2d_grad(ff.uv * 14.0 + mat_seed * 0.5, fine_fade, micro_fade);
    var micro_crystal = vec3<f32>(0.5, 0.0, 0.0);
    if (micro_fade > 1e-3) {
        micro_crystal = value_noise_2d_grad(rot2_oct(ff.uv * 48.0) + mat_seed * 2.1);
    }

    let macro_3d = value_noise_3d(pom.pos * 0.35 + vec3<f32>(5.1, 11.7, 3.3));
    // Mean-preserving hairline fracture darkening (~88% rock @ 1.05, ~12% fracture @ 0.64 -> mean ~1.00).
    let crack_ao = mix(1.0, mix(0.64, 1.05, crack_mask), surface_relief * detail_fade);
    let grain_amp = mix(0.06, 0.38, surface_relief);
    let grain_mod = 1.0 + (grain.x - 0.5) * grain_amp * (0.65 * detail_fade + 0.35 * fine_fade)
        + (micro_crystal.x - 0.5) * (0.22 * surface_relief * micro_fade);
    let cavity_ao = mix(1.0, mix(0.93, 1.07, pom.height), surface_relief * detail_fade);

    // Subtle warm/cool mineral variation centered at exact neutral `(1, 1, 1)`.
    let mineral_tint = mix(
        vec3<f32>(1.0),
        mix(vec3<f32>(0.94, 0.96, 1.00), vec3<f32>(1.06, 1.04, 1.00), warp_a.x),
        surface_relief * detail_fade,
    );
    var rock_albedo = base_albedo
        * mineral_tint
        * strata_mod
        * crack_ao
        * grain_mod
        * mix(1.0, mix(0.92, 1.08, macro_3d), surface_relief)
        * cavity_ao;
    var rock_rough = clamp(base_roughness + (1.0 - crack_mask) * 0.08 - (grain.x - 0.5) * 0.12, 0.04, 0.99);

    var grad_uv = fissure_a.yz * (0.85 * detail_fade)
        + rot2_oct_inv(fissure_b.yz) * (0.65 * fine_fade)
        + grain.yz * (1.35 * fine_fade)
        + rot2_oct_inv(micro_crystal.yz) * (0.85 * micro_fade);

    if (material_surface_class(material) == COAL) {
        // Anthracite coal: glossy angular conchoidal cleavage planes with sharp edges.
        let blocks = voronoi_2d(uv_rock * 5.8 + mat_seed);
        let facet = smoothstep(0.03, 0.18, blocks.edge);
        rock_albedo = base_albedo * mix(0.45, 1.55, blocks.cell_id * 0.55 + grain.x * 0.45) * mix(0.38, 1.12, facet);
        rock_rough = clamp(mix(0.88, 0.26, facet * (0.45 + 0.55 * blocks.cell_id)), 0.20, 0.95);
        let cell_tilt = (proc_hash2_2(vec2<i32>(floor(uv_rock * 5.8))) - vec2<f32>(0.5)) * 2.4;
        grad_uv = cell_tilt * facet * detail_fade + grain.yz * (0.85 * fine_fade);
    } else if (micro_fade > 1e-3) {
        // Subtle mica / quartz crystal glints in granite & stone.
        let glint = smoothstep(0.84, 0.96, micro_crystal.x) * micro_fade;
        rock_albedo *= 1.0 + glint * 0.28;
        rock_rough = clamp(rock_rough - glint * 0.30, 0.12, 0.99);
    }

    var shaded_n = geom_n;
    if (detail_fade > 1e-3) {
        shaded_n = apply_tangent_grad_normal(
            geom_n,
            ff.t,
            ff.b,
            grad_uv,
            0.105 * surface_relief * detail_fade,
            0.44,
        );
    }
    let h = clamp(pom.height * 0.40 + crack_mask * 0.30 + grain.x * 0.30, 0.0, 1.0);
    return ProceduralSurface(rock_albedo, rock_rough, shaded_n, h);
}

// Return normalized relief and its two slopes in metres per metre.
// Integrate out the harmonic first at grazing angles and in the distance.
fn sediment_crest(uv: vec2<f32>, k: vec2<f32>, warp: vec3<f32>, footprint: f32,
                  harmonic: f32, lag: f32, height_m: f32) -> vec3<f32> {
    let phase = dot(uv, k) + warp.x;
    let grad = k + warp.yz;
    let span = footprint * length(grad);
    let first = 1.0 - smoothstep(0.5 * BRDF_PI, BRDF_PI, span);
    let second = harmonic * (1.0 - smoothstep(0.25 * BRDF_PI, 0.5 * BRDF_PI, span));
    let value = first * sin(phase) + second * sin(2.0 * phase - lag);
    let slope = first * cos(phase) + 2.0 * second * cos(2.0 * phase - lag);
    return vec3<f32>(value * 0.5, grad * (height_m * slope));
}

/// Evaluate air- and water-deposited silica sand (`surface_class == 7`).
fn evaluate_sand_ripple_surface(
    base_albedo: vec3<f32>,
    base_roughness: f32,
    saturation: f32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    view_dir: vec3<f32>,
    footprint: f32,
    micro_fade: f32,
    fine_fade: f32,
    detail_fade: f32,
) -> ProceduralSurface {
    let ff = face_frame(world_pos, geom_n);
    let macro_3d = value_noise_3d(world_pos * 0.18 + vec3<f32>(8.3, 2.1, 14.7));
    var relief = 0.5;
    var slope = vec2<f32>(0.0);
    var sorting = 0.34;
    if (geom_n.y > 0.5) {
        // Anchor bedforms to the sediment, not the instantaneous wind.
        // Local variations in deposition bend the crest over metre scales.
        let local = value_noise_2d_grad(ff.uv * 1.5 + vec2<f32>(3.1, 7.9));
        let drift = value_noise_2d_grad(rot2_oct(ff.uv * 0.45) + vec2<f32>(8.6, 4.7));
        let warp = vec3<f32>(local.x - 0.5, local.yz * 1.5) * 2.6
            + vec3<f32>(drift.x - 0.5, rot2_oct_inv(drift.yz) * 0.45) * 6.0;
        // The damp beach retains a mixture of both deposits. Blend their
        // heights rather than their phase to keep crests fixed across a tide.
        var bed = vec3<f32>(0.0);
        if (saturation < 1.0) {
            // Asymmetric lee faces, 31 cm spacing and 4 mm amplitude.
            bed = sediment_crest(ff.uv, vec2<f32>(19.55, 5.95), warp, footprint,
                                  0.24, 0.6, 0.004);
        }
        if (saturation > 0.0) {
            // Oscillating flow produces more symmetric ridges. Interference
            // between two trains (18 and 14 cm) splits and rejoins crests.
            let wash = sediment_crest(ff.uv, vec2<f32>(30.23, -17.45), warp, footprint,
                                      0.14, 0.5 * BRDF_PI, 0.004);
            let backwash = sediment_crest(ff.uv, vec2<f32>(43.35, -11.62), -warp, footprint,
                                          0.14, 0.5 * BRDF_PI, 0.003);
            bed = mix(bed, mix(wash, backwash, 0.38), saturation);
        }
        // A wet crest is defined mostly by grazing light. Limit colour
        // contrast to the subtle sorting of lighter and heavier grains.
        sorting = mix(0.20, 0.06, saturation);
        relief += bed.x;
        slope = bed.yz;
    } else if (abs(geom_n.y) < 0.5) {
        // Exposed banks cut across sediment beds. The deposits continue in
        // height around corners instead of wrapping the dune down the wall.
        let strata = value_noise_2d_grad(vec2<f32>(world_pos.x + world_pos.z, world_pos.y * 9.0)
                                        + (macro_3d - 0.5) * 1.6);
        let visible = 1.0 - smoothstep(0.03, 0.09, footprint);
        relief += (strata.x - 0.5) * 0.55 * visible;
        slope = strata.yz * vec2<f32>(0.005, 0.045) * visible;
    }

    // Fine individual silica grains (26x..88x) + quartz micro-glints.
    let grains = fbm_2d_grad(ff.uv * 26.0 + vec2<f32>(ff.slice * 4.3, 1.9), fine_fade, micro_fade);
    var sparkle = 0.0;
    if (micro_fade > 1e-3) {
        let glint_n = value_noise_2d_grad(rot2_oct(ff.uv * 62.0) + view_dir.xz * 2.4).x;
        sparkle = smoothstep(0.84, 0.96, glint_n) * micro_fade;
    }

    let shade = (1.0 + sorting * (relief - 0.5)) * mix(0.88, 1.12, macro_3d)
        * (1.0 + (grains.x - 0.5) * 0.28 * fine_fade);
    let sand_albedo = min(base_albedo * shade + vec3<f32>(sparkle * 0.20), vec3<f32>(1.0));
    let sand_rough = clamp(base_roughness - sparkle * 0.58 + (0.5 - relief) * 0.06, 0.18, 0.99);

    var sand_n = geom_n;
    if (detail_fade > 1e-3) {
        let grad_uv = slope + grains.yz * (0.0935 * fine_fade);
        sand_n = apply_tangent_grad_normal(geom_n, ff.t, ff.b, grad_uv, detail_fade, 0.38);
    }
    return ProceduralSurface(sand_albedo, sand_rough, sand_n, clamp(relief * 0.7 + grains.x * 0.3, 0.0, 1.0));
}

/// Evaluate densely packed rounded river cobbles & gravel aggregate (`surface_class == 8`).
/// Heavily domain-warped rounded pebbles embedded in dark sandy matrix.
fn evaluate_gravel_cobble_surface(
    base_albedo: vec3<f32>,
    base_roughness: f32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    micro_fade: f32,
    fine_fade: f32,
    detail_fade: f32,
) -> ProceduralSurface {
    let ff = face_frame(world_pos, geom_n);
    let warp = fbm_2d_grad(ff.uv * 6.5 + vec2<f32>(ff.slice * 3.1, 7.7), fine_fade, 0.0);
    let uv_w = ff.uv + warp.yz * 0.075;

    let cobble = voronoi_2d(uv_w * 10.5 + vec2<f32>(ff.slice * 6.1, 2.9));
    let sub_pebble = voronoi_2d(rot2_oct(uv_w * 20.0) + vec2<f32>(19.7, ff.slice * 9.3));
    let grit = fbm_2d_grad(ff.uv * 24.0 + vec2<f32>(5.3, 13.7), fine_fade, micro_fade);

    // Rounded pebble silhouette (f1-based smooth pebbles sitting in gritty interstitial sand).
    let pebble_shape = 1.0 - smoothstep(0.32, 0.56, cobble.f1);
    let sub_shape = 1.0 - smoothstep(0.28, 0.52, sub_pebble.f1);

    let id = cobble.cell_id;
    let stone_a = vec3<f32>(0.64, 0.62, 0.60);
    let stone_b = vec3<f32>(1.18, 1.12, 1.02);
    let stone_c = vec3<f32>(0.80, 0.86, 0.94);
    let stone_tint = select(
        mix(stone_a, stone_b, id * 2.0),
        mix(stone_b, stone_c, (id - 0.5) * 2.0),
        id > 0.5,
    );
    let sub_tint = mix(vec3<f32>(0.72, 0.70, 0.68), vec3<f32>(1.15, 1.08, 0.98), sub_pebble.cell_id);

    let matrix_col = base_albedo * vec3<f32>(0.48, 0.46, 0.44) * mix(0.80, 1.18, grit.x);
    var gravel_albedo = mix(matrix_col, base_albedo * sub_tint * mix(0.86, 1.10, grit.x), sub_shape * 0.75 * fine_fade);
    gravel_albedo = mix(gravel_albedo, base_albedo * stone_tint * mix(0.86, 1.14, grit.x), pebble_shape * detail_fade);
    let gravel_rough = clamp(base_roughness - pebble_shape * 0.16 + (1.0 - pebble_shape) * 0.08, 0.52, 0.99);

    var gravel_n = geom_n;
    if (detail_fade > 1e-3) {
        let grad_uv = cobble.to_center * (2.3 * pebble_shape * detail_fade)
            + rot2_oct_inv(sub_pebble.to_center) * (1.2 * sub_shape * fine_fade)
            + grit.yz * (1.05 * fine_fade);
        gravel_n = apply_tangent_grad_normal(geom_n, ff.t, ff.b, grad_uv, 0.12 * detail_fade, 0.46);
    }
    return ProceduralSurface(gravel_albedo, gravel_rough, gravel_n, clamp(pebble_shape * 0.65 + sub_shape * 0.25 + grit.x * 0.10, 0.0, 1.0));
}

/// Evaluate crystalline metallic ore veins embedded in fractured host stone (`surface_class == 9`).
fn evaluate_ore_vein_surface(
    material: u32,
    base_albedo: vec3<f32>,
    base_roughness: f32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    view_dir: vec3<f32>,
    micro_fade: f32,
    fine_fade: f32,
    detail_fade: f32,
    pom_fade: f32,
) -> ProceduralSurface {
    let host_stone = evaluate_rock_stone_surface(
        material,
        vec3<f32>(0.42, 0.42, 0.44),
        0.94,
        0.0,
        world_pos,
        geom_n,
        view_dir,
        micro_fade,
        fine_fade,
        detail_fade,
        pom_fade,
    );

    let ff = face_frame(world_pos, geom_n);
    let warp = fbm_2d_grad(ff.uv * 3.2 + vec2<f32>(f32(material) * 3.1, 7.7), fine_fade, 0.0);
    // Irregular crystalline mineral pockets & meandering ore veins (never neat polygons).
    let vein_field = fbm_2d_grad((ff.uv + warp.yz * 0.16) * 5.2 + vec2<f32>(ff.slice * 4.7, f32(material) * 5.3), fine_fade, micro_fade);
    let vein_ridge = 1.0 - ridged_2d_grad((ff.uv + warp.yz * 0.18) * 4.8 + vec2<f32>(11.3, f32(material) * 2.9)).x;
    let vein_mask = smoothstep(0.60, 0.78, vein_field.x * 0.60 + vein_ridge * 0.40);
    let crystal = fbm_2d_grad(ff.uv * 24.0 + vec2<f32>(9.3, 14.1), fine_fade, micro_fade);

    // Copper ore has greenish patina (`g > r`); iron ore is warm hematite rust + metallic luster.
    let is_copper = base_albedo.g > base_albedo.r;
    let ore_core = select(
        mix(vec3<f32>(0.54, 0.25, 0.13), vec3<f32>(0.88, 0.58, 0.34), crystal.x),
        mix(vec3<f32>(0.22, 0.62, 0.46), vec3<f32>(0.96, 0.58, 0.34), smoothstep(0.42, 0.80, crystal.x)),
        is_copper,
    );
    let vein_blend = vein_mask * (0.72 + 0.28 * detail_fade);
    let final_albedo = mix(host_stone.albedo, ore_core * mix(0.84, 1.32, crystal.x), vein_blend);
    let final_rough = clamp(mix(host_stone.roughness, mix(0.40, 0.18, crystal.x), vein_blend), 0.14, 0.98);

    var final_n = host_stone.normal;
    if (vein_blend > 0.05 && detail_fade > 1e-3) {
        let crystal_n = apply_tangent_grad_normal(
            geom_n,
            ff.t,
            ff.b,
            vein_field.yz * 1.6 + crystal.yz * 1.5,
            0.11 * detail_fade,
            0.44,
        );
        final_n = normalize(mix(host_stone.normal, crystal_n, vein_blend));
    }
    return ProceduralSurface(final_albedo, final_rough, final_n, mix(host_stone.height, 0.85, vein_blend));
}

/// Evaluate glacial fractured ice & chamfered architectural glass (`surface_class == 10`).
fn evaluate_crystal_ice_surface(
    base_albedo: vec3<f32>,
    base_roughness: f32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    opacity: f32,
    micro_fade: f32,
    fine_fade: f32,
    detail_fade: f32,
) -> ProceduralSurface {
    let ff = face_frame(world_pos, geom_n);
    let local_uv = fract(ff.uv);

    if (opacity < 0.30) {
        let edge_d = min(min(local_uv.x, 1.0 - local_uv.x), min(local_uv.y, 1.0 - local_uv.y));
        let frame_bevel = 1.0 - smoothstep(0.015, 0.045, edge_d);
        let ripple = value_noise_2d_grad(ff.uv * 4.5);
        let glass_albedo = mix(base_albedo, base_albedo * vec3<f32>(0.86, 0.94, 0.96), frame_bevel * 0.45 * detail_fade);
        let glass_rough = clamp(base_roughness + frame_bevel * 0.10, 0.02, 0.25);
        var glass_n = geom_n;
        if (detail_fade > 1e-3) {
            let bevel_dir = vec2<f32>(
                select(-1.0, 1.0, local_uv.x > 0.5) * f32(min(local_uv.x, 1.0 - local_uv.x) < 0.045),
                select(-1.0, 1.0, local_uv.y > 0.5) * f32(min(local_uv.y, 1.0 - local_uv.y) < 0.045),
            );
            glass_n = apply_tangent_grad_normal(
                geom_n,
                ff.t,
                ff.b,
                ripple.yz * 0.18 + bevel_dir * frame_bevel * 0.85,
                0.030 * detail_fade,
                0.18,
            );
        }
        return ProceduralSurface(glass_albedo, glass_rough, glass_n, 0.5);
    }

    // Glacial ice: razor-sharp internal stress-fracture veins + trapped frost clouds.
    let warp = fbm_2d_grad(ff.uv * 2.2 + vec2<f32>(5.3, 11.7), fine_fade, 0.0);
    let fractures = voronoi_2d((ff.uv + warp.yz * 0.22) * 2.4 + vec2<f32>(ff.slice * 2.3, 4.1));
    let crack_line = 1.0 - smoothstep(0.006, 0.045, fractures.edge);
    let frost = fbm_2d_grad(ff.uv * 14.0 + vec2<f32>(7.1, 3.9), fine_fade, micro_fade);

    let ice_albedo = min(
        base_albedo * mix(vec3<f32>(0.68, 0.84, 1.02), vec3<f32>(0.96, 1.02, 1.06), fractures.cell_id * 0.45 + frost.x * 0.55)
            + vec3<f32>(0.30, 0.34, 0.38) * crack_line * detail_fade,
        vec3<f32>(1.0),
    );
    let ice_rough = clamp(base_roughness + crack_line * 0.24 + smoothstep(0.55, 0.88, frost.x) * 0.18 * fine_fade, 0.04, 0.55);
    var ice_n = geom_n;
    if (detail_fade > 1e-3) {
        let grad_uv = fractures.to_center * (crack_line * 1.4) + frost.yz * (0.55 * fine_fade);
        ice_n = apply_tangent_grad_normal(geom_n, ff.t, ff.b, grad_uv, 0.045 * detail_fade, 0.26);
    }
    return ProceduralSurface(ice_albedo, ice_rough, ice_n, 1.0 - crack_line * 0.5);
}

/// Evaluate brushed, machined, and panelled industrial metals (`surface_class == 11`).
fn evaluate_engineered_metal_surface(
    base_albedo: vec3<f32>,
    base_roughness: f32,
    emission: f32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    micro_fade: f32,
    fine_fade: f32,
    detail_fade: f32,
) -> ProceduralSurface {
    let ff = face_frame(world_pos, geom_n);
    let local_uv = fract(ff.uv);
    // A four-millimetre recess spans a two-centimetre bevel. Work in
    // metres so the derivative of the profile also sets the highlight.
    let edge = min(local_uv, 1.0 - local_uv);
    let inward = sign(0.5 - local_uv);
    let ramp = clamp((edge - 0.006) / 0.020, vec2<f32>(0.0), vec2<f32>(1.0));
    let profile = ramp * ramp * (3.0 - 2.0 * ramp);
    let bevel = inward * (6.0 * 0.004 / 0.020) * ramp * (1.0 - ramp) * profile.yx;
    let seam_groove = (1.0 - profile.x * profile.y) * detail_fade;

    // A shallow domed head, 44 mm across and 5 mm proud of the plate.
    let radial = (edge - 0.085) / 0.022;
    let cap = max(1.0 - dot(radial, radial), 0.0);
    let rivet = cap * cap * fine_fade;
    let dome = -(4.0 * 0.005 / 0.022) * cap * radial * inward * fine_fade;

    // The brush follows the rolling direction. The scratch pattern changes
    // the slope and width of reflected highlights across the grain.
    let brush = fbm_2d_grad(ff.uv * vec2<f32>(6.5, 54.0), fine_fade, micro_fade);
    let patina = value_noise_2d_grad(ff.uv * 2.8 + vec2<f32>(11.7, 3.3)).x;
    let wear = (patina - 0.5) * detail_fade;
    let scratch = (brush.x - 0.5) * fine_fade;
    let finish = 1.0 - 0.58 * seam_groove + 0.12 * scratch + 0.16 * wear;
    var metal_albedo = base_albedo * finish;
    var metal_rough = clamp(
        base_roughness + seam_groove * 0.24 + wear * 0.18 - rivet * 0.08 + scratch * 0.16,
        0.06, 0.88,
    );
    let grain = brush.yz * vec2<f32>(0.009, 0.075) * fine_fade;
    if (emission > 0.04) {
        let grid = min(abs(fract(local_uv.x * 8.0) - 0.5), abs(fract(local_uv.y * 8.0) - 0.5));
        let trace_line = (1.0 - smoothstep(0.03, 0.08, grid)) * fine_fade;
        metal_albedo = mix(metal_albedo, metal_albedo * vec3<f32>(0.78, 1.28, 1.42), trace_line * 0.35);
        metal_rough = clamp(metal_rough - trace_line * 0.12, 0.08, 0.85);
    }

    let metal_n = apply_tangent_grad_normal(
        geom_n, ff.t, ff.b, grain + bevel + dome, detail_fade, 0.50,
    );
    return ProceduralSurface(min(metal_albedo, vec3<f32>(1.0)), metal_rough, metal_n,
                             0.5 + rivet * 0.5 - seam_groove * 0.4);
}

/// Evaluate organic biological surfaces (`surface_class == 12`).
fn evaluate_organic_bio_surface(
    base_albedo: vec3<f32>,
    base_roughness: f32,
    emission: f32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    micro_fade: f32,
    fine_fade: f32,
    detail_fade: f32,
) -> ProceduralSurface {
    let ff = face_frame(world_pos, geom_n);
    let warp = fbm_2d_grad(ff.uv * 4.0 + vec2<f32>(ff.slice * 2.1, 4.9), fine_fade, 0.0);
    let cells = voronoi_2d((ff.uv + warp.yz * 0.08) * 11.0 + vec2<f32>(ff.slice * 3.1, 6.7));
    let fiber = fbm_2d_grad(vec2<f32>(ff.uv.x * 20.0, ff.uv.y * 8.0), fine_fade, micro_fade);

    let is_armored = base_roughness < 0.42;
    var bio_albedo: vec3<f32>;
    var bio_rough = base_roughness;
    var grad_uv: vec2<f32>;

    if (emission > 0.5) {
        let glow_ring = smoothstep(0.18, 0.36, cells.f1) * (1.0 - smoothstep(0.36, 0.52, cells.f1));
        bio_albedo = base_albedo * mix(0.65, 1.38, glow_ring * 0.65 + fiber.x * 0.35);
        bio_rough = clamp(base_roughness - glow_ring * 0.22, 0.24, 0.92);
        grad_uv = cells.to_center * 1.1 + fiber.yz * 0.7;
    } else if (is_armored) {
        let seam = smoothstep(0.03, 0.16, cells.edge);
        let dome = clamp(1.0 - cells.f1 * 1.1, 0.0, 1.0);
        bio_albedo = base_albedo * mix(0.55, 1.24, seam) * mix(0.88, 1.14, cells.cell_id);
        bio_rough = clamp(base_roughness - dome * 0.12 + (1.0 - seam) * 0.24, 0.14, 0.85);
        grad_uv = cells.to_center * 1.8 + fiber.yz * 0.5;
    } else {
        bio_albedo = base_albedo * mix(0.76, 1.20, fiber.x);
        bio_rough = clamp(base_roughness + (0.5 - fiber.x) * 0.14, 0.32, 0.95);
        grad_uv = fiber.yz * 1.25;
    }

    var bio_n = geom_n;
    if (detail_fade > 1e-3) {
        bio_n = apply_tangent_grad_normal(geom_n, ff.t, ff.b, grad_uv, 0.080 * detail_fade, 0.38);
    }
    return ProceduralSurface(bio_albedo, bio_rough, bio_n, fiber.x);
}

/// Evaluate kiln-fired refractory brick masonry (`surface_class == 13`, e.g. furnace).
fn evaluate_masonry_brick_surface(
    base_albedo: vec3<f32>,
    base_roughness: f32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    micro_fade: f32,
    fine_fade: f32,
    detail_fade: f32,
) -> ProceduralSurface {
    let ff = face_frame(world_pos, geom_n);
    let row = floor(ff.uv.y * 4.0);
    let stagger = (row - floor(row * 0.5) * 2.0) * 0.5;
    let brick_uv = vec2<f32>(ff.uv.x * 2.0 + stagger, ff.uv.y * 4.0);
    let brick_id = proc_hash2_1(vec2<i32>(floor(brick_uv)));
    let f = fract(brick_uv);

    let mortar_x = smoothstep(0.03, 0.065, min(f.x, 1.0 - f.x));
    let mortar_y = smoothstep(0.05, 0.11, min(f.y, 1.0 - f.y));
    let brick_mask = mortar_x * mortar_y;

    let grit = fbm_2d_grad(ff.uv * 24.0 + vec2<f32>(brick_id * 17.3, 4.1), fine_fade, micro_fade);
    let soot = value_noise_2d_grad(ff.uv * 2.4 + vec2<f32>(9.1, 3.7)).x;

    let brick_col = base_albedo
        * mix(vec3<f32>(0.80, 0.74, 0.70), vec3<f32>(1.24, 1.12, 0.98), brick_id)
        * mix(0.82, 1.16, grit.x)
        * mix(0.78, 1.12, soot);
    let mortar_col = base_albedo * vec3<f32>(0.40, 0.38, 0.36) * mix(0.86, 1.14, grit.x);

    let masonry_albedo = mix(mortar_col, brick_col, mix(1.0, brick_mask, detail_fade));
    let masonry_rough = clamp(mix(0.98, base_roughness - (grit.x - 0.5) * 0.08, brick_mask), 0.72, 0.99);

    var masonry_n = geom_n;
    if (detail_fade > 1e-3) {
        let bx = select(-1.0, 1.0, f.x > 0.5) * (1.0 - mortar_x) * 2.2;
        let by = select(-1.0, 1.0, f.y > 0.5) * (1.0 - mortar_y) * 2.2;
        let grad_uv = vec2<f32>(bx, by) + grit.yz * (1.15 * fine_fade);
        masonry_n = apply_tangent_grad_normal(geom_n, ff.t, ff.b, grad_uv, 0.10 * detail_fade, 0.42);
    }
    return ProceduralSurface(masonry_albedo, masonry_rough, masonry_n, mix(0.15, 0.85, brick_mask));
}

// A cluster spans one 12.5 cm microcell. Project its wind-displaced
// position continuously through the face so passing a half-metre plane
// cannot switch the leaf pattern. All three coordinates advance by a
// whole number of lattice periods across the canopy tile.
fn foliage_surface(base: vec3<f32>, roughness: f32, needles: bool,
                   p: vec3<f32>, n: vec3<f32>, footprint: f32) -> ProceduralSurface {
    let size = f32(FOLIAGE_SUB_RES);
    let pixel = footprint * size;
    let resolved = 1.0 - smoothstep(0.25, 0.5, pixel);
    let cluster = foliage_tint(base, p, footprint);
    if (resolved <= 0.0) {
        return ProceduralSurface(cluster.rgb, roughness, n, cluster.w);
    }

    let face = face_frame(p, n);
    let q = face.uv * size + dot(p, abs(n)) * vec2<f32>(3.0, 5.0);
    let cell = vec2<i32>(floor(q));
    let f = fract(q);
    var pigment = 0.0;
    var slope = vec2<f32>(0.0);
    var coverage = 0.0;
    // Four surrounding shoots suffice. A filtered blade reaches at most
    // sqrt(1.45 / 2.1) cells from a centre jittered by 0.15 per axis.
    let width = clamp(1.4 * pixel, 0.055, 0.45);
    for (var i = 0; i < 4; i++) {
        let corner = vec2<i32>(i & 1, i >> 1);
        let seed = proc_hash2_2((cell + corner) & vec2<i32>(FOLIAGE_TILE_M - 1));
        let offset = f - vec2<f32>(corner) - (seed - 0.5) * 0.3;
        let axis = vec2<f32>(cos(TAU_BRDF * seed.x), sin(TAU_BRDF * seed.x));
        let across = vec2<f32>(-axis.y, axis.x);
        let lengthwise = dot(offset, axis);
        let lateral = dot(offset, across);
        // A pointed blade about 17 cm long and 9 cm wide, folded
        // along its midrib. Pine sprays taper toward the end of the shoot.
        let taper = select(2.8, 3.0 + lengthwise * 1.8, needles);
        let edge = 1.0 - 2.1 * lengthwise * lengthwise - taper * abs(lateral);
        let blade = smoothstep(-width, width, edge);
        if (blade > 0.0) {
            let distance = abs(lateral);
            // Veins branch from the midrib towards the tip. Integrate
            // their width over the footprint, then fade before aliasing.
            let pitch = select(0.16, 0.08, needles); // 2 cm veins or 1 cm needle spacing.
            let vein = abs(fract((lengthwise - distance * 0.7) / pitch + 0.5) - 0.5);
            let span = select(0.15, 0.45, needles);
            // Subtract the mean over one period to conserve reflected energy.
            let lines = (1.0 - smoothstep(0.0, span, vein) - span)
                * (1.0 - smoothstep(0.15, 0.5, pixel / pitch));
            let rib = (1.0 - smoothstep(0.0, 0.018 + pixel, distance)) * 0.018 / (0.018 + pixel);
            let fold = lateral / max(distance, 0.018 + pixel);
            let bend = select(lengthwise * 0.42, 0.24, needles);
            slope += blade * (across * fold * 0.36 + axis * bend);
            // Blades cover about 63% of the plane. Their mean gain of
            // 1.20 balances the 0.66 shaded gaps as the pattern recedes.
            pigment += blade * (0.99 + 0.42 * seed.y + 0.24 * rib
                + select(0.10, 0.42, needles) * lines);
            coverage += blade;
        }
    }
    let weight = 1.0 / max(coverage, 1.0);
    let color = (pigment + 0.66 * max(1.0 - coverage, 0.0)) * weight;
    let normal = apply_tangent_grad_normal(n, face.t, face.b, slope * weight, resolved, 0.5);
    let gloss = clamp(roughness + 0.15 * (1.0 - color) * resolved, 0.32, 0.96);
    return ProceduralSurface(cluster.rgb * mix(1.0, color, resolved), gloss, normal, cluster.w);
}

struct SurfaceFilter {
    footprint: f32,
    micro: f32,
    fine: f32,
    detail: f32,
}

fn surface_filter(geom_n: vec3<f32>, view_dir: vec3<f32>, distance: f32) -> SurfaceFilter {
    // Filter details below two samples per period, including at grazing
    // incidence. The fine and micro layers span about 4 cm and 2 cm.
    let footprint = 2.0 * pixel_radius_m(distance) / max(abs(dot(geom_n, view_dir)), 0.05);
    let micro_fade = (1.0 - smoothstep(0.005, 0.01, footprint))
        * (1.0 - smoothstep(6.0, 18.0, distance));
    let fine_fade = (1.0 - smoothstep(0.01, 0.02, footprint))
        * (1.0 - smoothstep(12.0, 32.0, distance));
    let detail_fade = 1.0 - smoothstep(24.0, 64.0, distance);
    return SurfaceFilter(footprint, micro_fade, fine_fade, detail_fade);
}

/// Evaluate photorealistic procedural surface texture, micro-roughness, and
/// optional normal perturbation for any voxel surface hit.
fn evaluate_procedural_surface_ex(
    material: u32,
    base_albedo: vec3<f32>,
    saturation: f32,
    bend: vec2<f32>,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    view_dir: vec3<f32>,
    distance: f32,
) -> ProceduralSurface {
    let base_roughness = material_roughness_of(material);
    let metallic = material_metallic_of(material);
    let emission = material_emission_of(material);
    let opacity = material_opacity_of(material);

    let bands = surface_filter(geom_n, view_dir, distance);
    let footprint = bands.footprint;
    let micro_fade = bands.micro;
    let fine_fade = bands.fine;
    let detail_fade = bands.detail;
    let pom_fade = 1.0 - smoothstep(8.0, 22.0, distance);

    let surface_class = material_surface_class(material);
    if (material_is_porous_foliage(material)) {
        return foliage_surface(base_albedo, base_roughness, surface_class == PINE_NEEDLES,
                               world_pos, geom_n, footprint);
    }
    if (detail_fade <= 1e-3 && surface_class != 6u) {
        let far_albedo = filtered_albedo(material, base_albedo, world_pos, geom_n);
        return ProceduralSurface(far_albedo, base_roughness, geom_n, 0.5);
    }

    if (surface_class == CACTUS_STEM) {
        return cactus_surface(base_albedo, base_roughness, world_pos, geom_n, fine_fade, detail_fade);
    }
    if (surface_class == BIRCH_BARK && abs(geom_n.y) < 0.5) {
        return birch_surface(base_albedo, base_roughness, world_pos, geom_n, fine_fade, detail_fade);
    }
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

    if (surface_class == 3u) {
        return evaluate_grass_turf_surface(
            base_albedo,
            base_roughness,
            world_pos,
            geom_n,
            micro_fade,
            fine_fade,
            detail_fade,
            bend,
        );
    }

    // Class 4: Wind-sculpted snowdrifts with sastrugi ridges & crystalline glints.
    if (surface_class == 4u) {
        let ff = face_frame(world_pos, geom_n);
        let drift_macro = value_noise_3d(world_pos * vec3<f32>(0.22, 0.45, 0.16));
        let sastrugi = fbm_2d_grad(vec2<f32>(ff.uv.x * 2.4, ff.uv.y * 0.9) + vec2<f32>(5.3, 9.1), fine_fade, 0.0);
        let powder = fbm_2d_grad(ff.uv * 24.0 + vec2<f32>(17.1, 3.7), fine_fade, micro_fade);
        var sparkle = 0.0;
        if (micro_fade > 1e-3) {
            let crystal = value_noise_2d_grad(rot2_oct(ff.uv * 54.0) + view_dir.xz * 2.4).x;
            sparkle = smoothstep(0.82, 0.95, crystal) * micro_fade;
        }
        let hollow_tint = mix(
            vec3<f32>(0.76, 0.86, 1.04),
            vec3<f32>(1.04, 1.03, 1.00),
            drift_macro * 0.40 + sastrugi.x * 0.60,
        );
        let powder_mod = 1.0 + (powder.x - 0.5) * 0.14 * fine_fade;
        let snow_albedo = min(base_albedo * hollow_tint * powder_mod + vec3<f32>(sparkle * 0.26), vec3<f32>(1.0));
        let snow_rough = clamp(base_roughness - sparkle * 0.62 + (0.5 - sastrugi.x) * 0.06, 0.14, 0.96);
        var snow_n = geom_n;
        if (detail_fade > 1e-3) {
            let grad_uv = sastrugi.yz * vec2<f32>(1.20, 0.45) * detail_fade + powder.yz * (0.75 * fine_fade);
            snow_n = apply_tangent_grad_normal(geom_n, ff.t, ff.b, grad_uv, 0.060 * detail_fade, 0.30);
        }
        return ProceduralSurface(snow_albedo, snow_rough, snow_n, sastrugi.x);
    }

    if (surface_class == 5u || surface_class == TILLED_SOIL || surface_class == CLAY || surface_class == ASH) {
        return evaluate_crumbly_soil(
            surface_class,
            saturation,
            base_albedo,
            base_roughness,
            world_pos,
            geom_n,
            micro_fade,
            fine_fade,
            detail_fade,
        );
    }

    // Class 6: Molten volcanic lava with strongly domain-warped ropy pahoehoe basalt crust.
    if (surface_class == 6u) {
        let ff = face_frame(world_pos, geom_n);
        let flow = vec2<f32>(params.time_s * 0.10, params.time_s * 0.07);
        let flow_warp = fbm_2d_grad(ff.uv * 2.8 + flow, fine_fade, 0.0);
        let uv_lava = ff.uv + flow_warp.yz * 0.34;
        let crust_a = ridged_2d_grad(uv_lava * 3.2 + flow * 0.6);
        let crust_b = ridged_2d_grad(rot2_oct(uv_lava * 6.4) - flow * 0.9);
        let ropy = fbm_2d_grad(uv_lava * 11.0, fine_fade, micro_fade);
        let crack = 1.0 - smoothstep(0.08, 0.44, min(crust_a.x, crust_b.x * 1.1));
        let cool_basalt = base_albedo * vec3<f32>(0.22, 0.15, 0.12) * mix(0.74, 1.24, ropy.x);
        let hot_magma = vec3<f32>(1.55, 0.42, 0.04) + vec3<f32>(0.75, 0.54, 0.10) * smoothstep(0.45, 0.95, crack);
        let lava_albedo = mix(cool_basalt, hot_magma, crack);
        let lava_rough = mix(0.92, 0.18, crack);
        var lava_n = geom_n;
        if (detail_fade > 1e-3) {
            let grad_uv = (crust_a.yz + rot2_oct_inv(crust_b.yz) * 0.7) * (1.0 - crack) + ropy.yz * 1.1;
            lava_n = apply_tangent_grad_normal(geom_n, ff.t, ff.b, grad_uv, 0.085 * detail_fade, 0.40);
        }
        return ProceduralSurface(lava_albedo, lava_rough, lava_n, 1.0 - crack);
    }

    if (surface_class == 7u) {
        return evaluate_sand_ripple_surface(
            base_albedo,
            base_roughness,
            saturation,
            world_pos,
            geom_n,
            view_dir,
            footprint,
            micro_fade,
            fine_fade,
            detail_fade,
        );
    }

    if (surface_class == 8u) {
        return evaluate_gravel_cobble_surface(
            base_albedo,
            base_roughness,
            world_pos,
            geom_n,
            micro_fade,
            fine_fade,
            detail_fade,
        );
    }

    if (surface_class == 9u) {
        return evaluate_ore_vein_surface(
            material,
            base_albedo,
            base_roughness,
            world_pos,
            geom_n,
            view_dir,
            micro_fade,
            fine_fade,
            detail_fade,
            pom_fade,
        );
    }

    if (surface_class == CRYSTAL) {
        return evaluate_crystal_ice_surface(
            base_albedo,
            base_roughness,
            world_pos,
            geom_n,
            opacity,
            micro_fade,
            fine_fade,
            detail_fade,
        );
    }

    if (surface_class == 11u || metallic >= 0.7) {
        return evaluate_engineered_metal_surface(
            base_albedo,
            base_roughness,
            emission,
            world_pos,
            geom_n,
            micro_fade,
            fine_fade,
            detail_fade,
        );
    }

    if (surface_class == 12u) {
        return evaluate_organic_bio_surface(
            base_albedo,
            base_roughness,
            emission,
            world_pos,
            geom_n,
            micro_fade,
            fine_fade,
            detail_fade,
        );
    }

    if (surface_class == 13u) {
        return evaluate_masonry_brick_surface(
            base_albedo,
            base_roughness,
            world_pos,
            geom_n,
            micro_fade,
            fine_fade,
            detail_fade,
        );
    }

    return evaluate_rock_stone_surface(
        material,
        base_albedo,
        base_roughness,
        metallic,
        world_pos,
        geom_n,
        view_dir,
        micro_fade,
        fine_fade,
        detail_fade,
        pom_fade,
    );
}

// At an elbow prefer a continuation tangent to the visible face. An
// exposed end shows growth rings only when the grain cannot turn into
// another limb or a terminal spray of leaves.
fn wood_frame(voxel: vec3<i32>, material: u32, radial: mat3x3<f32>, face: vec3<f32>,
              body_index: u32) -> mat3x3<f32> {
    var cache = empty_chunk_cache();
    var best = 0u;
    var frame = radial;
    var shoot = vec3<f32>(0.0);
    for (var i = 0u; i < 3u; i++) {
        let axis = radial[(i + 1u) % 3u];
        let step = vec3<i32>(axis);
        var a: u32;
        var b: u32;
        if (body_index == SCENE_NO_BODY) {
            a = sample_scene_cached(voxel + step, &cache).material;
            b = sample_scene_cached(voxel - step, &cache).material;
        } else {
            let body = dynamic_bodies[body_index];
            let local = voxel - terrain_source(body);
            a = sample_dynamic_body_voxel(body, local + step).material;
            b = sample_dynamic_body_voxel(body, local - step).material;
        }
        let count = u32(a == material) + u32(b == material);
        let tangent = dot(axis, face) == 0.0;
        if (count == 2u && tangent) {
            return growth_frame(axis);
        }
        if (count > 0u && (count > best || (tangent && dot(frame[1], face) != 0.0))) {
            best = count;
            frame = growth_frame(axis);
        }
        if (tangent && (material_is_porous_foliage(a) || material_is_porous_foliage(b))) {
            shoot = axis;
        }
    }
    if (best > 0u && dot(frame[1], face) != 0.0 && any(shoot != vec3<f32>(0.0))) {
        return growth_frame(shoot);
    }
    return frame;
}

// Estimate the capillary fringe in the top metre of porous sediment. The
// effective pore radii represent fine soil, sand and coarse gravel. Jurin's
// law gives h = 2 sigma / (rho g r) for water-wet grains.
fn sediment_saturation(voxel: vec3<i32>, face: vec3<i32>, frame: mat3x3<f32>,
                       local: vec3<f32>, kind: u32) -> f32 {
    let pore = select(select(20e-6, 50e-6, kind == 7u), 300e-6, kind == 8u);
    let reach = 2.0 * CAPILLARY_DISPERSION / max(params.surface_gravity_m_s2 * pore, 2.0 * CAPILLARY_DISPERSION);
    let up = vec3<i32>(frame[1]);
    let alignment = dot(vec3<f32>(face), frame[1]);
    var cache = empty_chunk_cache();
    let adjacent = sample_scene_cached(voxel + face, &cache);
    let h = local.y + 0.5;
    if (is_liquid_water(adjacent.material)) {
        let rise = h - alignment - adjacent.fill;
        return 1.0 - smoothstep(0.0, reach, rise);
    }
    if (all(face == up)) {
        var wet = 0.0;
        // Across the rim of a bank the wet front bends over the top face.
        for (var i = 0u; i < 3u; i += 2u) {
            let gap = 0.5 - abs(local[i]);
            if (gap < reach) {
                let side = vec3<i32>(frame[i] * sign(local[i]));
                let water = sample_scene_cached(voxel + side, &cache);
                if (is_liquid_water(water.material)) {
                    let distance = length(vec2<f32>(gap, 1.0 - water.fill));
                    wet = max(wet, 1.0 - smoothstep(0.0, reach, distance));
                }
            }
        }
        return wet;
    }
    if (h < reach && alignment == 0.0) {
        let below = sample_scene_cached(voxel + face - up, &cache);
        if (is_liquid_water(below.material)) {
            return 1.0 - smoothstep(0.0, reach, h + 1.0 - below.fill);
        }
    }
    return 0.0;
}

// Round only exposed edges of the articulated part. A neighbour in the
// same layer continues the face, one above it makes a concave crease.
fn contour_slope(body: DynamicBodyGpu, cell: vec3<i32>, n: vec3<i32>, axis: vec3<f32>,
                 offset: f32) -> f32 {
    let edge = sign(offset) * smoothstep(0.0, 0.5, abs(offset));
    let adjacent = cell + vec3<i32>(axis * sign(offset));
    if (sample_dynamic_body_voxel(body, adjacent).material == 0u) {
        return edge;
    }
    return select(0.0, -edge, sample_dynamic_body_voxel(body, adjacent + n).material != 0u);
}

fn animal_surface(body: DynamicBodyGpu, material: u32, pos: vec3<f32>, face: vec3<f32>,
                  view: vec3<f32>, distance: f32) -> ProceduralSurface {
    let n = round(face);
    let step_m = body.local_aabb_min.w;
    let footprint = 2.0 * pixel_radius_m(distance) / max(abs(dot(n, view)), 0.05);
    let detail = 1.0 - smoothstep(0.5, 1.0, footprint / step_m);
    var normal = n;
    if (detail > 0.0) {
        let grid = pos / step_m;
        let cell = vec3<i32>(floor(grid - n * 0.01));
        let ff = face_frame(grid - vec3<f32>(cell) - 0.5, n);
        let a = contour_slope(body, cell, vec3<i32>(n), ff.t, ff.uv.x);
        let b = contour_slope(body, cell, vec3<i32>(n), ff.b, ff.uv.y);
        normal = normalize(n + (a * ff.t + b * ff.b) * detail);
    }
    let base = material_albedo_of(material);
    let roughness = material_roughness_of(material);
    if (material_surface_class(material) == WET_TISSUE) {
        return ProceduralSurface(base, roughness, normal, 0.5);
    }

    // +Z points towards the muzzle. Hair sweeps back along the spine,
    // down the flanks and towards the paw on tall, narrow limb segments.
    let span = body.local_aabb_max.xyz - body.local_aabb_min.xyz;
    let leg = smoothstep(1.0, 1.5, span.y / span.z);
    let lay = vec3<f32>(0.0, -mix(0.45, 1.0, leg), -mix(1.0, 0.16, leg));
    let across = normalize(cross(n, lay));
    let along = cross(across, n);
    let uv = vec2<f32>(dot(pos, across), dot(pos, along));
    let undercoat = value_noise_3d(pos * vec3<f32>(8.0, 5.0, 3.0));
    // Clumps bend together over a hand span. Resolve 32 mm tufts and
    // 8 mm bundles of guard hairs down to two pixels across each feature.
    let bend = value_noise_2d_grad(uv * vec2<f32>(9.0, 6.0));
    let warped = uv + vec2<f32>(0.025 * (bend.x - 0.5), 0.02 * undercoat);
    let tufts = value_noise_2d_grad(warped * vec2<f32>(31.25, 9.0));
    let tuft_weight = 1.0 - smoothstep(0.008, 0.016, footprint);
    let hair_weight = 1.0 - smoothstep(0.002, 0.004, footprint);
    let hair = value_noise_2d_grad(warped * vec2<f32>(125.0, 23.0) + vec2<f32>(tufts.x, 0.0));
    let grain = (tufts.x - 0.5) * tuft_weight + (hair.x - 0.5) * hair_weight;
    let color = base * (1.0 + 0.28 * (undercoat - 0.5) * detail + 0.26 * grain);
    if (tuft_weight > 0.0) {
        let slope = tufts.yz * vec2<f32>(1.0, 9.0 / 31.25) * tuft_weight
            + hair.yz * vec2<f32>(1.0, 23.0 / 125.0) * hair_weight;
        normal = apply_tangent_grad_normal(normal, across, along, slope, 0.11, 0.28);
    }
    return ProceduralSurface(coat_color(material, color, body.grid_dims_flags.w),
                             roughness - grain * 0.08, normal, undercoat);
}

fn terrain_hit(body_index: u32) -> bool {
    return body_index == SCENE_NO_BODY || dynamic_bodies[body_index].payload_meta.w != 0u;
}

struct TerrainPoint {
    voxel: vec3<i32>,
    offset: vec3<f32>,
    face: vec3<f32>,
    view: vec3<f32>,
}

// Do the subtraction before rounding. A point exactly on a face belongs
// to the cell one millimetre inside it, even on a detached terrain body.
fn hit_cell_offset(point: vec3<f32>, face: vec3<f32>) -> vec3<f32> {
    return floor(point - face * 0.001);
}

fn scene_grid_point(pos_rel: vec3<f32>) -> vec3<f32> {
    return pos_rel + vec3<f32>(params.camera_frac_x, params.camera_frac_y, params.camera_frac_z);
}

fn terrain_point(material: u32, pos_rel: vec3<f32>, geometric: vec3<f32>, v: vec3<f32>,
                 body_index: u32) -> TerrainPoint {
    var relative = scene_grid_point(pos_rel);
    var origin = scene_camera_voxel();
    var face = geometric;
    var view = v;
    if (body_index != SCENE_NO_BODY) {
        let body = dynamic_bodies[body_index];
        relative = quat_rotate(body.inv_rotation, pos_rel - body.pos_rel_radius.xyz);
        face = quat_rotate(body.inv_rotation, geometric);
        view = quat_rotate(body.inv_rotation, v);
        origin = terrain_source(body);
    }
    // A blade protrudes into the air cell. Step past its tallest tip
    // to recover the rooting voxel. Only the lookup moves, not the hit.
    let height = select(0.0, MEADOW_HEIGHT, material_surface_class(material) == 3u);
    let cell = hit_cell_offset(relative - face * height, face);
    return TerrainPoint(origin + vec3<i32>(cell), relative - cell, face, view);
}

// All transport paths use body-local coordinates for moving surfaces.
fn evaluate_hit(material: u32, pos_rel: vec3<f32>, geometric: vec3<f32>, v: vec3<f32>,
                distance: f32, body_index: u32, submerged: bool) -> ProceduralSurface {
    var surface: ProceduralSurface;
    if (terrain_hit(body_index)) {
        let hit = terrain_point(material, pos_rel, geometric, v, body_index);
        let voxel = hit.voxel;
        let face = hit.face;
        let view = hit.view;
        let r = voxel_radial(voxel);
        var basis = growth_frame(r);
        if (material_is_wood_bark(material) && distance < 64.0) {
            basis = wood_frame(voxel, material, basis, face, body_index);
        }
        let pos = vec3<f32>(surface_voxel(voxel)) + hit.offset;
        var sample_pos = pos;
        var bend = vec2<f32>(0.0);
        let kind = material_surface_class(material);
        if (material_is_porous_foliage(material)) {
            // The porous geometry lives in the source grid. Rotating its
            // pigment with the trunk would turn the pattern by 90 degrees
            // at a change of dominant gravity axis.
            basis = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0),
                                vec3<f32>(0.0, 1.0, 0.0),
                                vec3<f32>(0.0, 0.0, 1.0));
            sample_pos = foliage_point(voxel, hit.offset);
        } else if (kind == 3u && dot(face, basis[1]) > 0.5
                   && params.wind_strength > 1e-4 && params.time_s > 0.0 && distance < 32.0) {
            bend = (foliage_wind_offset_at(voxel, params.time_s) * basis).xz;
        }
        var wet = 0.0;
        if (granular_surface(kind)) {
            if (submerged) {
                wet = 1.0;
            } else if (distance < 64.0) {
                // Wetness is a property of the current shoreline, not the source grid.
                let point = scene_grid_point(pos_rel);
                let owner = hit_cell_offset(point, geometric);
                let local = (point - owner - 0.5) * basis;
                wet = sediment_saturation(scene_camera_voxel() + vec3<i32>(owner),
                    vec3<i32>(geometric), basis, local, kind)
                    * (1.0 - smoothstep(48.0, 64.0, distance));
            }
        }
        let base = terrain_albedo(material, r, linear_sampler);
        surface = evaluate_procedural_surface_ex(material, base, wet, bend, sample_pos * basis,
            face * basis, view * basis, distance);
        if (wet > 0.0) {
            surface.albedo = mix(surface.albedo, saturated_albedo(surface.albedo), wet);
            // A thin air-water film bridges pore relief on a damp bank.
            // Fully immersed grains have no second interface above them.
            if (!submerged) {
                surface.roughness = mix(surface.roughness, 0.32, wet);
                surface.normal = normalize(mix(surface.normal, face * basis, 0.55 * wet));
            }
        }
        surface.normal = basis * surface.normal;
        if (body_index != SCENE_NO_BODY) {
            surface.normal = quat_rotate(dynamic_bodies[body_index].rotation, surface.normal);
        }
    } else {
        let body = dynamic_bodies[body_index];
        let pos = quat_rotate(body.inv_rotation, pos_rel - body.pos_rel_radius.xyz);
        let n = quat_rotate(body.inv_rotation, geometric);
        let view = quat_rotate(body.inv_rotation, v);
        let kind = material_surface_class(material);
        if (kind == COAT || kind == WET_TISSUE) {
            surface = animal_surface(body, material, pos, n, view, distance);
        } else {
            surface = evaluate_procedural_surface_ex(material, material_albedo_of(material), 0.0,
                vec2<f32>(0.0), pos, n, view, distance);
        }
        surface.normal = normalize(quat_rotate(body.rotation, surface.normal));
    }
    if (dot(surface.normal, v) <= 0.0) {
        surface.normal = geometric;
    }
    if (material_emission_of(material) == 0.0) {
        surface.albedo = clamp(surface.albedo, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return surface;
}
