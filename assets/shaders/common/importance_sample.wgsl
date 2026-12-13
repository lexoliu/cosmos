// GGX Visible Normal Distribution Function (VNDF) importance sampling and PDF
// following Heitz (2018), "Sampling the GGX Distribution of Visible Normals".
//
// Callers must include `common/noise.wgsl` (for `basis_around`) and
// `common/brdf.wgsl` (for `D_GGX_alpha`, `ggx_lambda`, `G1_Smith`, `BRDF_PI`)
// before this module.

struct GgxVndfSample {
    /// Sampled microfacet half-vector in world space.
    h: vec3<f32>,
    /// Reflected outgoing ray direction `reflect(-v, h)` in world space.
    dir: vec3<f32>,
    /// Solid-angle PDF `p(dir) = G1(V) * D(H) / (4 * N·V)`.
    pdf: f32,
    /// Unbiased single-scattering Monte Carlo geometric weight `G2(V, L) / G1(V)`.
    /// Zero when `dot(N, dir) <= 0` so single-scattering matches `E(mu, roughness)`.
    weight_g: f32,
}

/// Sample a visible GGX microfacet normal in local tangent space (`N = (0, 0, 1)`).
fn sample_ggx_vndf_local(v_local: vec3<f32>, alpha: f32, u: vec2<f32>) -> vec3<f32> {
    let vh = normalize(vec3<f32>(alpha * v_local.x, alpha * v_local.y, v_local.z));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(max(lensq, 1e-12)),
        lensq > 1e-7,
    );
    let t2 = cross(vh, t1);

    let r = sqrt(clamp(u.x, 0.0, 0.999999));
    let phi = 2.0 * BRDF_PI * u.y;
    let p1 = r * cos(phi);
    let p2_raw = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    let p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * p2_raw;

    let nz = sqrt(max(1.0 - p1 * p1 - p2 * p2, 0.0));
    let nh = p1 * t1 + p2 * t2 + nz * vh;
    return normalize(vec3<f32>(alpha * nh.x, alpha * nh.y, max(nh.z, 0.0)));
}

/// Solid-angle PDF of a reflection direction drawn from the GGX VNDF.
fn ggx_vndf_pdf(n_dot_v: f32, n_dot_h: f32, alpha: f32) -> f32 {
    let g1 = G1_Smith(n_dot_v, alpha);
    let d = D_GGX_alpha(n_dot_h, alpha);
    return (g1 * d) / max(4.0 * n_dot_v, 1e-5);
}

/// Importance-sample a GGX VNDF reflection ray around shading normal `n` for
/// outgoing view vector `v` (pointing from surface toward camera) and STBN
/// uniform pair `u` in `[0, 1)^2`.
fn sample_ggx_vndf(
    n: vec3<f32>,
    v: vec3<f32>,
    roughness: f32,
    u: vec2<f32>,
) -> GgxVndfSample {
    let alpha = max(roughness * roughness, 1e-3);
    let basis = basis_around(n);
    let n_dot_v = max(dot(n, v), 1e-4);
    let v_local = normalize(vec3<f32>(dot(v, basis[0]), dot(v, basis[1]), n_dot_v));

    let h_local = sample_ggx_vndf_local(v_local, alpha, u);
    let h = normalize(basis[0] * h_local.x + basis[1] * h_local.y + n * h_local.z);
    let dir = normalize(reflect(-v, h));

    let n_dot_l = dot(n, dir);
    let n_dot_h = max(dot(n, h), 1e-5);
    let pdf = ggx_vndf_pdf(n_dot_v, n_dot_h, alpha);

    var weight_g = 0.0;
    if (n_dot_l > 1e-4) {
        let lambda_v = ggx_lambda(n_dot_v, alpha);
        let lambda_l = ggx_lambda(n_dot_l, alpha);
        // Height-correlated Smith ratio `G2(V, L) / G1(V)`.
        weight_g = (1.0 + lambda_v) / (1.0 + lambda_v + lambda_l);
    }

    return GgxVndfSample(h, dir, pdf, weight_g);
}
