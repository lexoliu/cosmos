// Shared physically-based Cook-Torrance GGX BRDF, solar irradiance constants,
// surface detail modulation, Kulla-Conty Fresnel helpers, and importance-sampling
// / MIS utilities.
//
// Binding-free leaf module so `shade.wgsl`, `reflect.wgsl`, `restir_di.wgsl`,
// and the `REFERENCE_MODE` compute path tracer all evaluate the exact same
// material optical model, solar radiance scale, and microfacet distribution.

const PI: f32 = 3.14159265359;
const BRDF_PI: f32 = 3.14159265359;
const TAU_BRDF: f32 = 6.28318530718;
const INV_PI: f32 = 0.31830988618;
const BRDF_INV_PI: f32 = 0.31830988618;

/// Direct solar irradiance, in the same arbitrary units as the sky in
/// `common/sky.wgsl`.
///
/// What matters is the ratio between this and `SKY_INTENSITY`, because eye
/// adaptation normalises the absolute level away. A sunlit diffuse surface
/// should out-radiate the zenith sky by a few times over.
const SUN_RADIANCE: vec3<f32> = vec3<f32>(10.8, 9.8, 8.2);

/// Angular radius of the sun's disc, in radians (~0.53 degrees diameter).
const SUN_DISC_ANGULAR_RADIUS: f32 = 0.00465;

/// Palette albedo, broken up per voxel and per texel.
///
/// Kept for callers that evaluate noise at coarse voxel coordinates (such as
/// `REFERENCE_MODE`); real-time shading uses seamless 3D triplanar POM in
/// `procedural_tex.wgsl`.
fn shaded_albedo(material: u32, world_pos: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let base = material_albedo_of(material);
    let voxel_tint = mix(0.92, 1.06, noise_hash3(floor(world_pos)));
    let detail = surface_detail(surface_uv(world_pos, normal));
    // Rough materials get more visible grain than polished ones.
    let amplitude = mix(0.12, 0.42, material_roughness_of(material));
    let modulation = clamp(1.0 + detail * amplitude, 0.55, 1.45);
    return base * voxel_tint * modulation;
}

/// GGX / Trowbridge-Reitz normal distribution in terms of `alpha = roughness^2`.
fn D_GGX_alpha(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(BRDF_PI * d * d, 1e-6);
}

/// GGX normal distribution in terms of perceptual roughness.
fn D_GGX(n_dot_h: f32, roughness: f32) -> f32 {
    let alpha = max(roughness * roughness, 1e-3);
    return D_GGX_alpha(n_dot_h, alpha);
}

/// GGX normal distribution (alias used by `reference_pathtrace.wgsl`).
fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-4);
}

/// Smith GGX masking-shadowing auxiliary function `Lambda(cos_theta, alpha)`.
fn ggx_lambda(cos_theta: f32, alpha: f32) -> f32 {
    let c = clamp(cos_theta, 1e-5, 1.0);
    let cos2 = c * c;
    let tan2 = (1.0 - cos2) / cos2;
    return 0.5 * (sqrt(1.0 + alpha * alpha * tan2) - 1.0);
}

/// Smith GGX single-direction masking factor `G1`.
fn G1_Smith(cos_theta: f32, alpha: f32) -> f32 {
    return 1.0 / (1.0 + ggx_lambda(cos_theta, alpha));
}

/// Height-correlated Smith geometric shadowing-masking term `G2`.
fn G_Smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let alpha = max(roughness * roughness, 1e-3);
    return 1.0 / (1.0 + ggx_lambda(n_dot_v, alpha) + ggx_lambda(n_dot_l, alpha));
}

/// Smith height-correlated visibility term, already divided by the
/// `4 * n_dot_l * n_dot_v` denominator of the specular BRDF.
fn visibility_smith(n_dot_l: f32, n_dot_v: f32, roughness: f32) -> f32 {
    let a = max(roughness * roughness, 1e-3);
    let a2 = a * a;
    let lambda_v = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let lambda_l = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / max(lambda_v + lambda_l, 1e-4);
}

/// Schlick Fresnel approximation.
fn F_Schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

/// Schlick Fresnel approximation (alias used by `reference_pathtrace.wgsl`).
fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return F_Schlick(cos_theta, f0);
}

/// Exact hemisphere-averaged Schlick Fresnel: `2 * integral_0^1 F(mu) mu dmu`.
fn fresnel_avg(f0: vec3<f32>) -> vec3<f32> {
    return f0 * (20.0 / 21.0) + vec3<f32>(1.0 / 21.0);
}

/// Kulla-Conty multi-bounce Fresnel tint `F_ms`.
///
/// Equals `1.0` for an ideal white conductor (`F0 = 1`), preserving exact
/// furnace energy, and physically saturates coloured metals across bounces.
fn kulla_conty_f_ms(f0: vec3<f32>, e_avg: f32) -> vec3<f32> {
    let f_avg = fresnel_avg(f0);
    let denom = max(vec3<f32>(1.0) - f_avg * (1.0 - e_avg), vec3<f32>(1e-4));
    return (f_avg * f_avg * e_avg) / denom;
}

/// Combined Cook-Torrance GGX specular + energy-conserving Lambert diffuse BRDF.
fn cook_torrance_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 1e-4);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h_raw = l + v;
    let h_len = length(h_raw);
    if (h_len < 1e-5) {
        return vec3<f32>(0.0);
    }
    let h = h_raw / h_len;
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);

    let fresnel = F_Schlick(v_dot_h, f0);
    let specular = fresnel
        * distribution_ggx(n_dot_h, roughness)
        * visibility_smith(max(n_dot_l, 1e-4), n_dot_v, roughness);
    let k_d = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
    let diffuse = k_d * albedo * INV_PI;
    return diffuse + specular;
}

/// Spec 05 signature wrapper deriving `F0` from `ior` and `metallic`.
fn cook_torrance(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    ior: f32,
) -> vec3<f32> {
    let dielectric_f0 = pow((max(ior, 1.0) - 1.0) / (max(ior, 1.0) + 1.0), 2.0);
    let f0 = mix(vec3<f32>(dielectric_f0), albedo, metallic);
    return cook_torrance_brdf(n, v, l, albedo, roughness, metallic, f0);
}

/// Cosine-weighted hemisphere sample around unit normal `n`.
fn sample_cosine_hemisphere_brdf(n: vec3<f32>, u: vec2<f32>) -> vec3<f32> {
    let u1 = clamp(u.x, 1e-5, 0.99999);
    let u2 = clamp(u.y, 1e-5, 0.99999);
    let r = sqrt(u1);
    let phi = TAU_BRDF * u2;
    let local = vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u1, 0.0)));
    let basis = basis_around(n);
    return normalize(basis[0] * local.x + basis[1] * local.y + n * local.z);
}

/// Sample a GGX microfacet half-vector around unit normal `n`.
fn sample_ggx_half_vector(n: vec3<f32>, roughness: f32, u: vec2<f32>) -> vec3<f32> {
    let a = roughness * roughness;
    let a2 = a * a;
    let u1 = clamp(u.x, 1e-5, 0.99999);
    let u2 = clamp(u.y, 1e-5, 0.99999);
    let phi = TAU_BRDF * u1;
    let cos_theta = sqrt(max((1.0 - u2) / (1.0 + (a2 - 1.0) * u2), 0.0));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let local = vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta);
    let basis = basis_around(n);
    return normalize(basis[0] * local.x + basis[1] * local.y + n * local.z);
}

/// Directional PDF of GGX half-vector reflection sampling for outgoing `v` and
/// sampled incoming `l`.
fn pdf_ggx_reflection(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, roughness: f32) -> f32 {
    let h_raw = l + v;
    let h_len = length(h_raw);
    if (h_len < 1e-5) {
        return 0.0;
    }
    let h = h_raw / h_len;
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 1e-4);
    let d = distribution_ggx(n_dot_h, roughness);
    return (d * n_dot_h) / (4.0 * v_dot_h);
}

/// Veach balance/power heuristic (beta = 2) for Multiple Importance Sampling.
fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    return a2 / max(a2 + b2, 1e-8);
}
