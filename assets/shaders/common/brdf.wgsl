// Shared physically-based Cook-Torrance GGX BRDF, solar irradiance constants,
// surface detail modulation, and importance-sampling / MIS helpers.
//
// Included by both the real-time `shade.wgsl` pass and the `REFERENCE_MODE`
// compute path tracer so both modes evaluate the exact same material optical
// model, solar radiance scale, and microfacet distribution.

const PI: f32 = 3.14159265359;
const TAU_BRDF: f32 = 6.28318530718;
const INV_PI: f32 = 0.31830988618;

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
/// The palette gives a material one flat colour; these two modulations are
/// what stop a stone wall reading as a single grey rectangle. Both are
/// multiplicative around 1.0, so the material's authored colour still governs.
fn shaded_albedo(material: u32, world_pos: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let base = material_albedo_of(material);
    let voxel_tint = mix(0.92, 1.06, noise_hash3(floor(world_pos)));
    let detail = surface_detail(surface_uv(world_pos, normal));
    // Rough materials get more visible grain than polished ones.
    let amplitude = mix(0.12, 0.42, material_roughness_of(material));
    let modulation = clamp(1.0 + detail * amplitude, 0.55, 1.45);
    return base * voxel_tint * modulation;
}

/// GGX normal distribution.
fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-4);
}

/// Smith height-correlated visibility term, already divided by the
/// `4 * n_dot_l * n_dot_v` denominator of the specular BRDF.
fn visibility_smith(n_dot_l: f32, n_dot_v: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let lambda_v = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let lambda_l = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / max(lambda_v + lambda_l, 1e-4);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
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

    let fresnel = fresnel_schlick(v_dot_h, f0);
    let specular = fresnel
        * distribution_ggx(n_dot_h, roughness)
        * visibility_smith(max(n_dot_l, 1e-4), n_dot_v, roughness);
    let k_d = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
    let diffuse = k_d * albedo * INV_PI;
    return diffuse + specular;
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
    return a2 / max(a2 + b2, 1e-12);
}
