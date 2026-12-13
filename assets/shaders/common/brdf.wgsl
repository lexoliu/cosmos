// Shared Cook-Torrance GGX BRDF and Kulla-Conty (2017) multi-scattering energy
// compensation helpers.
//
// Reads the startup-computed 32x32 `R16Float` directional-albedo LUT
// `E(mu, roughness)` at `@group(0) @binding(12)` and 32x1 `R16Float`
// hemisphere-average LUT `E_avg(roughness)` at `@group(0) @binding(13)`.

@group(0) @binding(12) var kulla_conty_e_lut: texture_2d<f32>;
@group(0) @binding(13) var kulla_conty_e_avg_lut: texture_2d<f32>;

const BRDF_PI: f32 = 3.14159265359;
const BRDF_INV_PI: f32 = 0.31830988618;
const KULLA_CONTY_DIM: f32 = 32.0;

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

/// Height-correlated Smith visibility term `G2 / (4 * n_dot_l * n_dot_v)`.
fn visibility_smith(n_dot_l: f32, n_dot_v: f32, roughness: f32) -> f32 {
    let a = max(roughness * roughness, 1e-3);
    let a2 = a * a;
    let lambda_v = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let lambda_l = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / max(lambda_v + lambda_l, 1e-5);
}

/// Schlick Fresnel approximation.
fn F_Schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

/// Exact hemisphere-averaged Schlick Fresnel: `2 * integral_0^1 F(mu) mu dmu`.
fn fresnel_avg(f0: vec3<f32>) -> vec3<f32> {
    return f0 * (20.0 / 21.0) + vec3<f32>(1.0 / 21.0);
}

/// Bilinear lookup of directional albedo `E(mu, roughness)` from the 32x32
/// `R16Float` Kulla-Conty LUT without requiring a hardware sampler.
fn kulla_conty_e(mu: f32, roughness: f32) -> f32 {
    let max_idx = i32(KULLA_CONTY_DIM) - 1;
    let fx = clamp(clamp(mu, 0.0, 1.0) * KULLA_CONTY_DIM - 0.5, 0.0, KULLA_CONTY_DIM - 1.0);
    let fy = clamp(clamp(roughness, 0.0, 1.0) * KULLA_CONTY_DIM - 0.5, 0.0, KULLA_CONTY_DIM - 1.0);
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let x1 = min(x0 + 1, max_idx);
    let y1 = min(y0 + 1, max_idx);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);

    let e00 = textureLoad(kulla_conty_e_lut, vec2<i32>(x0, y0), 0).r;
    let e10 = textureLoad(kulla_conty_e_lut, vec2<i32>(x1, y0), 0).r;
    let e01 = textureLoad(kulla_conty_e_lut, vec2<i32>(x0, y1), 0).r;
    let e11 = textureLoad(kulla_conty_e_lut, vec2<i32>(x1, y1), 0).r;

    return mix(mix(e00, e10, tx), mix(e01, e11, tx), ty);
}

/// Linear lookup of hemisphere-averaged albedo `E_avg(roughness)` from the
/// 32x1 `R16Float` Kulla-Conty LUT.
fn kulla_conty_e_avg(roughness: f32) -> f32 {
    let max_idx = i32(KULLA_CONTY_DIM) - 1;
    let fy = clamp(clamp(roughness, 0.0, 1.0) * KULLA_CONTY_DIM - 0.5, 0.0, KULLA_CONTY_DIM - 1.0);
    let y0 = i32(floor(fy));
    let y1 = min(y0 + 1, max_idx);
    let ty = fy - f32(y0);

    let a = textureLoad(kulla_conty_e_avg_lut, vec2<i32>(y0, 0), 0).r;
    let b = textureLoad(kulla_conty_e_avg_lut, vec2<i32>(y1, 0), 0).r;
    return mix(a, b, ty);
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

/// Kulla-Conty multi-scattering specular BRDF lobe `f_ms(V, L)` for direct lights.
fn kulla_conty_direct_ms(n_dot_v: f32, n_dot_l: f32, roughness: f32, f0: vec3<f32>) -> vec3<f32> {
    let e_o = kulla_conty_e(n_dot_v, roughness);
    let e_i = kulla_conty_e(n_dot_l, roughness);
    let e_avg = kulla_conty_e_avg(roughness);
    if (e_avg >= 0.9999) {
        return vec3<f32>(0.0);
    }
    let f_ms = kulla_conty_f_ms(f0, e_avg);
    let denom = max(BRDF_PI * (1.0 - e_avg), 1e-4);
    return f_ms * ((1.0 - e_o) * (1.0 - e_i) / denom);
}

/// Kulla-Conty multi-scattering directional weight `F_ms * (1 - E(N·V, r))` for
/// indirect environment / stochastic GGX reflections.
fn kulla_conty_indirect_ms(n_dot_v: f32, roughness: f32, f0: vec3<f32>) -> vec3<f32> {
    let e_o = kulla_conty_e(n_dot_v, roughness);
    let e_avg = kulla_conty_e_avg(roughness);
    let f_ms = kulla_conty_f_ms(f0, e_avg);
    return f_ms * max(1.0 - e_o, 0.0);
}

/// Combined energy-conserving Cook-Torrance GGX + Kulla-Conty direct BRDF.
fn cook_torrance(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    ior: f32,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 1e-4);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h = normalize(l + v);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);

    let dielectric_f0 = pow((max(ior, 1.0) - 1.0) / (max(ior, 1.0) + 1.0), 2.0);
    let f0 = mix(vec3<f32>(dielectric_f0), albedo, metallic);

    let fresnel = F_Schlick(v_dot_h, f0);
    let spec_ss = fresnel * D_GGX(n_dot_h, roughness) * visibility_smith(n_dot_l, n_dot_v, roughness);
    let spec_ms = kulla_conty_direct_ms(n_dot_v, n_dot_l, roughness, f0);
    let kd = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
    let diffuse = kd * albedo * BRDF_INV_PI;
    return diffuse + spec_ss + spec_ms;
}
