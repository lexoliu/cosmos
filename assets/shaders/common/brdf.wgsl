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

const ROOT_SOIL = vec3<f32>(0.34, 0.23, 0.14);

// Humus darkens the upper half metre beneath turf. Use the same
// vertical profile for resolved clods and the footprint of a bounce.
fn rooted_soil(height: f32) -> vec3<f32> {
    return ROOT_SOIL * mix(vec3<f32>(1.0), vec3<f32>(0.29, 0.24, 0.21),
                           smoothstep(0.26, 0.80, height));
}

// Secondary rays integrate over a wider footprint. Retain the low-frequency
// colour field without resolving individual pores or parallax.
fn filtered_albedo(material: u32, base: vec3<f32>, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let variation = value_noise_3d(pos * 0.14) * 2.0 - 1.0;
    let amplitude = mix(0.04, 0.16, material_roughness_of(material))
        * (1.0 - material_metallic_of(material) * 0.8);
    var color = base;
    if (material_surface_class(material) == 3u) {
        if (n.y < 0.5) {
            let height = select(fract(pos.y), 0.0, n.y < -0.5);
            color = mix(rooted_soil(height), color, smoothstep(0.72, 0.88, height));
        } else {
            // Average the shaded root mat and scattered leaf tips over the
            // bounce footprint. The underside is exposed soil, handled above.
            color *= mix(0.59, 0.83, 0.5 + variation * 0.5);
        }
    }
    return color * (1.0 + variation * amplitude);
}

// Exposed tips transmit more yellow-green light than the shaded
// interiors. The alpha channel carries the tip weight for close views.
fn foliage_tint(base: vec3<f32>, p: vec3<f32>, footprint: f32) -> vec4<f32> {
    let tips = 1.0 - smoothstep(0.38, 0.78, foliage_density(p, footprint));
    let tint = base * mix(vec3<f32>(0.54, 0.65, 0.61), vec3<f32>(1.22, 1.16, 0.85), tips);
    return vec4<f32>(tint, tips);
}

fn bounce_color(hit: RayHit, pos: vec3<f32>, n: vec3<f32>, filtering: sampler) -> vec3<f32> {
    let material = hit.material;
    var voxel = hit.voxel;
    var offset = pos - vec3<f32>(voxel);
    var face = n;
    if (hit.body_index != SCENE_NO_BODY) {
        let body = dynamic_bodies[hit.body_index];
        let local = quat_rotate(body.inv_rotation, pos - scene_camera_origin() - body.pos_rel_radius.xyz);
        face = quat_rotate(body.inv_rotation, n);
        if (body.payload_meta.w == 0u) {
            let color = filtered_albedo(material, material_albedo_of(material), local, face);
            return coat_color(material, color, body.grid_dims_flags.w);
        }
        offset = local - vec3<f32>(voxel);
        voxel += terrain_source(body);
    }
    if (material_is_porous_foliage(material)) {
        // Diffuse hits resolve a cluster at best. Keep its colour attached
        // to the density field, even when the branch has left the grid.
        let point = foliage_point(voxel, offset);
        let footprint = max(1.0 / f32(FOLIAGE_SUB_RES), 2.0 * pixel_radius_m(hit.distance));
        return foliage_tint(material_albedo_of(material), point, footprint).rgb;
    }
    let r = voxel_radial(voxel);
    let basis = growth_frame(r);
    let point = vec3<f32>(surface_voxel(voxel)) + offset;
    return filtered_albedo(material, terrain_albedo(material, r, filtering), point * basis, face * basis);
}

// Diffuse energy remaining after the hemispherical Fresnel return.
fn diffuse_reflectance(material: u32, albedo: vec3<f32>) -> vec3<f32> {
    return albedo * (1.0 - material_metallic_of(material)) * (1.0 - fresnel_avg(surface_f0(material, albedo)));
}

fn granular_surface(kind: u32) -> bool {
    return kind == 5u || kind == 7u || kind == 8u || kind == TILLED_SOIL || kind == CLAY;
}

// Light scattered inside a water-filled pore can escape only inside the
// critical cone. Sum successive diffuse returns to the grains as a geometric
// series. Dark soil absorbs more on each return than light silica.
fn saturated_albedo(dry: vec3<f32>) -> vec3<f32> {
    let index = material_ior_of(params.water_material_id);
    let escape = (1.0 - fresnel_avg(material_f0(params.water_material_id)).r) / (index * index);
    return dry * escape / (vec3<f32>(1.0) - dry * (1.0 - escape));
}

/// GGX / Trowbridge-Reitz normal distribution in terms of `alpha = roughness^2`.
fn D_GGX_alpha(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let nh2 = min(n_dot_h * n_dot_h, 1.0);
    // Keep the narrow peak at normal incidence even for polished surfaces.
    let ratio = alpha / ((1.0 - nh2) + nh2 * a2);
    return ratio * ratio * INV_PI;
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

/// Smith height-correlated visibility term, already divided by the
/// `4 * n_dot_l * n_dot_v` denominator of the specular BRDF.
fn visibility_smith(n_dot_l: f32, n_dot_v: f32, roughness: f32) -> f32 {
    let a = max(roughness * roughness, 1e-3);
    let a2 = a * a;
    let lambda_v = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let lambda_l = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / max(lambda_v + lambda_l, 1e-4);
}

/// Exact unpolarized dielectric Fresnel reflectance for `n1 -> n2`.
/// Returns `1.0` automatically when `sin^2(theta_t) >= 1.0` (Total Internal Reflection).
fn fresnel_dielectric_exact(cos_i_raw: f32, n1: f32, n2: f32) -> f32 {
    let cos_i = clamp(abs(cos_i_raw), 0.0, 1.0);
    let sin_i2 = max(1.0 - cos_i * cos_i, 0.0);
    let eta = n1 / n2;
    let sin_t2 = eta * eta * sin_i2;
    if (sin_t2 >= 1.0) {
        return 1.0;
    }
    let cos_t = sqrt(max(1.0 - sin_t2, 0.0));
    let rs = (n1 * cos_i - n2 * cos_t) / max(n1 * cos_i + n2 * cos_t, 1e-5);
    let rp = (n2 * cos_i - n1 * cos_t) / max(n2 * cos_i + n1 * cos_t, 1e-5);
    return clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
}

// The procedural micro-normal shapes the entry lobe, but cannot send a
// reflected ray into the solid or turn the face away at grazing incidence.
fn dielectric_normal(view: vec3<f32>, geometric: vec3<f32>, finish: vec3<f32>) -> vec3<f32> {
    return select(geometric, finish, dot(view, finish) < 0.0
        && dot(reflect(view, finish), geometric) > 0.0);
}

fn terrain_crystal(hit: RayHit) -> bool {
    return hit.body_index == SCENE_NO_BODY && is_crystal(hit.material);
}

// The reflected environment excludes the disc. The sun's own glint
// samples the dielectric at the half-vector of the incident beam.
fn dielectric_glint(n: vec3<f32>, v: vec3<f32>, sun: vec3<f32>, roughness: f32, ior: f32) -> f32 {
    let n_dot_l = dot(n, sun);
    if (n_dot_l <= 0.0) {
        return 0.0;
    }
    let h = normalize(sun + v);
    let n_dot_h = max(dot(n, h), 0.0);
    let n_dot_v = max(dot(n, v), 0.001);
    let f = fresnel_dielectric_exact(dot(sun, h), IOR_AIR, ior);
    let glint = D_GGX(n_dot_h, roughness) * visibility_smith(n_dot_l, n_dot_v, roughness);
    return f * glint * n_dot_l;
}

/// Schlick Fresnel approximation.
fn F_Schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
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
fn surface_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    diffuse_color: vec3<f32>,
    roughness: f32,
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
        * D_GGX(n_dot_h, roughness)
        * visibility_smith(max(n_dot_l, 1e-4), n_dot_v, roughness);
    return (vec3<f32>(1.0) - fresnel) * diffuse_color * INV_PI + specular;
}

fn cook_torrance_brdf(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, albedo: vec3<f32>,
                      roughness: f32, metallic: f32, f0: vec3<f32>) -> vec3<f32> {
    return surface_brdf(n, v, l, albedo * (1.0 - metallic), roughness, f0);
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
    let d = D_GGX(n_dot_h, roughness);
    return (d * n_dot_h) / (4.0 * v_dot_h);
}

/// Veach balance/power heuristic (beta = 2) for Multiple Importance Sampling.
fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    return a2 / max(a2 + b2, 1e-8);
}
