// Shared GPU light table, Cook-Torrance BRDF, and ReSTIR DI / GI reservoir
// types and geometric helpers.
//
// Struct layouts mirror `render/src/restir.rs` (all 16-byte aligned, pure core
// WGSL without `enable f16;`).
//
// Including shaders must bind `light_table` (before or alongside this include)
// at `@group(0) @binding(13)` and include `common/types.wgsl`, `common/scene.wgsl`,
// `common/camera.wgsl`, and `common/material.wgsl`.

const RESTIR_PI: f32 = 3.14159265359;
const RESTIR_INVALID_LIGHT: u32 = 0xFFFFFFFFu;

const RESTIR_FACE_POS_X: u32 = 1u << 0u;
const RESTIR_FACE_NEG_X: u32 = 1u << 1u;
const RESTIR_FACE_POS_Y: u32 = 1u << 2u;
const RESTIR_FACE_NEG_Y: u32 = 1u << 3u;
const RESTIR_FACE_POS_Z: u32 = 1u << 4u;
const RESTIR_FACE_NEG_Z: u32 = 1u << 5u;

/// Mirrors `EmissiveLightGpu` in `render/src/restir.rs` (48 bytes).
struct EmissiveLight {
    pos_power: vec4<f32>,
    radiance_half_extent: vec4<f32>,
    alias_prob: f32,
    alias_index: u32,
    face_mask: u32,
    area_scale: f32,
}

/// Mirrors `LightTableHeader` + `EmissiveLightGpu` array in `render/src/restir.rs`.
struct LightTable {
    emissive_count: u32,
    total_emissive_power: f32,
    directional_count: u32,
    generation: u32,
    sun_dir_radius: vec4<f32>,
    sun_radiance_power: vec4<f32>,
    emissive_aabb_min_max_flux: vec4<f32>,
    emissive_aabb_max_pad: vec4<f32>,
    lights: array<EmissiveLight>,
}

/// Mirrors `RestirParams` in `render/src/restir.rs` (32 bytes).
struct RestirParams {
    mode: u32,
    spatial_taps: u32,
    reservoir_stride: u32,
    light_table_changed: u32,
    max_temporal_m: u32,
    initial_candidates: u32,
    light_table_truncated: u32,
    _pad0: u32,
}

/// Mirrors `DiReservoirGpu` in `render/src/restir.rs` (16 bytes).
struct DiReservoir {
    light_index: u32,
    weight: f32,
    m: u32,
    target_pdf: f32,
}

/// Mirrors `GiReservoirGpu` in `render/src/restir.rs` (48 bytes).
struct GiReservoir {
    /// `xyz` = secondary hit world pos (surface) or ray direction (sky),
    /// `w` = kind (`0.0` empty, `1.0` surface hit, `2.0` sky miss).
    sample_pos_kind: vec4<f32>,
    /// `xyz` = secondary hit normal (surface) or `-ray_dir` (sky),
    /// `w` = clamped sample count `M`.
    sample_normal_m: vec4<f32>,
    /// `rgb` = outgoing radiance at secondary hit, `w` = unbiased contribution weight `W`.
    radiance_w: vec4<f32>,
}

@group(0) @binding(13) var<storage, read> light_table: LightTable;

fn restir_luminance(rgb: vec3<f32>) -> f32 {
    return max(0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b, 0.0);
}

fn restir_safe_normal(encoded: vec3<u32>) -> vec3<f32> {
    let n = decode_normal(encoded);
    let len = length(n);
    return select(vec3<f32>(0.0, 1.0, 0.0), n / len, len > 1e-4);
}

fn restir_empty_di_reservoir() -> DiReservoir {
    return DiReservoir(RESTIR_INVALID_LIGHT, 0.0, 0u, 0.0);
}

fn restir_empty_gi_reservoir() -> GiReservoir {
    return GiReservoir(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
}

/// GGX normal distribution.
fn restir_distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(RESTIR_PI * d * d, 1e-4);
}

/// Smith height-correlated visibility term (`G / (4 * n_dot_l * n_dot_v)`).
fn restir_visibility_smith(n_dot_l: f32, n_dot_v: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let lambda_v = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let lambda_l = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / max(lambda_v + lambda_l, 1e-4);
}

fn restir_fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

/// Combined Lambertian diffuse + Cook-Torrance GGX specular BRDF (without `n_dot_l`).
fn restir_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    diffuse_albedo: vec3<f32>,
    roughness: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n_dot_v = max(dot(n, v), 1e-4);
    let h = normalize(l + v);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);
    let fresnel = restir_fresnel_schlick(v_dot_h, f0);
    let specular = fresnel
        * restir_distribution_ggx(n_dot_h, roughness)
        * restir_visibility_smith(max(n_dot_l, 1e-4), n_dot_v, roughness);
    return diffuse_albedo / RESTIR_PI + specular;
}

struct AliasLightSample {
    index: u32,
    light: EmissiveLight,
}

/// Exact half-space and minimum-distance bound test against the world-space
/// AABB of all active emissive lights. Returns `false` when every active
/// emissive lies strictly behind the surface tangent plane or beyond the
/// perceptual irradiance horizon, avoiding all random light-table fetches.
fn restir_emissives_in_hemisphere(surf_pos: vec3<f32>, geom_n: vec3<f32>) -> bool {
    if (light_table.emissive_count == 0u || light_table.total_emissive_power <= 0.0) {
        return false;
    }
    let bmin = light_table.emissive_aabb_min_max_flux.xyz;
    let bmax = light_table.emissive_aabb_max_pad.xyz;
    let p_far = vec3<f32>(
        select(bmin.x, bmax.x, geom_n.x >= 0.0),
        select(bmin.y, bmax.y, geom_n.y >= 0.0),
        select(bmin.z, bmax.z, geom_n.z >= 0.0),
    );
    if (dot(geom_n, p_far - surf_pos) <= 1e-3) {
        return false;
    }
    let nearest = clamp(surf_pos, bmin, bmax) - surf_pos;
    let min_dist_sq = dot(nearest, nearest);
    let max_flux = light_table.emissive_aabb_min_max_flux.w;
    return max_flux / (min_dist_sq + 1.0) >= 5e-4;
}

/// Draw one emissive light index AND its descriptor in O(1) via Walker's Alias
/// Method, avoiding the second 48 B storage fetch whenever `frac < alias_prob`.
fn restir_sample_alias_entry(u: f32) -> AliasLightSample {
    let count = light_table.emissive_count;
    let scaled = clamp(u, 0.0, 0.9999999) * f32(count);
    let idx = min(u32(scaled), count - 1u);
    let frac = scaled - f32(idx);
    let entry = light_table.lights[idx];
    if (frac < entry.alias_prob) {
        return AliasLightSample(idx, entry);
    }
    let alt = min(entry.alias_index, count - 1u);
    return AliasLightSample(alt, light_table.lights[alt]);
}

/// Draw one emissive light index in O(1) proportional to luminous power via
/// Walker's Alias Method.
fn restir_sample_alias_light(u: f32) -> u32 {
    let count = light_table.emissive_count;
    let scaled = clamp(u, 0.0, 0.9999999) * f32(count);
    let idx = min(u32(scaled), count - 1u);
    let frac = scaled - f32(idx);
    let entry = light_table.lights[idx];
    return select(min(entry.alias_index, count - 1u), idx, frac < entry.alias_prob);
}

/// Projected exposed face area (unit cube scale) seen from direction `out_dir`
/// pointing away from the emissive voxel toward the receiving point.
fn restir_exposed_projected_area(face_mask: u32, out_dir: vec3<f32>) -> f32 {
    var proj = 0.0;
    if ((face_mask & RESTIR_FACE_POS_X) != 0u) { proj += max(out_dir.x, 0.0); }
    if ((face_mask & RESTIR_FACE_NEG_X) != 0u) { proj += max(-out_dir.x, 0.0); }
    if ((face_mask & RESTIR_FACE_POS_Y) != 0u) { proj += max(out_dir.y, 0.0); }
    if ((face_mask & RESTIR_FACE_NEG_Y) != 0u) { proj += max(-out_dir.y, 0.0); }
    if ((face_mask & RESTIR_FACE_POS_Z) != 0u) { proj += max(out_dir.z, 0.0); }
    if ((face_mask & RESTIR_FACE_NEG_Z) != 0u) { proj += max(-out_dir.z, 0.0); }
    return proj;
}

/// Dominant exposed face normal of `light` facing `out_dir`.
fn restir_best_exposed_face_normal(face_mask: u32, out_dir: vec3<f32>) -> vec3<f32> {
    var best_score = 0.0;
    var best_n = vec3<f32>(0.0);
    if ((face_mask & RESTIR_FACE_POS_X) != 0u && out_dir.x > best_score) {
        best_score = out_dir.x;
        best_n = vec3<f32>(1.0, 0.0, 0.0);
    }
    if ((face_mask & RESTIR_FACE_NEG_X) != 0u && -out_dir.x > best_score) {
        best_score = -out_dir.x;
        best_n = vec3<f32>(-1.0, 0.0, 0.0);
    }
    if ((face_mask & RESTIR_FACE_POS_Y) != 0u && out_dir.y > best_score) {
        best_score = out_dir.y;
        best_n = vec3<f32>(0.0, 1.0, 0.0);
    }
    if ((face_mask & RESTIR_FACE_NEG_Y) != 0u && -out_dir.y > best_score) {
        best_score = -out_dir.y;
        best_n = vec3<f32>(0.0, -1.0, 0.0);
    }
    if ((face_mask & RESTIR_FACE_POS_Z) != 0u && out_dir.z > best_score) {
        best_score = out_dir.z;
        best_n = vec3<f32>(0.0, 0.0, 1.0);
    }
    if ((face_mask & RESTIR_FACE_NEG_Z) != 0u && -out_dir.z > best_score) {
        best_score = -out_dir.z;
        best_n = vec3<f32>(0.0, 0.0, -1.0);
    }
    return best_n;
}

struct EmissiveGeom {
    valid: bool,
    l_dir: vec3<f32>,
    solid_angle: f32,
    face_center: vec3<f32>,
    face_normal: vec3<f32>,
}

/// Evaluate exact exposed-face direction and bounded solid angle from `surf_pos`
/// (with outward geometric normal `geom_n`) to emissive voxel `light`.
fn restir_emissive_geometry(
    surf_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light: EmissiveLight,
) -> EmissiveGeom {
    let center = light.pos_power.xyz;
    let half_ext = light.radiance_half_extent.w;
    let out_vec = surf_pos - center;
    // Skip self-illumination on the emissive voxel's own faces.
    if (all(abs(out_vec) <= vec3<f32>(half_ext + 0.01))) {
        return EmissiveGeom(false, vec3<f32>(0.0), 0.0, center, vec3<f32>(0.0));
    }
    let out_len = length(out_vec);
    if (out_len <= 1e-4) {
        return EmissiveGeom(false, vec3<f32>(0.0), 0.0, center, vec3<f32>(0.0));
    }
    let out_dir = out_vec / out_len;
    let best_n = restir_best_exposed_face_normal(light.face_mask, out_dir);
    if (dot(best_n, best_n) < 0.5) {
        return EmissiveGeom(false, vec3<f32>(0.0), 0.0, center, vec3<f32>(0.0));
    }

    // Anchor on the exposed face closest to the receiver so embedded ceiling/wall
    // emitters get exact face distance and cosine foreshortening.
    let face_center = center + best_n * half_ext;
    let to_face = face_center - surf_pos;
    let dist_sq = dot(to_face, to_face);
    if (dist_sq <= 1e-6) {
        return EmissiveGeom(false, vec3<f32>(0.0), 0.0, face_center, best_n);
    }
    let dist = sqrt(dist_sq);
    let l_dir = to_face / dist;
    if (dot(geom_n, l_dir) <= 1e-4) {
        return EmissiveGeom(false, l_dir, 0.0, face_center, best_n);
    }

    let proj = restir_exposed_projected_area(light.face_mask, -l_dir);
    if (proj <= 1e-4) {
        return EmissiveGeom(false, l_dir, 0.0, face_center, best_n);
    }
    let a_proj = proj * light.area_scale;
    // Smooth solid-angle formula: exact `A_proj / r^2` in far field, saturating
    // cleanly to `pi` at contact without inverse-square fireflies.
    let solid_angle = a_proj / (dist_sq + a_proj / RESTIR_PI);
    return EmissiveGeom(true, l_dir, solid_angle, face_center, best_n);
}

/// Unshadowed direct radiance contribution from emissive voxel `light` to a
/// shaded point with Cook-Torrance GGX + Lambert BRDF.
fn restir_eval_emissive_radiance(
    surf_pos: vec3<f32>,
    geom_n: vec3<f32>,
    shade_n: vec3<f32>,
    v: vec3<f32>,
    diffuse_albedo: vec3<f32>,
    roughness: f32,
    f0: vec3<f32>,
    light: EmissiveLight,
) -> vec3<f32> {
    let geom = restir_emissive_geometry(surf_pos, geom_n, light);
    if (!geom.valid) {
        return vec3<f32>(0.0);
    }
    let n_dot_l = max(dot(shade_n, geom.l_dir), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let brdf = restir_brdf(shade_n, v, geom.l_dir, diffuse_albedo, roughness, f0);
    return brdf * light.radiance_half_extent.rgb * geom.solid_angle * n_dot_l;
}

/// Unshadowed diffuse irradiance `L_e * solid_angle * max(dot(n, L), 0)` from an
/// emissive voxel (used at secondary GI bounce hits).
fn restir_eval_emissive_irradiance(
    surf_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light: EmissiveLight,
) -> vec3<f32> {
    let geom = restir_emissive_geometry(surf_pos, geom_n, light);
    if (!geom.valid) {
        return vec3<f32>(0.0);
    }
    let n_dot_l = max(dot(geom_n, geom.l_dir), 0.0);
    return light.radiance_half_extent.rgb * geom.solid_angle * n_dot_l;
}

/// Static-only S64 emissive visibility ray for secondary GI bounces (omits
/// dynamic-body BVH traversal to minimize VGPR register pressure in `gi.wgsl`).
fn restir_trace_light_visibility_static(
    surf_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light: EmissiveLight,
    jitter_uv: vec2<f32>,
) -> bool {
    let geom = restir_emissive_geometry(surf_pos, geom_n, light);
    if (!geom.valid) {
        return false;
    }
    let half_ext = light.radiance_half_extent.w;
    let abs_n = abs(geom.face_normal);
    var t1 = vec3<f32>(1.0, 0.0, 0.0);
    var t2 = vec3<f32>(0.0, 1.0, 0.0);
    if (abs_n.y >= abs_n.x && abs_n.y >= abs_n.z) {
        t1 = vec3<f32>(1.0, 0.0, 0.0);
        t2 = vec3<f32>(0.0, 0.0, 1.0);
    } else if (abs_n.x >= abs_n.z) {
        t1 = vec3<f32>(0.0, 0.0, 1.0);
        t2 = vec3<f32>(0.0, 1.0, 0.0);
    }

    let face_offset = (t1 * (jitter_uv.x - 0.5) + t2 * (jitter_uv.y - 0.5)) * (half_ext * 1.3);
    let aim_pos = geom.face_center + face_offset - geom.face_normal * 0.025;
    let eps = max(2e-3, length(surf_pos - camera_origin()) * 2e-5);
    let origin = surf_pos + geom_n * eps;
    let to_aim = aim_pos - origin;
    let dist = length(to_aim);
    if (dist <= 1e-4) {
        return true;
    }
    let dir = to_aim / dist;
    if (dot(geom_n, dir) <= 0.0) {
        return false;
    }

    let hit = trace_static_scene_vis(origin, dir, dist + 0.05);
    if (!hit.hit) {
        return true;
    }
    let hit_center = vec3<f32>(hit.voxel) + vec3<f32>(0.5);
    let delta = abs(hit_center - light.pos_power.xyz);
    return all(delta <= vec3<f32>(half_ext + 0.01));
}

/// Trace a single S64 visibility ray from `surf_pos` (nudged along `geom_n`)
/// toward an STBN-jittered point inside `light`'s exposed face.
fn restir_trace_light_visibility(
    surf_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light: EmissiveLight,
    jitter_uv: vec2<f32>,
) -> bool {
    let geom = restir_emissive_geometry(surf_pos, geom_n, light);
    if (!geom.valid) {
        return false;
    }
    let half_ext = light.radiance_half_extent.w;
    let abs_n = abs(geom.face_normal);
    var t1 = vec3<f32>(1.0, 0.0, 0.0);
    var t2 = vec3<f32>(0.0, 1.0, 0.0);
    if (abs_n.y >= abs_n.x && abs_n.y >= abs_n.z) {
        t1 = vec3<f32>(1.0, 0.0, 0.0);
        t2 = vec3<f32>(0.0, 0.0, 1.0);
    } else if (abs_n.x >= abs_n.z) {
        t1 = vec3<f32>(0.0, 0.0, 1.0);
        t2 = vec3<f32>(0.0, 1.0, 0.0);
    }

    let face_offset = (t1 * (jitter_uv.x - 0.5) + t2 * (jitter_uv.y - 0.5)) * (half_ext * 1.3);
    // Step slightly inside the emissive voxel behind its exposed face so rays
    // hit the emissive voxel directly without grazing adjacent ceiling blocks.
    let aim_pos = geom.face_center + face_offset - geom.face_normal * 0.025;
    let eps = max(2e-3, length(surf_pos - camera_origin()) * 2e-5);
    let origin = surf_pos + geom_n * eps;
    let to_aim = aim_pos - origin;
    let dist = length(to_aim);
    if (dist <= 1e-4) {
        return true;
    }
    let dir = to_aim / dist;
    if (dot(geom_n, dir) <= 0.0) {
        return false;
    }

    let hit = trace_scene_solid(origin, dir, dist + 0.05);
    if (!hit.hit) {
        return true;
    }
    if (hit.body_index != SCENE_NO_BODY) {
        return false;
    }
    let hit_center = vec3<f32>(hit.voxel) + vec3<f32>(0.5);
    let delta = abs(hit_center - light.pos_power.xyz);
    return all(delta <= vec3<f32>(half_ext + 0.01));
}

/// Palette albedo modulated by per-voxel and per-texel surface detail,
/// matching `shaded_albedo` in `shade.wgsl`.
fn restir_shaded_albedo(material: u32, voxel_world: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let base = material_albedo_of(material);
    let voxel_tint = mix(0.92, 1.06, noise_hash3(floor(voxel_world)));
    let detail = surface_detail(surface_uv(voxel_world, normal));
    let amplitude = mix(0.12, 0.42, material_roughness_of(material));
    let modulation = clamp(1.0 + detail * amplitude, 0.55, 1.45);
    return base * voxel_tint * modulation;
}
