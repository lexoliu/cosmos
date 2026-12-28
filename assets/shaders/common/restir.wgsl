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

struct EmissiveGeom {
    valid: bool,
    l_dir: vec3<f32>,
    solid_angle: f32,
    // Signed per-axis projected solid angles. The sign picks the face.
    faces: vec3<f32>,
}

// Integrate a cube as up to three exposed squares. Each axis uses the
// distance and foreshortening of its own face. Treating every square as
// coplanar with the nearest face overlights points near an edge.
fn restir_emissive_geometry(
    surf_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light: EmissiveLight,
) -> EmissiveGeom {
    let out_vec = surf_pos - light.pos_power.xyz;
    let h = light.radiance_half_extent.w;
    let distances = abs(out_vec) - h;
    let mask = select(
        vec3<u32>(RESTIR_FACE_NEG_X, RESTIR_FACE_NEG_Y, RESTIR_FACE_NEG_Z),
        vec3<u32>(RESTIR_FACE_POS_X, RESTIR_FACE_POS_Y, RESTIR_FACE_POS_Z),
        out_vec > vec3<f32>(0.0),
    );
    let exposed = (mask & vec3<u32>(light.face_mask)) != vec3<u32>(0u);
    let projected_depth = select(vec3<f32>(0.0), max(distances, vec3<f32>(0.0)), exposed);
    if (all(projected_depth == vec3<f32>(0.0))) {
        return EmissiveGeom();
    }
    let sq = out_vec * out_vec;
    let r2 = distances * distances + sq.yzx + sq.zxy;
    // An axis with no projected area can have zero radius at self hits.
    let inv_r = inverseSqrt(max(r2, vec3<f32>(1e-8)));
    let area = projected_depth * inv_r * light.area_scale;
    let omega = area / max(r2 + area / RESTIR_PI, vec3<f32>(1e-8));
    let face_dir = sign(out_vec);
    let w = omega * inv_r;
    // First angular moment, preserving the cosine integral for diffuse
    // receivers. Use its direction as the representative GGX direction.
    let irradiance = face_dir * h * w - out_vec * (w.x + w.y + w.z);
    if (dot(geom_n, irradiance) <= 0.0) {
        return EmissiveGeom();
    }
    let solid_angle = length(irradiance);
    return EmissiveGeom(true, irradiance / solid_angle, solid_angle, face_dir * omega);
}

/// Unshadowed direct radiance contribution from emissive voxel `light` to a
/// shaded point with Cook-Torrance GGX + Lambert BRDF.
fn restir_eval_emissive_radiance(
    geom: EmissiveGeom,
    shade_n: vec3<f32>,
    v: vec3<f32>,
    diffuse_albedo: vec3<f32>,
    roughness: f32,
    f0: vec3<f32>,
    light: EmissiveLight,
) -> vec3<f32> {
    if (!geom.valid) {
        return vec3<f32>(0.0);
    }
    let n_dot_l = max(dot(shade_n, geom.l_dir), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let brdf = surface_brdf(shade_n, v, geom.l_dir, diffuse_albedo, roughness, f0);
    return brdf * light.radiance_half_extent.rgb * geom.solid_angle * n_dot_l;
}

/// Unshadowed diffuse irradiance `L_e * solid_angle * max(dot(n, L), 0)` from an
/// emissive voxel (used at secondary GI bounce hits).
fn restir_eval_emissive_irradiance(
    geom: EmissiveGeom,
    geom_n: vec3<f32>,
    light: EmissiveLight,
) -> vec3<f32> {
    if (!geom.valid) {
        return vec3<f32>(0.0);
    }
    let n_dot_l = max(dot(geom_n, geom.l_dir), 0.0);
    return light.radiance_half_extent.rgb * geom.solid_angle * n_dot_l;
}

// Connect a point on the exposed emitter to the receiver. Starting just
// outside the source excludes its own material and rejects buried lights
// before walking the entire segment. The two permutations of an axial
// normal span the square in the plane of the face.
fn restir_emissive_transmittance(
    surf_pos: vec3<f32>,
    geom_n: vec3<f32>,
    geom: EmissiveGeom,
    light: EmissiveLight,
    jitter: vec3<f32>,
    with_bodies: bool,
) -> vec3<f32> {
    if (!geom.valid) {
        return vec3<f32>(0.0);
    }
    let weights = abs(geom.faces);
    let draw = jitter.z * (weights.x + weights.y + weights.z);
    var n = vec3<f32>(sign(geom.faces.x), 0.0, 0.0);
    if (draw >= weights.x + weights.y && weights.z > 0.0) {
        n = vec3<f32>(0.0, 0.0, sign(geom.faces.z));
    } else if (draw >= weights.x && weights.y > 0.0) {
        n = vec3<f32>(0.0, sign(geom.faces.y), 0.0);
    }
    let uv = jitter.xy * 2.0 - 1.0;
    let point = light.pos_power.xyz + (n + n.yzx * uv.x + n.zxy * uv.y) * light.radiance_half_extent.w;
    let source = offset_interface(point, n);
    let segment = offset_interface(surf_pos, geom_n) - source;
    if (dot(n, segment) <= 0.0 || dot(geom_n, segment) >= 0.0) {
        return vec3<f32>(0.0);
    }
    let dist = length(segment);
    let dir = segment / dist;
    let tr = trace_segment_transmittance(source, dir, dist);
    if (with_bodies && any(tr > vec3<f32>(0.0))) {
        return tr * dynamic_transmittance(source, dir, dist, false);
    }
    return tr;
}
