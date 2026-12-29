// Half-resolution ReSTIR Global Illumination (GI).
//
// Replaces the previous hardcoded `sky_radiance_indirect(up) * 0.4` ambient
// daylight leak with physically based secondary bounce tracing and reservoir
// resampling:
//   - `mode == 0u` (Bounce Trace + Direct/Shadow/Emission Eval + Temporal Reuse):
//     Fires one cosine-weighted ray per half-res pixel on the first frame.
//     With history, rotate through two, four or eight phases as the
//     sampling budget changes. Reproject all remaining pixels.
//     On a surface hit, evaluates direct sunlight with an S64 shadow ray, direct
//     emissive voxel lighting via power-weighted alias sampling + S64 visibility,
//     unindexed surface emission and a cosine-weighted continuation toward
//     daylight. On a sky miss, evaluates the
//     analytical sky hemisphere. Combines with the reprojected previous-frame GI
//     reservoir via `rg16float` motion vectors with disocclusion checks & M-clamp.
//   - `mode == 1u` (Spatial GI Reservoir Resampling + Visibility + Resolve):
//     Resamples `restir.spatial_taps` half-res neighbours
//     with ReSTIR GI solid-angle Jacobian determinants and O(K) Pairwise MIS,
//     verifies S64 visibility on spatially shifted samples to prevent wall leaks,
//     and writes indirect irradiance to `gi_out`.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var normal_material_in: texture_2d<u32>;
@group(0) @binding(4) var gi_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var motion_in: texture_2d<f32>;
@group(0) @binding(6) var prev_pos_depth_in: texture_2d<f32>;
@group(0) @binding(7) var prev_normal_material_in: texture_2d<u32>;
@group(0) @binding(8) var<uniform> restir: RestirParams;
@group(0) @binding(9) var<storage, read> gi_reservoirs_in: array<GiReservoir>;
@group(0) @binding(10) var<storage, read_write> gi_reservoirs_out: array<GiReservoir>;
/// Packed half-resolution `(normal.xyz, depth)` written by `main_temporal`
/// and read by `main_spatial` + `denoise.wgsl` (8 B/texel vs 32 B full-res G-buffer).
@group(0) @binding(11) var half_nd_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var half_nd_in: texture_2d<f32>;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
@group(0) @binding(19) var<uniform> atmo: AtmosphereParams;
@group(0) @binding(20) var linear_sampler: sampler;
//!include "common/cloud_projection.wgsl"
//!include "common/cloud_light.wgsl"
//!include "common/material.wgsl"
//!include "common/noise.wgsl"
//!include "common/stbn.wgsl"
//!include "common/brdf.wgsl"
//!include "common/restir.wgsl"
//!include "common/water.wgsl"

const GI_MAX_DISTANCE: f32 = 24.0;
const GI_SHADOW_MAX_DISTANCE: f32 = 24.0;
const GI_BOUNCE_LIGHT_CANDIDATES: u32 = 4u;
const GI_SPATIAL_RADIUS_HALF_PX: f32 = 8.0;
const GI_KIND_EMPTY: f32 = 0.0;
const GI_KIND_SURFACE: f32 = 1.0;
const GI_KIND_SKY: f32 = 2.0;
// Unlike a static surface, a secondary hit on an articulated part has no
// stable world-space position on the next frame.
const GI_KIND_DYNAMIC: f32 = 3.0;

/// Workgroup-shared bounce emissive candidate tile (208 bytes of shared memory).
var<workgroup> wg_gi_lights: array<EmissiveLight, 4>;
var<workgroup> wg_gi_indices: array<u32, 4>;

struct GiPrimaryPoint {
    valid: bool,
    x_v: vec3<f32>,
    n_v: vec3<f32>,
    depth: f32,
    rel_voxel: vec3<f32>,
}

/// Full-resolution representative G-buffer texel for a half-res pixel.
/// Must match `denoise.wgsl`.
fn gi_full_coord(half_coord: vec2<i32>, full_limit: vec2<i32>) -> vec2<i32> {
    return clamp(half_coord * 2 + vec2<i32>(1, 1), vec2<i32>(0, 0), full_limit);
}

fn load_gi_primary(half_coord: vec2<i32>, full_limit: vec2<i32>) -> GiPrimaryPoint {
    let read_coord = gi_full_coord(half_coord, full_limit);
    let pd = textureLoad(pos_depth_in, read_coord, 0);
    if (pd.w <= 0.0) {
        return GiPrimaryPoint(false, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0.0, vec3<f32>(0.0));
    }
    let nm = textureLoad(normal_material_in, read_coord, 0);
    let mat = unpack_gbuffer_material(nm.w);
    if (mat == 0u || is_liquid_water(mat) || crystal_boundary(nm.w)) {
        return GiPrimaryPoint(false, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0.0, vec3<f32>(0.0));
    }
    let n_v = restir_safe_normal(nm.xyz);
    let x_v = camera_origin() + pd.xyz;
    return GiPrimaryPoint(true, x_v, n_v, pd.w, pd.xyz);
}

/// Lightweight neighbor load reading the 8-byte packed half-res `(normal, depth)`
/// texture instead of 32 bytes of strided full-res G-buffer texels.
fn load_gi_neighbor_packed(half_coord: vec2<i32>, full_limit: vec2<i32>) -> GiPrimaryPoint {
    let nd = textureLoad(half_nd_in, half_coord, 0);
    if (nd.w <= 0.0) {
        return GiPrimaryPoint(false, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0.0, vec3<f32>(0.0));
    }
    let read_coord = gi_full_coord(half_coord, full_limit);
    let uv = jittered_screen_uv(vec2<u32>(read_coord));
    let x_v = camera_origin() + view_ray(uv) * nd.w;
    return GiPrimaryPoint(true, x_v, nd.xyz, nd.w, vec3<f32>(0.0));
}

fn gi_reservoir_index(coord: vec2<i32>) -> u32 {
    return u32(coord.y) * restir.reservoir_stride + u32(coord.x);
}

/// Unit incoming direction from visible point `x_v` toward GI sample `r`.
fn gi_sample_dir(x_v: vec3<f32>, r: GiReservoir) -> vec3<f32> {
    if (r.sample_pos_kind.w == GI_KIND_SKY) {
        return normalize(r.sample_pos_kind.xyz);
    }
    let d = r.sample_pos_kind.xyz - x_v;
    let len = length(d);
    return select(vec3<f32>(0.0, 1.0, 0.0), d / len, len > 1e-4);
}

/// Target PDF `p_hat(r) = luminance(L_o) * max(dot(n_v, wi), 0)` at `(x_v, n_v)`.
fn gi_target_pdf(x_v: vec3<f32>, n_v: vec3<f32>, r: GiReservoir) -> f32 {
    if (r.sample_pos_kind.w < 0.5) {
        return 0.0;
    }
    let lum = restir_luminance(r.radiance_w.rgb);
    if (lum <= 0.0) {
        return 0.0;
    }
    if (r.sample_pos_kind.w == GI_KIND_SKY) {
        let wi = normalize(r.sample_pos_kind.xyz);
        let cos_v = max(dot(n_v, wi), 0.0);
        return lum * cos_v;
    }
    let to_s = r.sample_pos_kind.xyz - x_v;
    let dist_sq = dot(to_s, to_s);
    if (dist_sq < 0.04) {
        return 0.0;
    }
    let wi = to_s / sqrt(dist_sq);
    let cos_v = max(dot(n_v, wi), 0.0);
    // Reject back-facing secondary surfaces.
    let cos_s = max(dot(r.sample_normal_m.xyz, -wi), 0.0);
    if (cos_v <= 1e-4 || cos_s <= 1e-4) {
        return 0.0;
    }
    return lum * cos_v;
}

/// ReSTIR GI solid-angle Jacobian `|d(omega_q) / d(omega_c)|` when shifting a
/// sample from neighbour visible point `x_q` to receiver visible point `x_c`.
/// Returns `0.0` when the shift is degenerate or exceeds safe variance bounds.
fn gi_shift_jacobian(x_c: vec3<f32>, x_q: vec3<f32>, r: GiReservoir) -> f32 {
    if (r.sample_pos_kind.w < 0.5) {
        return 0.0;
    }
    // Infinite-distance sky direction shifts with unit Jacobian.
    if (r.sample_pos_kind.w == GI_KIND_SKY) {
        return 1.0;
    }
    let x_s = r.sample_pos_kind.xyz;
    let n_s = r.sample_normal_m.xyz;
    let v_c = x_c - x_s;
    let v_q = x_q - x_s;
    let d2_c = dot(v_c, v_c);
    let d2_q = dot(v_q, v_q);
    if (d2_c < 0.09 || d2_q < 0.09) {
        return 0.0;
    }
    let cos_c = dot(n_s, v_c / sqrt(d2_c));
    let cos_q = dot(n_s, v_q / sqrt(d2_q));
    if (cos_c <= 1e-3 || cos_q <= 1e-3) {
        return 0.0;
    }
    let jac = (cos_c * d2_q) / (cos_q * d2_c);
    if (jac < 0.05 || jac > 8.0) {
        return 0.0;
    }
    return jac;
}

// A cosine-weighted continuation samples either the sky or another
// sunlit surface. A vertical wall projects half its disk onto the sky.
// Emissive hits along this path are sampled by the light table instead.
fn reflected_daylight(origin: vec3<f32>, dir: vec3<f32>, up: vec3<f32>) -> vec3<f32> {
    let hit = trace_scene_gi(origin, dir, GI_MAX_DISTANCE);
    if (!hit.hit) {
        if (dot(up, dir) <= 0.0) {
            return vec3<f32>(0.0);
        }
        return cloud_reflection(dir, sky_at(dir, up));
    }
    let sun = light_table.sun_dir_radius.xyz;
    if (light_table.directional_count == 0u || dot(hit.normal, sun) <= 0.0 || is_liquid_water(hit.material)) {
        return vec3<f32>(0.0);
    }
    let pos = origin + dir * hit.distance;
    let n = normalize(hit.normal);
    let eps = max(2e-3, length(pos - camera_origin()) * 2e-5);
    let vis = bounce_visibility(hit.body_index, pos + n * eps, sun, GI_SHADOW_MAX_DISTANCE);
    if (!any(vis > vec3<f32>(0.0))) {
        return vec3<f32>(0.0);
    }
    let albedo = bounce_color(hit, pos, n, linear_sampler);
    let diffuse = diffuse_reflectance(hit.material, albedo);
    return diffuse * light_table.sun_radiance_power.rgb * vis
        * (dot(n, sun) * cloud_visibility(pos, sun) / RESTIR_PI);
}

// At a free surface the two delta lobes are sampled with their Fresnel
// probabilities. An ice lid replaces that boundary with two interfaces.
fn gi_water_exit(point: vec3<f32>, geometric: vec3<f32>, dir: vec3<f32>, material: u32,
                 up: vec3<f32>, draw: f32) -> vec4<f32> {
    var face = geometric;
    if (material == 0u) {
        face = water_interface(point - camera_origin(), geometric, up, dir, true).normal;
    }
    let ior = medium_ior(material);
    let f = fresnel_dielectric_exact(dot(-dir, face), IOR_WATER, ior);
    if (f >= 1.0 || draw < f) {
        return vec4<f32>(reflect(dir, face), 0.0);
    }
    return vec4<f32>(normalize(refract(dir, face, IOR_WATER / ior)), 1.0);
}

fn gi_ice_transmission(point: vec3<f32>, geometric: vec3<f32>, dir: vec3<f32>, material: u32,
                       up: vec3<f32>) -> vec3<f32> {
    let origin = offset_interface(point, -geometric);
    let lid = trace_medium(origin, dir, GI_MAX_DISTANCE, material);
    let access = medium_light_access(material, origin, up, geometric);
    let volume = crystal_segment(material, lid.distance, ice_illumination(up, access), vec4<f32>(0.0));
    if (!lid.hit || lid.material != 0u) {
        return volume.scatter;
    }
    let ior = material_ior_of(material);
    let f = fresnel_dielectric_exact(dot(-dir, lid.normal), ior, IOR_AIR);
    if (f >= 1.0) {
        return volume.scatter;
    }
    let out_dir = normalize(refract(dir, lid.normal, ior / IOR_AIR));
    let air = offset_interface(origin + dir * lid.distance, -lid.normal);
    return volume.scatter + volume.transmission * (1.0 - f) * reflected_daylight(air, out_dir, up);
}

// The secondary sun ray follows the same bent and shadowed beam as a
// directly visible bed. Its contribution is diffuse radiance (W/sr/m²).
fn gi_bed_sun(point: vec3<f32>, n: vec3<f32>, diffuse: vec3<f32>) -> vec3<f32> {
    let up = radial_up_at(point);
    let sun = sun_dir();
    let beam = refracted_sun(up, sun);
    let cosine = dot(n, beam.direction);
    if (cosine <= 0.0 || !any(beam.irradiance > vec3<f32>(0.0))) {
        return vec3<f32>(0.0);
    }
    let vis = bed_sun_visibility(offset_interface(point, n), beam.direction, sun);
    if (!any(vis.rgb > vec3<f32>(0.0))) {
        return vec3<f32>(0.0);
    }
    let gain = caustic_gain(point, up, beam.direction, vis.w);
    return diffuse * beam.irradiance * vis.rgb * (cosine * gain / RESTIR_PI);
}

/// Evaluate direct and reflected illumination at secondary bounce hit `(x_s, n_s, mat)`.
fn eval_bounce_radiance(
    x_s: vec3<f32>,
    n_s: vec3<f32>,
    hit: RayHit,
    rnd: vec4<f32>,
) -> vec3<f32> {
    let material = hit.material;
    let submerged = (params.scene_flags & SCENE_SUBMERGED) != 0u;
    var hit_albedo = bounce_color(hit, x_s, n_s, linear_sampler);
    if (submerged && granular_surface(material_surface_class(material))) {
        hit_albedo = saturated_albedo(hit_albedo);
    }
    let f0 = primary_f0(material, hit_albedo);
    let hit_diffuse = hit_albedo * (1.0 - material_metallic_of(material)) * (1.0 - fresnel_avg(f0));
    let eps = max(2e-3, length(x_s - camera_origin()) * 2e-5);
    var rad = vec3<f32>(0.0);

    // 1. Direct sun at secondary hit point with physical S64 shadow transmittance.
    //    Sealed underground caves fail this visibility test -> zero sky/sun leak.
    //    Translucent foliage hit from behind transmits warm chlorophyll-filtered
    //    sunlight downward so canopy undersides and forest floors stay naturally lit.
    if (submerged) {
        rad = gi_bed_sun(x_s, n_s, hit_diffuse);
    } else if (light_table.directional_count > 0u) {
        let sun_d = light_table.sun_dir_radius.xyz;
        let raw_ndl = dot(n_s, sun_d);
        if (raw_ndl > 0.0) {
            let sun_vis = bounce_visibility(hit.body_index,
                x_s + n_s * eps,
                sun_d,
                GI_SHADOW_MAX_DISTANCE,
            );
            if (any(sun_vis > vec3<f32>(0.0))) {
                rad += (hit_diffuse / RESTIR_PI) * light_table.sun_radiance_power.rgb * sun_vis * raw_ndl
                    * cloud_visibility(x_s, sun_d);
            }
        } else {
            let sub = material_subsurface_of(material);
            if (sub > 0.1) {
                let back_vis = bounce_visibility(hit.body_index,
                    x_s - n_s * 0.15,
                    sun_d,
                    GI_SHADOW_MAX_DISTANCE,
                );
                if (any(back_vis > vec3<f32>(0.0))) {
                    let sss_tint = material_subsurface_color_of(material);
                    rad += (sss_tint * sub * 0.42 / RESTIR_PI)
                        * light_table.sun_radiance_power.rgb
                        * back_vis * cloud_visibility(x_s, sun_d)
                        * (-raw_ndl);
                }
            }
        }
    }

    // The diffuse cosine and 1 / pi cancel the cosine-weighted PDF.
    // A two-sided leaf cluster takes daylight from the upper hemisphere.
    if (!submerged && any(hit_diffuse > vec3<f32>(0.0))) {
        let up = normalize(voxel_radial(vec3<i32>(floor(x_s - n_s * eps))));
        let normal = select(n_s, up, material_is_porous_foliage(material));
        let dir = sample_cosine_hemisphere_brdf(normal, rnd.zw);
        rad += hit_diffuse * reflected_daylight(x_s + n_s * eps, dir, up);
    }

    // 2. Direct emissive voxel lighting at secondary hit via power-weighted RIS
    //    over the GPU light table + S64 visibility ray (produces true indirect
    //    colour bleeding in Cornell-box and emissive-room scenes).
    if (restir_emissives_in_hemisphere(x_s, n_s)) {
        var w_sum = 0.0;
        var chosen_idx = RESTIR_INVALID_LIGHT;
        var chosen_pdf = 0.0;
        let inv_cand = 1.0 / f32(GI_BOUNCE_LIGHT_CANDIDATES);
        let vis_thresh = max(5e-4, restir_luminance(rad) * 0.02);

        for (var c = 0u; c < GI_BOUNCE_LIGHT_CANDIDATES; c += 1u) {
            let light_idx = wg_gi_indices[c];
            let light = wg_gi_lights[c];
            let source_pdf = light.pos_power.w / light_table.total_emissive_power;
            if (source_pdf <= 0.0) {
                continue;
            }
            let d_light = light.pos_power.xyz - x_s;
            if (dot(n_s, d_light) <= -light.radiance_half_extent.w) {
                continue;
            }
            if (light.pos_power.w < vis_thresh * (dot(d_light, d_light) + 1.0)) {
                continue;
            }
            let geom = restir_emissive_geometry(x_s, n_s, light);
            let irr = restir_eval_emissive_irradiance(geom, n_s, light);
            let p_hat = restir_luminance(irr);
            let w = p_hat / source_pdf;
            w_sum += w;
            if (w > 0.0) {
                let u_sel = fract(rnd.y + f32(c + 1u) * STBN_GOLDEN_RATIO);
                if (u_sel * w_sum < w) {
                    chosen_idx = light_idx;
                    chosen_pdf = p_hat;
                }
            }
        }

        if (chosen_idx != RESTIR_INVALID_LIGHT && chosen_pdf > 0.0 && w_sum > 0.0) {
            let est_contrib = w_sum * inv_cand;
            if (est_contrib >= vis_thresh) {
                let light = light_table.lights[chosen_idx];
                let geom = restir_emissive_geometry(x_s, n_s, light);
                let tr = restir_emissive_transmittance(
                    x_s, n_s, geom, light, rnd.zwx, true,
                );
                let irr = restir_eval_emissive_irradiance(geom, n_s, light);
                rad += (hit_diffuse / RESTIR_PI) * irr * tr * (est_contrib / chosen_pdf);
            }
        }
    }

    // 3. Surface emission at secondary hit: when the light table is complete,
    //    ReSTIR DI already accounts for direct emission from all exposed L2
    //    emitters at `x_v` (NEE), so we only add bounce-hit self-emission when
    //    the light table was truncated or empty to prevent double-counting.
    let self_emit = hit_albedo * material_emission_of(material);
    if (restir.light_table_truncated != 0u || light_table.emissive_count == 0u) {
        rad += self_emit;
    }

    return rad;
}

/// Verify visibility from primary point `(x_v, n_v)` to a spatially shifted GI
/// sample `r`, preventing indirect light from leaking through solid walls/ceilings.
fn gi_sample_visible(x_v: vec3<f32>, n_v: vec3<f32>, r: GiReservoir) -> bool {
    let eps = max(2e-3, length(x_v - camera_origin()) * 2e-5);
    let origin = x_v + n_v * eps;
    if (r.sample_pos_kind.w == GI_KIND_SKY) {
        let dir = normalize(r.sample_pos_kind.xyz);
        if (dot(n_v, dir) <= 0.0) {
            return false;
        }
        return !trace_static_scene_gi_opaque(origin, dir, 16.0);
    }
    let x_s = r.sample_pos_kind.xyz;
    let n_s = r.sample_normal_m.xyz;
    let aim_pos = x_s + n_s * 0.02;
    let to_aim = aim_pos - origin;
    let dist = length(to_aim);
    if (dist <= 0.1) {
        return true;
    }
    let dir = to_aim / dist;
    if (dot(n_v, dir) <= 0.0) {
        return false;
    }
    let limit = max(dist - 0.06, 0.01);
    if ((params.scene_flags & SCENE_SUBMERGED) != 0u) {
        return !trace_medium_static(origin, dir, limit, params.water_material_id).hit;
    }
    return !trace_static_scene_gi_opaque(origin, dir, limit);
}

fn reproject_gi_reservoir(
    coord: vec2<i32>,
    read_full: vec2<i32>,
    half_size: vec2<i32>,
    p_n_v: vec3<f32>,
    p_rel_voxel: vec3<f32>,
    curr_nm_w: u32,
    max_m: f32,
    out_prev: ptr<function, GiReservoir>,
) -> f32 {
    let uv = (vec2<f32>(coord) + vec2<f32>(0.5, 0.5)) / vec2<f32>(half_size);
    let motion = textureLoad(motion_in, read_full, 0).xy;
    let prev_uv = uv + motion;
    if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv >= vec2<f32>(1.0))) {
        return 0.0;
    }
    let prev_full_w = max(params.prev_width, 1u);
    let prev_full_h = max(params.prev_height, 1u);
    let prev_full_limit = vec2<i32>(i32(prev_full_w) - 1, i32(prev_full_h) - 1);
    let prev_half_u = half_render_size(prev_full_w, prev_full_h);
    let prev_half_limit = vec2<i32>(i32(prev_half_u.x) - 1, i32(prev_half_u.y) - 1);

    let prev_coord = clamp(
        vec2<i32>(floor(prev_uv * vec2<f32>(f32(prev_half_u.x), f32(prev_half_u.y)))),
        vec2<i32>(0, 0),
        prev_half_limit,
    );
    let prev_nd = textureLoad(half_nd_in, prev_coord, 0);
    if (prev_nd.w <= 0.0) {
        return 0.0;
    }
    let prev_n = prev_nd.xyz;
    let curr_body_slot = unpack_gbuffer_body_slot(curr_nm_w);
    var expected_prev_rel = p_rel_voxel + camera_delta_from_prev();
    if (curr_body_slot != 0u) {
        expected_prev_rel = dynamic_body_prev_pos_rel(curr_body_slot - 1u, p_rel_voxel)
            + camera_delta_from_prev();
    }
    let expected_prev_depth = length(expected_prev_rel);
    let depth_rel = abs(prev_nd.w - expected_prev_depth) / max(expected_prev_depth, 0.5);

    if (dot(p_n_v, prev_n) > 0.9 && depth_rel < 0.08) {
        let prev = gi_reservoirs_in[gi_reservoir_index(prev_coord)];
        let m_prev = min(prev.sample_normal_m.w, max_m);
        if (m_prev > 0.0 && prev.sample_pos_kind.w != GI_KIND_DYNAMIC) {
            *out_prev = prev;
            return m_prev;
        }
    }
    return 0.0;
}

fn run_gi_initial_temporal(
    coord: vec2<i32>,
    half_size: vec2<i32>,
    full_limit: vec2<i32>,
) {
    let out_idx = gi_reservoir_index(coord);
    let read_full = gi_full_coord(coord, full_limit);
    let pd = textureLoad(pos_depth_in, read_full, 0);
    if (pd.w <= 0.0) {
        textureStore(half_nd_out, coord, vec4<f32>(0.0));
        gi_reservoirs_out[out_idx] = restir_empty_gi_reservoir();
        return;
    }
    let nm = textureLoad(normal_material_in, read_full, 0);
    let mat = unpack_gbuffer_material(nm.w);
    if (mat == 0u || is_liquid_water(mat)) {
        textureStore(half_nd_out, coord, vec4<f32>(0.0));
        gi_reservoirs_out[out_idx] = restir_empty_gi_reservoir();
        return;
    }
    let n_v = restir_safe_normal(nm.xyz);
    textureStore(half_nd_out, coord, vec4<f32>(n_v, pd.w));
    if (crystal_boundary(nm.w)) {
        // Reflections still need the boundary depth for reconstruction.
        gi_reservoirs_out[out_idx] = restir_empty_gi_reservoir();
        return;
    }
    let x_v = camera_origin() + pd.xyz;
    let p = GiPrimaryPoint(true, x_v, n_v, pd.w, pd.xyz);

    var prev = restir_empty_gi_reservoir();
    let max_m = f32(max(restir.max_temporal_m, 1u));
    var m_prev = 0.0;
    if ((params.scene_flags & SCENE_LIGHTING_HISTORY) != 0u) {
        m_prev = reproject_gi_reservoir(coord, read_full, half_size, p.n_v, p.rel_voxel, nm.w, max_m, &prev);
    }

    let pixel_u = vec2<u32>(u32(coord.x), u32(coord.y));
    // 4x4 tile-coherent stratified hemisphere sampling: adjacent threads in a
    // warp trace coherent ray bundles through the same S64 chunks and shading
    // branches while preserving an exact uniform [0, 1)^2 marginal distribution
    // per pixel (`fract(U_tile + delta)` is strictly uniform and STBN-rotated).
    let tile_u = pixel_u >> vec2<u32>(2u, 2u);
    let tile_rnd = stbn_vec2(tile_u, params.frame_index, 1u);
    let pix_rnd = stbn_vec2(pixel_u, params.frame_index, 2u);
    let rnd_ray = fract(tile_rnd + (pix_rnd - vec2<f32>(0.5)) * 0.24);
    let rnd_bounce = stbn_sample4(pixel_u, params.frame_index, 8u);
    let rnd_temp = stbn_scalar(pixel_u, params.frame_index, 9u);

    // 1. Fire 1 STBN cosine-weighted hemisphere secondary ray through S64.
    let dir = sample_cosine_hemisphere_brdf(p.n_v, rnd_ray);
    let eps = max(2e-3, p.depth * 2e-5);
    var origin = p.x_v + p.n_v * eps;
    let submerged = (params.scene_flags & SCENE_SUBMERGED) != 0u;
    var hit: RayHit;
    if (submerged) {
        origin = offset_interface(p.x_v, p.n_v);
        hit = trace_water_medium(origin, dir, GI_MAX_DISTANCE);
    } else {
        hit = trace_scene_gi(origin, dir, GI_MAX_DISTANCE);
    }

    var curr = restir_empty_gi_reservoir();
    let cos_v = max(dot(p.n_v, dir), 1e-4);

    if (hit.hit) {
        let x_s = origin + dir * hit.distance;
        let n_s = normalize(hit.normal);
        var bounce_hit = hit;
        var point = x_s;
        var scale = vec3<f32>(1.0);
        var bounce_rad = vec3<f32>(0.0);
        if (submerged && (hit.material == 0u || terrain_crystal(hit))) {
            let up = radial_up_at(x_s);
            let exit = gi_water_exit(x_s, n_s, dir, hit.material, up, rnd_bounce.x);
            if (exit.w > 0.0) {
                if (hit.material == 0u) {
                    bounce_rad = reflected_daylight(offset_interface(x_s, -n_s), exit.xyz, up);
                } else {
                    bounce_rad = gi_ice_transmission(x_s, n_s, exit.xyz, hit.material, up);
                }
                bounce_hit.hit = false;
            } else {
                // Total internal reflection can reveal a lit wall or bed.
                let start = offset_interface(x_s, n_s);
                bounce_hit = trace_water_medium(start, exit.xyz, GI_MAX_DISTANCE);
                point = start + exit.xyz * bounce_hit.distance;
                scale = exp(-water_extinction() * bounce_hit.distance);
                bounce_hit.hit = bounce_hit.hit && bounce_hit.material != 0u && !terrain_crystal(bounce_hit);
            }
        }
        if (bounce_hit.hit) {
            bounce_rad = scale * eval_bounce_radiance(point, normalize(bounce_hit.normal), bounce_hit, rnd_bounce);
        }
        let has_energy = restir_luminance(bounce_rad) > 0.0;
        let kind = select(GI_KIND_SURFACE, GI_KIND_DYNAMIC, bounce_hit.body_index != SCENE_NO_BODY);
        curr.sample_pos_kind = vec4<f32>(x_s, kind);
        curr.sample_normal_m = vec4<f32>(n_s, 1.0);
        curr.radiance_w = vec4<f32>(bounce_rad, select(0.0, RESTIR_PI / cos_v, has_energy));
    } else if (!submerged) {
        let sky = cloud_reflection(dir, sky_radiance_indirect(dir));
        let has_energy = restir_luminance(sky) > 0.0;
        curr.sample_pos_kind = vec4<f32>(dir, GI_KIND_SKY);
        curr.sample_normal_m = vec4<f32>(-dir, 1.0);
        curr.radiance_w = vec4<f32>(sky, select(0.0, RESTIR_PI / cos_v, has_energy));
    }

    // 2. Motion-vector temporal GI reservoir reuse with disocclusion rejection.
    if (m_prev > 0.0) {
        let m_curr = 1.0;
        let m_total = m_curr + m_prev;
        let p_curr = gi_target_pdf(p.x_v, p.n_v, curr);
        let p_prev = gi_target_pdf(p.x_v, p.n_v, prev);
        let w_curr = m_curr * p_curr * curr.radiance_w.w;
        let w_prev = m_prev * p_prev * prev.radiance_w.w;
        let w_sum = w_curr + w_prev;

        var out_r = curr;
        if (w_sum > 0.0) {
            var winner_pdf = p_curr;
            if (rnd_temp * w_sum < w_prev) {
                out_r = prev;
                winner_pdf = p_prev;
            }
            out_r.radiance_w.w = select(
                0.0,
                w_sum / (m_total * winner_pdf),
                winner_pdf > 0.0,
            );
        } else {
            out_r.radiance_w.w = 0.0;
        }
        out_r.sample_normal_m.w = min(m_total, max_m);
        gi_reservoirs_out[out_idx] = out_r;
        return;
    }

    gi_reservoirs_out[out_idx] = curr;
}

/// Reproject without tracing. A disoccluded point borrows a fresh
/// candidate in the spatial pass, with the usual visibility tests.
fn run_gi_reproject_only(
    coord: vec2<i32>,
    half_size: vec2<i32>,
    full_limit: vec2<i32>,
) {
    let out_idx = gi_reservoir_index(coord);
    let read_full = gi_full_coord(coord, full_limit);
    let pd = textureLoad(pos_depth_in, read_full, 0);
    if (pd.w <= 0.0) {
        textureStore(half_nd_out, coord, vec4<f32>(0.0));
        gi_reservoirs_out[out_idx] = restir_empty_gi_reservoir();
        return;
    }
    let nm = textureLoad(normal_material_in, read_full, 0);
    let mat = unpack_gbuffer_material(nm.w);
    if (mat == 0u || is_liquid_water(mat)) {
        textureStore(half_nd_out, coord, vec4<f32>(0.0));
        gi_reservoirs_out[out_idx] = restir_empty_gi_reservoir();
        return;
    }
    let n_v = restir_safe_normal(nm.xyz);
    textureStore(half_nd_out, coord, vec4<f32>(n_v, pd.w));
    if (crystal_boundary(nm.w)) {
        // Reflections still need the boundary depth for reconstruction.
        gi_reservoirs_out[out_idx] = restir_empty_gi_reservoir();
        return;
    }

    var prev = restir_empty_gi_reservoir();
    let max_m = f32(max(restir.max_temporal_m, 1u));
    let m_prev = reproject_gi_reservoir(coord, read_full, half_size, n_v, pd.xyz, nm.w, max_m, &prev);
    if (m_prev > 0.0) {
        prev.sample_normal_m.w = m_prev;
        gi_reservoirs_out[out_idx] = prev;
    } else {
        gi_reservoirs_out[out_idx] = restir_empty_gi_reservoir();
    }
}

// Preserve checkerboard parity as the budget changes. At the lowest
// rate, offset alternate traced rows by two columns. A 4×4 tile gets
// two diagonally opposed fresh samples on every frame.
fn interleaved_rows() -> bool {
    return (params.scene_flags & SCENE_INTERLEAVED_ROWS) != 0u;
}

fn staggered_gi() -> bool {
    return (params.scene_flags & SCENE_MIN_LIGHT_SAMPLES) != 0u;
}

fn gi_row() -> u32 {
    return (params.frame_index >> 1u) & 1u;
}

fn gi_column(y: u32) -> u32 {
    let parity = (y ^ params.frame_index) & 1u;
    let stagger = (y ^ (params.frame_index >> 1u)) & 2u;
    return parity | select(0u, stagger, staggered_gi());
}

// Find the nearest fresh column on the adjacent traced row. At a partial
// tile, clamp the group index before adding the phase, never the pixel.
fn fresh_gi_offset(coord: vec2<i32>, limit: vec2<i32>) -> vec2<i32> {
    if (!interleaved_rows()) {
        return vec2<i32>(select(1, -1, coord.x == limit.x), 0);
    }
    let row = i32(gi_row());
    let y = min(coord.y & -2, (limit.y - row) & -2) + row;
    let column = i32(gi_column(u32(y)));
    let step = select(2, 4, staggered_gi());
    let group = (coord.x - column + step / 2) & -step;
    let x = clamp(group, 0, (limit.x - column) & -step) + column;
    return vec2<i32>(x, y) - coord;
}

fn run_gi_spatial_and_resolve(
    gid: vec2<u32>,
    coord: vec2<i32>,
    half_size: vec2<i32>,
    full_limit: vec2<i32>,
) {
    let p = load_gi_primary(coord, full_limit);
    if (!p.valid) {
        textureStore(gi_out, coord, vec4<f32>(0.0));
        return;
    }

    let r_c = gi_reservoirs_in[gi_reservoir_index(coord)];
    let p_c_yc = gi_target_pdf(p.x_v, p.n_v, r_c);
    let max_m = f32(max(restir.max_temporal_m, 1u));
    let m_c = max(min(r_c.sample_normal_m.w, max_m), 1.0);
    let taps = max(restir.spatial_taps, 1u);
    let half_limit = half_size - vec2<i32>(1, 1);

    let rnd_sp = stbn_sample4(gid, params.frame_index, 10u);

    var w_sum = 0.0;
    var chosen = r_c;
    var chosen_pdf = p_c_yc;
    var chosen_from_neighbor = false;
    var valid_neighbors = 0u;
    var m_c_accum = 0.0;

    for (var k = 0u; k < taps; k += 1u) {
        var offset: vec2<i32>;
        if (k == 0u && r_c.sample_normal_m.w <= 0.0) {
            offset = fresh_gi_offset(coord, half_limit);
        } else {
            let angle = (f32(k) + rnd_sp.x) * (6.28318530718 / f32(taps));
            let radius = sqrt(fract(rnd_sp.y + f32(k) * STBN_GOLDEN_RATIO)) * GI_SPATIAL_RADIUS_HALF_PX;
            offset = vec2<i32>(
                i32(round(cos(angle) * radius)),
                i32(round(sin(angle) * radius)),
            );
        }
        let q_coord = coord + offset;
        if (any(q_coord < vec2<i32>(0, 0)) || any(q_coord > half_limit) || all(q_coord == coord)) {
            continue;
        }
        let q = load_gi_neighbor_packed(q_coord, full_limit);
        if (!q.valid) {
            continue;
        }
        let depth_rel = abs(q.depth - p.depth) / max(p.depth, 0.5);
        if (dot(p.n_v, q.n_v) < 0.9 || depth_rel > 0.08) {
            continue;
        }
        let r_q = gi_reservoirs_in[gi_reservoir_index(q_coord)];
        let m_q = min(r_q.sample_normal_m.w, max_m);
        if (m_q <= 0.0) {
            continue;
        }

        valid_neighbors += 1u;

        // Canonical MIS weight against neighbour q's domain (with inverse Jacobian).
        if (p_c_yc > 0.0 && r_c.radiance_w.w > 0.0) {
            let jac_c_to_q = gi_shift_jacobian(q.x_v, p.x_v, r_c);
            let p_q_yc = gi_target_pdf(q.x_v, q.n_v, r_c) * jac_c_to_q;
            let denom_c = m_c * p_c_yc + m_q * p_q_yc;
            m_c_accum += select(1.0, (m_c * p_c_yc) / denom_c, denom_c > 1e-12);
        } else {
            m_c_accum += 1.0;
        }

        // Neighbour q's sample shifted to centre c with ReSTIR GI Jacobian.
        let p_q_yq = gi_target_pdf(q.x_v, q.n_v, r_q);
        if (p_q_yq > 0.0 && r_q.radiance_w.w > 0.0) {
            let jac_q_to_c = gi_shift_jacobian(p.x_v, q.x_v, r_q);
            let p_c_yq = gi_target_pdf(p.x_v, p.n_v, r_q);
            let p_c_shifted = p_c_yq * jac_q_to_c;
            if (p_c_shifted > 0.0) {
                let denom_q = m_q * p_q_yq + m_c * p_c_shifted;
                let mis_q = select(0.0, (m_q * p_q_yq) / denom_q, denom_q > 1e-12);
                let w_q = mis_q * p_c_shifted * r_q.radiance_w.w;
                w_sum += w_q;
                if (w_q > 0.0) {
                    let u_sel = fract(rnd_sp.z + f32(k + 1u) * STBN_GOLDEN_RATIO);
                    if (u_sel * w_sum < w_q) {
                        chosen = r_q;
                        chosen_pdf = p_c_yq;
                        chosen_from_neighbor = true;
                    }
                }
            }
        }
    }

    var final_r = r_c;
    if (valid_neighbors > 0u) {
        if (p_c_yc > 0.0 && r_c.radiance_w.w > 0.0) {
            let w_c = m_c_accum * p_c_yc * r_c.radiance_w.w;
            w_sum += w_c;
            if (w_c > 0.0 && rnd_sp.w * w_sum < w_c) {
                chosen = r_c;
                chosen_pdf = p_c_yc;
                chosen_from_neighbor = false;
            }
        }
        final_r = chosen;
        final_r.radiance_w.w = select(
            0.0,
            (w_sum / f32(valid_neighbors)) / chosen_pdf,
            chosen_pdf > 0.0 && w_sum > 0.0,
        );
    }

    // Verify visibility when the winning GI sample was borrowed from a neighbour
    // so indirect light never bleeds across solid walls or cave ceilings.
    if (chosen_from_neighbor && final_r.radiance_w.w > 0.0) {
        if (!gi_sample_visible(p.x_v, p.n_v, final_r)) {
            final_r.radiance_w.w = 0.0;
        }
    }

    // A moving part may now mask the sky or an older bounce. Test the
    // winning segment against the current BVH even when the primary is static.
    if ((params.scene_flags & SCENE_DYNAMIC_BODIES) != 0u && final_r.radiance_w.w > 0.0) {
        let wi = gi_sample_dir(p.x_v, final_r);
        let eps = max(2e-3, p.depth * 2e-5);
        let limit = select(distance(final_r.sample_pos_kind.xyz, p.x_v) - 2.0 * eps,
                           GI_MAX_DISTANCE, final_r.sample_pos_kind.w == GI_KIND_SKY);
        if (trace_dynamic_bodies(p.x_v + p.n_v * eps, wi, limit, BODY_RECHECK).hit) {
            final_r.radiance_w.w = 0.0;
        }
    }

    var irradiance = vec3<f32>(0.0);
    if (final_r.radiance_w.w > 0.0 && final_r.sample_pos_kind.w > 0.5) {
        let wi = gi_sample_dir(p.x_v, final_r);
        let cos_theta = max(dot(p.n_v, wi), 0.0);
        irradiance = min(
            final_r.radiance_w.rgb * (cos_theta * final_r.radiance_w.w / RESTIR_PI),
            vec3<f32>(64.0),
        );
        // Shifted samples have different path lengths. Apply absorption
        // only after choosing the final incident segment for this receiver.
        if ((params.scene_flags & SCENE_SUBMERGED) != 0u) {
            irradiance *= exp(-water_extinction() * distance(p.x_v, final_r.sample_pos_kind.xyz));
        }
    }
    textureStore(gi_out, coord, vec4<f32>(irradiance, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn main_temporal(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    if (local_idx < GI_BOUNCE_LIGHT_CANDIDATES
        && light_table.emissive_count > 0u
        && light_table.total_emissive_power > 0.0)
    {
        let tile_u = stbn_scalar(wid.xy, params.frame_index, 8u);
        let u_light = fract((f32(local_idx) + tile_u) / f32(GI_BOUNCE_LIGHT_CANDIDATES));
        let sampled = restir_sample_alias_entry(u_light);
        wg_gi_indices[local_idx] = sampled.index;
        wg_gi_lights[local_idx] = sampled.light;
    }
    workgroupBarrier();

    // Pack only the fresh rays. A history reset visits the entire grid.
    let half_u = half_render_size(params.width, params.height);
    let history = (params.scene_flags & SCENE_LIGHTING_HISTORY) != 0u;
    let y = select(gid.y, gid.y * 2u + gi_row(), interleaved_rows());
    let stride = select(2u, 4u, staggered_gi());
    let x = select(gid.x, gid.x * stride + gi_column(y), history);
    if (x >= half_u.x || y >= half_u.y) {
        return;
    }
    let half_size = vec2<i32>(half_u);
    let full_limit = vec2<i32>(i32(params.width), i32(params.height)) - 1;
    run_gi_initial_temporal(vec2<i32>(i32(x), i32(y)), half_size, full_limit);
}

/// Each lane owns one pair of columns. Reproject both if neither was traced.
@compute @workgroup_size(8, 8, 1)
fn main_temporal_reproject(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_u = half_render_size(params.width, params.height);
    let column = gi_column(gid.y);
    let x = gid.x * 2u + ((column & 1u) ^ 1u);
    if (gid.y >= half_u.y) {
        return;
    }
    let half_size = vec2<i32>(half_u);
    let full_limit = vec2<i32>(i32(params.width), i32(params.height)) - 1;
    if (x < half_u.x) {
        run_gi_reproject_only(vec2<i32>(i32(x), i32(gid.y)), half_size, full_limit);
    }
    let skipped_row = interleaved_rows() && (gid.y & 1u) != gi_row();
    let skipped_pair = staggered_gi() && (x & 2u) != (column & 2u);
    if ((skipped_row || skipped_pair) && (x ^ 1u) < half_u.x) {
        run_gi_reproject_only(vec2<i32>(i32(x ^ 1u), i32(gid.y)), half_size, full_limit);
    }
}

@compute @workgroup_size(8, 8, 1)
fn main_spatial(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_u = half_render_size(params.width, params.height);
    if (gid.x >= half_u.x || gid.y >= half_u.y) {
        return;
    }
    let half_size = vec2<i32>(i32(half_u.x), i32(half_u.y));
    let full_limit = vec2<i32>(max(i32(params.width) - 1, 0), max(i32(params.height) - 1, 0));
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    run_gi_spatial_and_resolve(gid.xy, coord, half_size, full_limit);
}
