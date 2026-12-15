// ReSTIR Direct Illumination (DI) for directional sun/celestial lights and
// active emissive voxels.
//
// Executes in two compute passes per frame selected by `restir.mode`:
//   - `mode == 0u` (Initial RIS + Visibility + Temporal Reuse):
//     Draws `restir.initial_candidates` power-weighted emissive light candidates
//     in O(1) via Walker's Alias Table (STBN-stratified), cleans occluded
//     winners with a single S64 visibility ray, and reuses the previous frame's
//     reservoir via the `rg16float` motion vector with depth/normal disocclusion
//     checks and M-clamping.
//   - `mode == 1u` (Spatial Neighbour Resampling + Final Visibility + Resolve):
//     Resamples `restir.spatial_taps` (3 Standard / 5 High) surface-consistent
//     neighbours with O(K) unbiased Pairwise MIS, verifies final visibility with
//     an S64 shadow ray, persists the reservoir for next frame, and resolves
//     combined Cook-Torrance GGX direct illumination from both directional sun
//     (with soft solar disc visibility) and emissive voxels into `di_out`.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var normal_material_in: texture_2d<u32>;
@group(0) @binding(4) var shadow_in: texture_2d<f32>;
@group(0) @binding(5) var motion_in: texture_2d<f32>;
@group(0) @binding(6) var prev_pos_depth_in: texture_2d<f32>;
@group(0) @binding(7) var prev_normal_material_in: texture_2d<u32>;
@group(0) @binding(8) var<uniform> restir: RestirParams;
@group(0) @binding(9) var<storage, read> reservoirs_in: array<DiReservoir>;
@group(0) @binding(10) var<storage, read_write> reservoirs_out: array<DiReservoir>;
@group(0) @binding(11) var di_out: texture_storage_2d<rgba16float, write>;
/// Per-32x32-tile active emissive mask (`r32uint` 2D texture, keeping storage
/// buffer count at the WebGPU/wgpu default limit of 8) stamped by `main_temporal`
/// (3x3 dilated for `DI_SPATIAL_RADIUS_PX = 16`) and read by `main_spatial`.
@group(0) @binding(12) var di_active_tiles_out: texture_storage_2d<r32uint, write>;
@group(0) @binding(19) var surface_albedo_rough_out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(20) var di_active_tiles_in: texture_2d<u32>;

//!include "common/camera.wgsl"
//!include "common/material.wgsl"
//!include "common/noise.wgsl"
//!include "common/stbn.wgsl"
//!include "common/restir.wgsl"
//!include "procedural_tex.wgsl"

const DI_SPATIAL_RADIUS_PX: f32 = 16.0;
const DI_MAX_SHARED_CANDIDATES: u32 = 16u;

/// Workgroup-shared ReSTIR DI RIS candidate tile (832 bytes of on-chip shared
/// memory). Loading 16 alias-sampled candidates once per 8x8 workgroup instead
/// of per-thread reduces uncoalesced `light_table` DRAM reads 64x while keeping
/// per-pixel target PDF evaluation, selection, visibility, and unbiasedness.
var<workgroup> wg_di_lights: array<EmissiveLight, 16>;
var<workgroup> wg_di_indices: array<u32, 16>;
var<workgroup> wg_any_emissive: atomic<u32>;

struct SurfaceSample {
    valid: bool,
    surf_pos: vec3<f32>,
    geom_n: vec3<f32>,
    shade_n: vec3<f32>,
    v: vec3<f32>,
    raw_albedo: vec3<f32>,
    diffuse_albedo: vec3<f32>,
    roughness: f32,
    f0: vec3<f32>,
    depth: f32,
}

/// Lightweight G-buffer surface load using base material optics without
/// full POM/FBM procedural evaluation (used for ReSTIR temporal candidates and
/// spatial neighbour MIS checks).
fn load_surface_fast(coord: vec2<i32>) -> SurfaceSample {
    let pd = textureLoad(pos_depth_in, coord, 0);
    if (pd.w <= 0.0) {
        return SurfaceSample(
            false,
            vec3<f32>(0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            1.0,
            vec3<f32>(0.04),
            0.0,
        );
    }
    let nm = textureLoad(normal_material_in, coord, 0);
    let material = unpack_gbuffer_material(nm.w);
    if (material == params.water_material_id && material_opacity_of(material) < 0.95) {
        return SurfaceSample(
            false,
            vec3<f32>(0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            1.0,
            vec3<f32>(0.04),
            0.0,
        );
    }
    let geom_n = restir_safe_normal(nm.xyz);
    let origin = camera_origin();
    let surf_pos = origin + pd.xyz;
    let v = normalize(-pd.xyz);
    let metallic = material_metallic_of(material);
    let albedo = material_albedo_of(material);
    let roughness = material_roughness_of(material);
    let f0 = material_f0(material);
    return SurfaceSample(
        true,
        surf_pos,
        geom_n,
        geom_n,
        v,
        albedo,
        albedo * (1.0 - metallic),
        roughness,
        f0,
        pd.w,
    );
}

fn load_surface(coord: vec2<i32>) -> SurfaceSample {
    let pd = textureLoad(pos_depth_in, coord, 0);
    if (pd.w <= 0.0) {
        return SurfaceSample(
            false,
            vec3<f32>(0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            1.0,
            vec3<f32>(0.04),
            0.0,
        );
    }
    let nm = textureLoad(normal_material_in, coord, 0);
    let material = unpack_gbuffer_material(nm.w);
    if (material == params.water_material_id && material_opacity_of(material) < 0.95) {
        return SurfaceSample(
            false,
            vec3<f32>(0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            1.0,
            vec3<f32>(0.04),
            0.0,
        );
    }
    let geom_n = restir_safe_normal(nm.xyz);
    let body_slot = unpack_gbuffer_body_slot(nm.w);
    let origin = camera_origin();
    let world_pos = origin + pd.xyz;
    let surf_pos = world_pos;
    let v = normalize(-pd.xyz);

    let metallic = material_metallic_of(material);
    let f0 = material_f0(material);
    var proc_albedo: vec3<f32>;
    var roughness: f32;
    var shade_n: vec3<f32>;
    if (body_slot != 0u) {
        let body = dynamic_bodies[body_slot - 1u];
        let local_hit = quat_rotate(body.inv_rotation, pd.xyz - body.pos_rel_radius.xyz);
        let local_n = normalize(quat_rotate(body.inv_rotation, geom_n));
        let local_v = normalize(quat_rotate(body.inv_rotation, v));
        let proc = evaluate_procedural_surface(material, local_hit, local_n, local_v, pd.w);
        proc_albedo = proc.albedo;
        roughness = proc.roughness;
        shade_n = normalize(quat_rotate(body.rotation, proc.normal));
    } else {
        let proc = evaluate_procedural_surface(material, world_pos, geom_n, v, pd.w);
        proc_albedo = proc.albedo;
        roughness = proc.roughness;
        shade_n = proc.normal;
    }
    let diffuse_albedo = proc_albedo * (1.0 - metallic);

    return SurfaceSample(
        true,
        surf_pos,
        geom_n,
        shade_n,
        v,
        proc_albedo,
        diffuse_albedo,
        roughness,
        f0,
        pd.w,
    );
}

/// Fast unbiased Lambertian target PDF for initial RIS candidate selection.
/// Takes `light` by value (zero duplicate 48 B storage fetch) and rejects
/// back-facing or perceptually negligible distant lights before geometry work.
fn eval_target_pdf_ris(s: SurfaceSample, light: EmissiveLight) -> f32 {
    let delta = light.pos_power.xyz - s.surf_pos;
    if (dot(s.geom_n, delta) <= -light.radiance_half_extent.w) {
        return 0.0;
    }
    let d2 = dot(delta, delta);
    if (light.pos_power.w < 5e-4 * (d2 + 1.0)) {
        return 0.0;
    }
    let g = restir_emissive_geometry(s.surf_pos, s.geom_n, light);
    if (!g.valid) {
        return 0.0;
    }
    let n_dot_l = max(dot(s.geom_n, g.l_dir), 0.0);
    if (n_dot_l <= 0.0) {
        return 0.0;
    }
    let irr = light.radiance_half_extent.rgb * (g.solid_angle * n_dot_l);
    return restir_luminance((s.diffuse_albedo / RESTIR_PI + s.f0 * 0.25) * irr);
}

fn eval_target_pdf(s: SurfaceSample, light_index: u32) -> f32 {
    if (light_index >= light_table.emissive_count) {
        return 0.0;
    }
    let light = light_table.lights[light_index];
    let rad = restir_eval_emissive_radiance(
        s.surf_pos,
        s.geom_n,
        s.shade_n,
        s.v,
        s.diffuse_albedo,
        s.roughness,
        s.f0,
        light,
    );
    return restir_luminance(rad);
}

fn reservoir_index(coord: vec2<i32>) -> u32 {
    return u32(coord.y) * restir.reservoir_stride + u32(coord.x);
}

fn run_initial_temporal(gid: vec2<u32>, coord: vec2<i32>) -> bool {
    let out_idx = reservoir_index(coord);
    if (light_table.emissive_count == 0u || light_table.total_emissive_power <= 0.0) {
        reservoirs_out[out_idx] = restir_empty_di_reservoir();
        return false;
    }
    let s = load_surface_fast(coord);
    if (!s.valid || !restir_emissives_in_hemisphere(s.surf_pos, s.geom_n)) {
        reservoirs_out[out_idx] = restir_empty_di_reservoir();
        return false;
    }

    let rnd0 = stbn_sample4(gid, params.frame_index, 4u);
    let rnd1 = stbn_sample4(gid, params.frame_index, 5u);

    // 1. Initial power-weighted RIS over the workgroup-shared Walker Alias tile
    //    (each pixel evaluates its own exact target PDF and selects independently).
    let raw_cand = min(max(restir.initial_candidates, 1u), DI_MAX_SHARED_CANDIDATES);
    let cand_count = select(raw_cand, min(raw_cand, 4u), params.history_valid != 0u);
    var w_sum = 0.0;
    var chosen_idx = RESTIR_INVALID_LIGHT;
    var chosen_pdf = 0.0;
    let inv_cand = 1.0 / f32(cand_count);

    for (var c = 0u; c < cand_count; c += 1u) {
        let light_idx = wg_di_indices[c];
        let light = wg_di_lights[c];
        let source_pdf = light.pos_power.w / light_table.total_emissive_power;
        if (source_pdf <= 0.0) {
            continue;
        }
        let p_hat = eval_target_pdf_ris(s, light);
        let w = p_hat / source_pdf;
        w_sum += w;
        if (w > 0.0) {
            let u_sel = fract(rnd0.y + f32(c + 1u) * STBN_GOLDEN_RATIO);
            if (u_sel * w_sum < w) {
                chosen_idx = light_idx;
                chosen_pdf = p_hat;
            }
        }
    }

    var curr = restir_empty_di_reservoir();
    curr.m = 1u;
    if (chosen_idx != RESTIR_INVALID_LIGHT && chosen_pdf > 0.0 && w_sum > 0.0) {
        let est_contrib = w_sum * inv_cand;
        curr.light_index = chosen_idx;
        curr.target_pdf = chosen_pdf;
        // Skip visibility rays toward negligible far-away emitters (e.g. deep
        // underground cave fungi 40+ m below sunlit terrain) whose unoccluded
        // contribution is below perceptual threshold. Dark/shadowed surfaces
        // keep the exact 5e-4 threshold so caves and dark chambers stay exact.
        var vis_thresh = 5e-4;
        if (light_table.directional_count > 0u
            && dot(s.geom_n, light_table.sun_dir_radius.xyz) > 0.05
            && any(textureLoad(shadow_in, coord, 0).rgb > vec3<f32>(0.05)))
        {
            vis_thresh = 5e-3;
        }
        if (est_contrib >= vis_thresh) {
            curr.weight = est_contrib / chosen_pdf;
            // 2. Initial static visibility test removes occluded candidates before
            //    temporal/spatial reuse (dynamic body occlusion is verified in
            //    `main_spatial`'s final visibility ray).
            let light = light_table.lights[chosen_idx];
            if (!restir_trace_light_visibility_static(s.surf_pos, s.geom_n, light, rnd0.zw)) {
                curr.weight = 0.0;
            }
        }
    }

    // 3. Motion-vector temporal reuse with depth/normal disocclusion rejection & M-clamp.
    //    Skip 40 B of motion + previous-reservoir fetches when both current and
    //    the previous frame's 32x32 tile had zero active emissive lighting.
    let tile_coord = vec2<i32>(i32(gid.x >> 5u), i32(gid.y >> 5u));
    let prev_tile_active = textureLoad(di_active_tiles_in, tile_coord, 0).x != 0u;
    if (params.history_valid != 0u
        && restir.light_table_changed == 0u
        && (curr.weight > 0.0 || prev_tile_active))
    {
        let curr_uv = (vec2<f32>(coord) + vec2<f32>(0.5, 0.5))
            / vec2<f32>(f32(params.width), f32(params.height));
        let motion = textureLoad(motion_in, coord, 0).xy;
        let prev_uv = curr_uv + motion;

        if (all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv < vec2<f32>(1.0))) {
            let prev_w = max(params.prev_width, 1u);
            let prev_h = max(params.prev_height, 1u);
            let prev_coord = clamp(
                vec2<i32>(floor(prev_uv * vec2<f32>(f32(prev_w), f32(prev_h)))),
                vec2<i32>(0, 0),
                vec2<i32>(i32(prev_w) - 1, i32(prev_h) - 1),
            );
            let prev_idx = reservoir_index(prev_coord);
            var prev = reservoirs_in[prev_idx];
            let max_m = max(restir.max_temporal_m, 1u);
            prev.m = min(prev.m, max_m);

            // Skip reading 32 B previous-frame G-buffer texels when the previous
            // reservoir carries zero emissive energy and current is also empty.
            if (prev.m > 0u && (prev.weight > 0.0 || curr.weight > 0.0)) {
                let prev_pd = textureLoad(prev_pos_depth_in, prev_coord, 0);
                if (prev_pd.w > 0.0) {
                    let prev_nm = textureLoad(prev_normal_material_in, prev_coord, 0);
                    let prev_n = restir_safe_normal(prev_nm.xyz);
                    let curr_pd = textureLoad(pos_depth_in, coord, 0);
                    let curr_body_slot = unpack_gbuffer_body_slot(textureLoad(normal_material_in, coord, 0).w);
                    var expected_prev_rel = curr_pd.xyz + camera_delta_from_prev();
                    if (curr_body_slot != 0u) {
                        expected_prev_rel = dynamic_body_prev_pos_rel(curr_body_slot - 1u, curr_pd.xyz)
                            + camera_delta_from_prev();
                    }
                    let expected_prev_depth = length(expected_prev_rel);
                    let depth_rel = abs(prev_pd.w - expected_prev_depth) / max(expected_prev_depth, 0.5);

                    if (dot(s.geom_n, prev_n) > 0.9 && depth_rel < 0.08) {
                        let m_curr = f32(curr.m);
                        let m_prev = f32(prev.m);
                        let m_total = m_curr + m_prev;

                        let w_curr = m_curr * curr.target_pdf * curr.weight;
                        var p_prev_at_curr = 0.0;
                        if (prev.light_index != RESTIR_INVALID_LIGHT
                            && prev.light_index < light_table.emissive_count
                            && prev.weight > 0.0)
                        {
                            p_prev_at_curr = eval_target_pdf(s, prev.light_index);
                        }
                        let w_prev = m_prev * p_prev_at_curr * prev.weight;

                        let combined_w_sum = w_curr + w_prev;
                        var out_r = restir_empty_di_reservoir();
                        out_r.m = min(curr.m + prev.m, max_m);

                        if (combined_w_sum > 0.0) {
                            if (rnd1.x * combined_w_sum < w_prev) {
                                out_r.light_index = prev.light_index;
                                out_r.target_pdf = p_prev_at_curr;
                            } else {
                                out_r.light_index = curr.light_index;
                                out_r.target_pdf = curr.target_pdf;
                            }
                            if (out_r.target_pdf > 0.0) {
                                out_r.weight = combined_w_sum / (m_total * out_r.target_pdf);
                            }
                        }
                        reservoirs_out[out_idx] = out_r;
                        return out_r.weight > 0.0;
                    }
                }
            }
        }
    }

    reservoirs_out[out_idx] = curr;
    return curr.weight > 0.0;
}

fn run_spatial_and_resolve(gid: vec2<u32>, coord: vec2<i32>) {
    let out_idx = reservoir_index(coord);
    let pd = textureLoad(pos_depth_in, coord, 0);
    if (pd.w <= 0.0) {
        textureStore(di_out, coord, vec4<f32>(0.0));
        textureStore(surface_albedo_rough_out, coord, vec4<f32>(0.0));
        return;
    }
    let nm = textureLoad(normal_material_in, coord, 0);
    let material = unpack_gbuffer_material(nm.w);
    if (material == params.water_material_id && material_opacity_of(material) < 0.95) {
        textureStore(di_out, coord, vec4<f32>(0.0));
        textureStore(surface_albedo_rough_out, coord, vec4<f32>(0.0));
        return;
    }

    let geom_n = restir_safe_normal(nm.xyz);
    let surf_pos = camera_origin() + pd.xyz;
    let tile_coord = vec2<i32>(i32(gid.x >> 5u), i32(gid.y >> 5u));
    let has_emissives =
        textureLoad(di_active_tiles_in, tile_coord, 0).x != 0u
            && restir_emissives_in_hemisphere(surf_pos, geom_n);
    var lit = vec3<f32>(0.0);
    var has_sun = false;
    if (light_table.directional_count > 0u) {
        let l_sun = light_table.sun_dir_radius.xyz;
        // Perturbed procedural normals can deviate slightly from `geom_n`, so keep
        // a small grazing margin before skipping completely shadowed faces.
        if (dot(geom_n, l_sun) > -0.15) {
            lit = textureLoad(shadow_in, coord, 0).rgb;
            has_sun = any(lit > vec3<f32>(0.0));
        }
    }
    if (!has_sun && !has_emissives) {
        textureStore(di_out, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(surface_albedo_rough_out, coord, vec4<f32>(0.0));
        return;
    }

    let s = load_surface(coord);
    if (material_emission_of(material) == 0.0) {
        textureStore(
            surface_albedo_rough_out,
            coord,
            vec4<f32>(clamp(s.raw_albedo * 0.5, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(s.roughness, 0.02, 1.0)),
        );
    } else {
        textureStore(surface_albedo_rough_out, coord, vec4<f32>(0.0));
    }

    // 1. Directional sun/celestial direct illumination from unified light table
    //    modulated by the soft solar disc visibility mask (`shadow.wgsl`).
    var sun_direct = vec3<f32>(0.0);
    if (has_sun) {
        let l_sun = light_table.sun_dir_radius.xyz;
        let n_dot_l = max(dot(s.shade_n, l_sun), 0.0);
        if (n_dot_l > 0.0) {
            let brdf = restir_brdf(
                s.shade_n,
                s.v,
                l_sun,
                s.diffuse_albedo,
                s.roughness,
                s.f0,
            );
            sun_direct = brdf * light_table.sun_radiance_power.rgb * n_dot_l * lit;
        }
    }

    // 2. Spatial neighbour resampling over emissive voxel reservoirs using O(K)
    //    unbiased Pairwise MIS + normal/depth edge rejection + final S64 shadow ray.
    var emissive_direct = vec3<f32>(0.0);
    if (!has_emissives) {
        textureStore(di_out, coord, vec4<f32>(sun_direct, 1.0));
        return;
    }

    let r_c = reservoirs_in[out_idx];
    let rnd_sp = stbn_sample4(gid, params.frame_index, 6u);
    let rnd_vis = stbn_sample4(gid, params.frame_index, 7u);
    let taps = max(restir.spatial_taps, 1u);
    let max_m = max(restir.max_temporal_m, 1u);
    let m_c = f32(max(r_c.m, 1u));
    let limit = vec2<i32>(max(i32(params.width) - 1, 0), max(i32(params.height) - 1, 0));

    var w_sum = 0.0;
    var chosen_idx = RESTIR_INVALID_LIGHT;
    var chosen_pdf = 0.0;
    var valid_neighbors = 0u;
    var m_c_accum = 0.0;

    for (var k = 0u; k < taps; k += 1u) {
        let angle = (f32(k) + rnd_sp.x) * (6.28318530718 / f32(taps));
        let radius = sqrt(fract(rnd_sp.y + f32(k) * STBN_GOLDEN_RATIO)) * DI_SPATIAL_RADIUS_PX;
        let offset = vec2<i32>(
            i32(round(cos(angle) * radius)),
            i32(round(sin(angle) * radius)),
        );
        let q_coord = coord + offset;
        if (any(q_coord < vec2<i32>(0, 0)) || any(q_coord > limit) || all(q_coord == coord)) {
            continue;
        }
        let r_q = reservoirs_in[reservoir_index(q_coord)];
        if (r_q.m == 0u || (r_q.weight <= 0.0 && r_c.weight <= 0.0)) {
            continue;
        }
        let s_q = load_surface_fast(q_coord);
        if (!s_q.valid) {
            continue;
        }
        let depth_rel = abs(s_q.depth - s.depth) / max(s.depth, 0.5);
        if (dot(s.geom_n, s_q.geom_n) < 0.9 || depth_rel > 0.08) {
            continue;
        }

        valid_neighbors += 1u;
        let m_q = f32(min(r_q.m, max_m));

        // Canonical MIS contribution against neighbour q's domain.
        if (r_c.light_index != RESTIR_INVALID_LIGHT && r_c.target_pdf > 0.0 && r_c.weight > 0.0) {
            let p_q_yc = eval_target_pdf(s_q, r_c.light_index);
            let denom_c = m_c * r_c.target_pdf + m_q * p_q_yc;
            m_c_accum += select(1.0, (m_c * r_c.target_pdf) / denom_c, denom_c > 1e-12);
        } else {
            m_c_accum += 1.0;
        }

        // Neighbour q's sample shifted to centre c.
        if (r_q.light_index != RESTIR_INVALID_LIGHT
            && r_q.light_index < light_table.emissive_count
            && r_q.weight > 0.0
            && r_q.target_pdf > 0.0)
        {
            let p_c_yq = eval_target_pdf(s, r_q.light_index);
            if (p_c_yq > 0.0) {
                let denom_q = m_q * r_q.target_pdf + m_c * p_c_yq;
                let mis_q = select(0.0, (m_q * r_q.target_pdf) / denom_q, denom_q > 1e-12);
                let w_q = mis_q * p_c_yq * r_q.weight;
                w_sum += w_q;
                if (w_q > 0.0) {
                    let u_sel = fract(rnd_sp.z + f32(k + 1u) * STBN_GOLDEN_RATIO);
                    if (u_sel * w_sum < w_q) {
                        chosen_idx = r_q.light_index;
                        chosen_pdf = p_c_yq;
                    }
                }
            }
        }
    }

    var final_r = r_c;
    if (valid_neighbors > 0u) {
        if (r_c.light_index != RESTIR_INVALID_LIGHT && r_c.target_pdf > 0.0 && r_c.weight > 0.0) {
            let w_c = m_c_accum * r_c.target_pdf * r_c.weight;
            w_sum += w_c;
            if (w_c > 0.0 && rnd_sp.w * w_sum < w_c) {
                chosen_idx = r_c.light_index;
                chosen_pdf = r_c.target_pdf;
            }
        }

        final_r = restir_empty_di_reservoir();
        final_r.m = min(r_c.m, max_m);
        if (chosen_idx != RESTIR_INVALID_LIGHT && chosen_pdf > 0.0 && w_sum > 0.0) {
            final_r.light_index = chosen_idx;
            final_r.target_pdf = chosen_pdf;
            final_r.weight = (w_sum / f32(valid_neighbors)) / chosen_pdf;
        }
    }

    // 3. Final S64 shadow visibility ray (guards against spatial light bleeding
    //    and verifies dynamic/temporal visibility on the winning emissive light).
    if (final_r.light_index != RESTIR_INVALID_LIGHT
        && final_r.light_index < light_table.emissive_count
        && final_r.weight > 0.0)
    {
        let light = light_table.lights[final_r.light_index];
        let visible = restir_trace_light_visibility(s.surf_pos, s.geom_n, light, rnd_vis.xy);
        if (visible) {
            let contrib = restir_eval_emissive_radiance(
                s.surf_pos,
                s.geom_n,
                s.shade_n,
                s.v,
                s.diffuse_albedo,
                s.roughness,
                s.f0,
                light,
            );
            emissive_direct = contrib * final_r.weight;
        } else {
            final_r.weight = 0.0;
        }
    }

    reservoirs_out[out_idx] = final_r;
    textureStore(di_out, coord, vec4<f32>(sun_direct + emissive_direct, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn main_temporal(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    // Uniform control flow: populate the shared RIS candidate tile once per
    // 8x8 workgroup before any thread exits for viewport bounds.
    if (local_idx == 0u) {
        atomicStore(&wg_any_emissive, 0u);
    }
    let raw_cand = min(max(restir.initial_candidates, 1u), DI_MAX_SHARED_CANDIDATES);
    let cand_count = select(raw_cand, min(raw_cand, 4u), params.history_valid != 0u);
    if (local_idx < cand_count
        && light_table.emissive_count > 0u
        && light_table.total_emissive_power > 0.0)
    {
        let tile_u = stbn_scalar(wid.xy, params.frame_index, 4u);
        let u_light = fract((f32(local_idx) + tile_u) / f32(cand_count));
        let sampled = restir_sample_alias_entry(u_light);
        wg_di_indices[local_idx] = sampled.index;
        wg_di_lights[local_idx] = sampled.light;
    }
    workgroupBarrier();

    if (gid.x < params.width && gid.y < params.height) {
        let coord = vec2<i32>(i32(gid.x), i32(gid.y));
        if (run_initial_temporal(gid.xy, coord)) {
            atomicStore(&wg_any_emissive, 1u);
        }
    }
    workgroupBarrier();
    if (local_idx == 0u && atomicLoad(&wg_any_emissive) != 0u) {
        let tiles_x = i32((params.width + 31u) >> 5u);
        let tiles_y = i32((params.height + 31u) >> 5u);
        let tx = i32(wid.x >> 2u);
        let ty = i32(wid.y >> 2u);
        for (var dy = -1; dy <= 1; dy += 1) {
            let ny = ty + dy;
            if (ny < 0 || ny >= tiles_y) {
                continue;
            }
            for (var dx = -1; dx <= 1; dx += 1) {
                let nx = tx + dx;
                if (nx < 0 || nx >= tiles_x) {
                    continue;
                }
                textureStore(di_active_tiles_out, vec2<i32>(nx, ny), vec4<u32>(1u, 0u, 0u, 0u));
            }
        }
    }
}

@compute @workgroup_size(8, 8, 1)
fn main_spatial(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    run_spatial_and_resolve(gid.xy, coord);
}
