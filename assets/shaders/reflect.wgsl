// Half-resolution STBN-driven GGX VNDF importance-sampled specular reflections
// with Kulla-Conty energy compensation and tier-scaled 2-bounce specular chain.
//
// Spec 05 contract:
// - Triggered only when `metallic > 0.0 || roughness < 0.5` (matte dielectrics
//   like rough stone/dirt skip tracing completely).
// - Samples microfacet half-vector `H` from Heitz (2018) GGX VNDF driven by
//   128x128x64 STBN blue noise -> reflection ray `R = reflect(-V, H)`.
// - Weights single-scattering by `F_Schlick(V·H, F0) * (G2 / G1)` and adds
//   Kulla-Conty multi-scattering compensation `F_ms * (1 - E(N·V, r))` from the
//   32x32 `R16Float` LUT so rough conductors preserve furnace-test energy.
// - On `QualityTier::HIGH` (`params.reflection_bounces >= 2`), reflective bounce
//   hits trace a second GGX VNDF specular bounce so mirror-on-mirror and glossy
//   metal reflections carry secondary specular light and emission.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var normal_material_in: texture_2d<u32>;
@group(0) @binding(4) var reflect_out: texture_storage_2d<rgba16float, write>;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
//!include "common/material.wgsl"
//!include "common/noise.wgsl"
//!include "common/brdf.wgsl"
//!include "common/kulla_conty.wgsl"
//!include "common/importance_sample.wgsl"
//!include "common/stbn.wgsl"
//!include "procedural_tex.wgsl"

const REFL_MAX_DISTANCE: f32 = 96.0;
const REFL_BOUNCE2_MAX_DISTANCE: f32 = 48.0;
const REFL_SUN_RADIANCE: vec3<f32> = vec3<f32>(10.8, 9.8, 8.2);

/// Evaluate direct + ambient + emissive diffuse radiance leaving a reflected
/// hit surface (for bounce 1 or bounce 2).
fn shade_reflection_hit_diffuse(hit: RayHit, hit_world: vec3<f32>) -> vec3<f32> {
    let hit_n = normalize(vec3<f32>(hit.normal));
    let albedo = material_albedo_of(hit.material);
    let metallic = material_metallic_of(hit.material);
    let emission = material_emission_of(hit.material);

    let l = sun_dir();
    let n_dot_l = max(dot(hit_n, l), 0.0);
    var sun_vis = vec3<f32>(0.0);
    if (n_dot_l > 0.0) {
        sun_vis = trace_shadow_transmittance(hit_world + hit_n * 0.005, l, 48.0);
    }

    let diffuse_albedo = albedo * (1.0 - metallic);
    let direct = (diffuse_albedo * BRDF_INV_PI) * REFL_SUN_RADIANCE * sun_strength() * n_dot_l * sun_vis;

    // Gate ambient sky fill on local outward sky visibility so reflective
    // surfaces inside sealed underground caves never leak outdoor daylight.
    let sky_vis = trace_shadow_transmittance_coarse(hit_world + hit_n * 0.02, hit_n, 16.0);
    let sky_amb = sky_radiance_indirect(hit_n);
    let ground_amb = sky_radiance_indirect(vec3<f32>(hit_n.x, -abs(hit_n.y) - 0.2, hit_n.z)) * 0.35;
    let hemi = mix(ground_amb, sky_amb, clamp(0.5 + 0.5 * hit_n.y, 0.0, 1.0));
    let ambient = diffuse_albedo * hemi * sky_vis * 0.35;

    let emissive = albedo * emission;
    return direct + ambient + emissive;
}

/// Trace one reflection ray and return incoming radiance (optionally executing
/// a second GGX bounce on reflective hit surfaces when `allow_second_bounce`).
fn trace_reflection_radiance(
    origin: vec3<f32>,
    dir: vec3<f32>,
    max_dist: f32,
    allow_second_bounce: bool,
    pixel: vec2<u32>,
) -> vec3<f32> {
    let hit = trace_scene(origin, dir, max_dist);
    if (!hit.hit) {
        return sky_radiance_indirect(dir);
    }

    let hit_world = origin + dir * hit.distance;
    var radiance = shade_reflection_hit_diffuse(hit, hit_world);

    if (allow_second_bounce) {
        let hit_rough = material_roughness_of(hit.material);
        let hit_metal = material_metallic_of(hit.material);
        if (hit_metal > 0.0 || hit_rough < 0.5) {
            let hit_n = normalize(vec3<f32>(hit.normal));
            let hit_v = -dir;
            let hit_f0 = material_f0(hit.material);
            let u2 = stbn_vec2(pixel, params.frame_index, 3u);
            let s2 = sample_ggx_vndf(hit_n, hit_v, hit_rough, u2);
            let n2_dot_v2 = max(dot(hit_n, hit_v), 1e-4);

            // Second-bounce ray: trace sampled direction when above hemisphere,
            // or a hemisphere fallback for multi-scattering energy recovery.
            var bounce2_dir = s2.dir;
            if (dot(bounce2_dir, hit_n) <= 1e-4) {
                bounce2_dir = normalize(s2.dir - hit_n * (dot(s2.dir, hit_n) - 0.15));
            }
            let hit2 = trace_scene(hit_world + hit_n * 0.004, bounce2_dir, REFL_BOUNCE2_MAX_DISTANCE);
            var li2: vec3<f32>;
            if (hit2.hit) {
                let hit2_world = hit_world + hit_n * 0.004 + bounce2_dir * hit2.distance;
                li2 = shade_reflection_hit_diffuse(hit2, hit2_world);
            } else {
                li2 = sky_radiance_indirect(bounce2_dir);
            }

            let v2_dot_h2 = max(dot(hit_v, s2.h), 0.0);
            let f2 = F_Schlick(v2_dot_h2, hit_f0);
            let ss2 = f2 * s2.weight_g;
            let ms2 = kulla_conty_indirect_ms(n2_dot_v2, hit_rough, hit_f0);
            radiance += (ss2 + ms2) * li2;
        }
    }

    return radiance;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_size = half_render_size(params.width, params.height);
    if (gid.x >= out_size.x || gid.y >= out_size.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let max_xy = vec2<i32>(max(i32(params.width) - 1, 0), max(i32(params.height) - 1, 0));
    let read = clamp(vec2<i32>(coord.x * 2 + 1, coord.y * 2 + 1), vec2<i32>(0, 0), max_xy);

    let pos_depth = textureLoad(pos_depth_in, read, 0);
    if (pos_depth.w <= 0.0) {
        textureStore(reflect_out, coord, vec4<f32>(0.0));
        return;
    }

    let normal_material = textureLoad(normal_material_in, read, 0);
    let surface_material = unpack_gbuffer_material(normal_material.w);
    let body_slot = unpack_gbuffer_body_slot(normal_material.w);
    let roughness = material_roughness_of(surface_material);
    let metallic = material_metallic_of(surface_material);

    // The water pass traces its own wave-normal reflection.
    if ((surface_material == params.water_material_id && material_opacity_of(surface_material) < 0.95)
        || !(metallic > 0.0 || roughness < 0.5)) {
        textureStore(reflect_out, coord, vec4<f32>(0.0));
        return;
    }

    let geom_n = normalize(decode_normal(normal_material.xyz));
    let ray_dir = view_ray(jittered_screen_uv(vec2<u32>(u32(read.x), u32(read.y))));
    let v = -ray_dir;
    let surface_world = camera_origin() + pos_depth.xyz;

    // Match shading pass procedural normal perturbation so reflections stay
    // aligned with micro-surface geometry (body-local for dynamic VoxelBodies).
    var proc_n = geom_n;
    var eff_roughness = roughness;
    if (body_slot != 0u) {
        let body = dynamic_bodies[body_slot - 1u];
        let local_hit = quat_rotate(body.inv_rotation, pos_depth.xyz - body.pos_rel_radius.xyz);
        let local_n = normalize(quat_rotate(body.inv_rotation, geom_n));
        let local_v = normalize(quat_rotate(body.inv_rotation, v));
        let proc = evaluate_procedural_surface(
            surface_material,
            local_hit,
            local_n,
            local_v,
            pos_depth.w,
        );
        proc_n = normalize(quat_rotate(body.rotation, proc.normal));
        eff_roughness = proc.roughness;
    } else {
        let proc = evaluate_procedural_surface(
            surface_material,
            surface_world,
            geom_n,
            v,
            pos_depth.w,
        );
        proc_n = proc.normal;
        eff_roughness = proc.roughness;
    }
    let n = select(geom_n, proc_n, dot(proc_n, v) > 0.05);
    let f0 = material_f0(surface_material);

    // STBN-driven GGX VNDF importance sampling.
    let u = stbn_vec2(gid.xy, params.frame_index, 2u);
    let sample = sample_ggx_vndf(n, v, eff_roughness, u);
    let n_dot_v = max(dot(n, v), 1e-4);
    let v_dot_h = max(dot(v, sample.h), 0.0);
    let allow_second_bounce = params.reflection_bounces >= 2u;

    // Launch from the exact surface hit point biased slightly outward so the
    // reflection ray clears both static voxels and rotated dynamic bodies.
    let origin = surface_world + geom_n * max(0.015, pos_depth.w * 1e-4);

    // Ensure traced ray clears the geometric plane (when a rough VNDF sample
    // dips below the hemisphere, `sample.weight_g == 0` zeroes single-scattering
    // while a lifted upper-hemisphere ray supplies multi-scattering radiance).
    var trace_dir = sample.dir;
    var valid_ss = sample.weight_g > 0.0 && dot(sample.dir, geom_n) > 1e-4;
    if (!valid_ss) {
        let lifted = sample.dir - geom_n * (dot(sample.dir, geom_n) - 0.15);
        trace_dir = normalize(select(geom_n, lifted, length(lifted) > 1e-4));
    }

    let li = trace_reflection_radiance(
        origin,
        trace_dir,
        REFL_MAX_DISTANCE,
        allow_second_bounce,
        gid.xy,
    );

    let fresnel = F_Schlick(v_dot_h, f0);
    let single_scatter = select(vec3<f32>(0.0), fresnel * sample.weight_g, valid_ss);
    let multi_scatter = kulla_conty_indirect_ms(n_dot_v, eff_roughness, f0);
    let contribution = max((single_scatter + multi_scatter) * li, vec3<f32>(0.0));

    textureStore(reflect_out, coord, vec4<f32>(contribution, 1.0));
}
