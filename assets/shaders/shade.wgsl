// Direct and indirect shade resolve.
//
// Combines full-resolution ReSTIR DI (`di_in`, covering both directional sun
// and active emissive voxels with Cook-Torrance GGX BRDF and S64 visibility),
// denoised half-resolution ReSTIR GI (`gi_in`, edge-aware bilateral upsampled
// and modulated by voxel corner AO with zero fake unoccluded sky ambient),
// GGX VNDF + Kulla-Conty specular reflections (`reflect_in`), additive
// subsurface scattering (`sss_in`), seamless 3D triplanar procedural surface
// detail + POM (`procedural_tex.wgsl`), and HDR surface emission.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var normal_material_in: texture_2d<u32>;
@group(0) @binding(4) var di_in: texture_2d<f32>;
@group(0) @binding(5) var gi_in: texture_2d<f32>;
@group(0) @binding(6) var reflect_in: texture_2d<f32>;
@group(0) @binding(7) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var sss_in: texture_2d<f32>;
@group(0) @binding(9) var half_nd_in: texture_2d<f32>;
@group(0) @binding(10) var surface_albedo_rough_in: texture_2d<f32>;

//!include "common/camera.wgsl"
//!include "common/material.wgsl"
//!include "common/noise.wgsl"
//!include "common/brdf.wgsl"
//!include "procedural_tex.wgsl"

fn is_liquid_water(material: u32) -> bool {
    return material != 0u
        && material == params.water_material_id
        && material_opacity_of(material) < 0.95;
}

fn ao_occluder_weight(world: vec3<i32>, cache: ptr<function, ChunkCache>) -> f32 {
    let mat = sample_scene_cached_lod(world, cache, SCENE_LOD_L2).material;
    if (mat == 0u) {
        return 0.0;
    }
    let op = material_opacity_of(mat);
    if (op < 0.95) {
        return op * 0.35;
    }
    return 1.0;
}

fn corner_ao_term(side_a: f32, side_b: f32, corner: f32) -> f32 {
    let occ = select(side_a + side_b + corner, 3.0, side_a >= 0.99 && side_b >= 0.99);
    return mix(1.0, 0.72, occ / 3.0);
}

/// Smooth bilinear 4-corner voxel ambient occlusion using a single shared
/// `ChunkCache` across all eight face-plane neighbours. Transparent and porous
/// materials contribute reduced occlusion so foliage and glass never darken
/// adjacent ground like solid bricks.
fn voxel_ao(hit_voxel: vec3<i32>, surface_world: vec3<f32>, normal: vec3<f32>) -> f32 {
    let face_axis = vec3<i32>(
        i32(round(normal.x)),
        i32(round(normal.y)),
        i32(round(normal.z)),
    );
    var tangent_a = vec3<i32>(1, 0, 0);
    var tangent_b = vec3<i32>(0, 1, 0);
    var u = fract(surface_world.x);
    var v = fract(surface_world.y);
    if (face_axis.y != 0) {
        tangent_a = vec3<i32>(1, 0, 0);
        tangent_b = vec3<i32>(0, 0, 1);
        u = fract(surface_world.x);
        v = fract(surface_world.z);
    } else if (face_axis.x != 0) {
        tangent_a = vec3<i32>(0, 1, 0);
        tangent_b = vec3<i32>(0, 0, 1);
        u = fract(surface_world.y);
        v = fract(surface_world.z);
    }

    let root = hit_voxel + face_axis;
    var cache = empty_chunk_cache();
    let pa = ao_occluder_weight(root + tangent_a, &cache);
    let na = ao_occluder_weight(root - tangent_a, &cache);
    let pb = ao_occluder_weight(root + tangent_b, &cache);
    let nb = ao_occluder_weight(root - tangent_b, &cache);
    let pp = ao_occluder_weight(root + tangent_a + tangent_b, &cache);
    let pn = ao_occluder_weight(root + tangent_a - tangent_b, &cache);
    let np = ao_occluder_weight(root - tangent_a + tangent_b, &cache);
    let nn = ao_occluder_weight(root - tangent_a - tangent_b, &cache);

    let c00 = corner_ao_term(na, nb, nn);
    let c10 = corner_ao_term(pa, nb, pn);
    let c01 = corner_ao_term(na, pb, np);
    let c11 = corner_ao_term(pa, pb, pp);
    return mix(mix(c00, c10, u), mix(c01, c11, u), v);
}

fn safe_decode_normal(encoded: vec3<u32>) -> vec3<f32> {
    let n = decode_normal(encoded);
    let len = length(n);
    return select(vec3<f32>(0.0, 1.0, 0.0), n / len, len > 1e-4);
}

struct HalfLighting {
    gi: vec3<f32>,
    reflect: vec3<f32>,
    sss: vec3<f32>,
}

/// Unified edge-aware 4-tap bilateral upsample of GI, specular reflection, and
/// subsurface scattering using the packed 8 B/texel `half_nd_in` buffer once
/// instead of loading 384 B of full-res G-buffer texels three separate times.
fn upsample_half_lighting(
    coord: vec2<i32>,
    centre_depth: f32,
    centre_normal: vec3<f32>,
    need_reflect: bool,
    need_sss: bool,
) -> HalfLighting {
    let size = half_render_size(params.width, params.height);
    let half_limit = vec2<i32>(max(i32(size.x) - 1, 0), max(i32(size.y) - 1, 0));
    let lo = vec2<i32>(min(coord.x / 2, half_limit.x), min(coord.y / 2, half_limit.y));
    let hi = vec2<i32>(min(lo.x + 1, half_limit.x), min(lo.y + 1, half_limit.y));

    let taps = array<vec2<i32>, 4>(
        lo,
        vec2<i32>(hi.x, lo.y),
        vec2<i32>(lo.x, hi.y),
        hi,
    );

    var gi_acc = vec3<f32>(0.0);
    var refl_acc = vec3<f32>(0.0);
    var sss_acc = vec3<f32>(0.0);
    var weight_sum = 0.0;
    let inv_depth = 1.0 / max(centre_depth, 0.25);

    for (var i = 0u; i < 4u; i += 1u) {
        let half_tap = taps[i];
        let tap_nd = textureLoad(half_nd_in, half_tap, 0);
        if (tap_nd.w <= 0.0) {
            continue;
        }
        let n_dot = max(dot(centre_normal, tap_nd.xyz), 0.0);
        let n2 = n_dot * n_dot;
        let n4 = n2 * n2;
        let depth_rel = abs(tap_nd.w - centre_depth) * inv_depth;
        let w = (n4 * n4) * exp(-depth_rel * 12.0);
        if (w > 1e-4) {
            gi_acc += textureLoad(gi_in, half_tap, 0).rgb * w;
            if (need_reflect) {
                refl_acc += textureLoad(reflect_in, half_tap, 0).rgb * w;
            }
            if (need_sss) {
                sss_acc += textureLoad(sss_in, half_tap, 0).rgb * w;
            }
            weight_sum += w;
        }
    }
    if (weight_sum > 1e-4) {
        let inv_w = 1.0 / weight_sum;
        return HalfLighting(gi_acc * inv_w, refl_acc * inv_w, sss_acc * inv_w);
    }
    return HalfLighting(
        textureLoad(gi_in, lo, 0).rgb,
        select(vec3<f32>(0.0), textureLoad(reflect_in, lo, 0).rgb, need_reflect),
        select(vec3<f32>(0.0), textureLoad(sss_in, lo, 0).rgb, need_sss),
    );
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    if (pos_depth.w <= 0.0) {
        // Sky pixel — leave transparent for the atmosphere pass to fill in.
        textureStore(hdr_out, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let normal_material = textureLoad(normal_material_in, coord, 0);
    let material = unpack_gbuffer_material(normal_material.w);
    if (is_liquid_water(material)) {
        // Liquid water is fully shaded by `water.wgsl` (Fresnel reflection,
        // Snell seabed refraction, caustics, and Beer-Lambert absorption).
        textureStore(hdr_out, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let geometric = safe_decode_normal(normal_material.xyz);
    let body_slot = unpack_gbuffer_body_slot(normal_material.w);
    let is_dynamic = body_slot != 0u;

    let ray_dir = view_ray(jittered_screen_uv(gid.xy));
    let v = -ray_dir;
    let surface_world = camera_origin() + pos_depth.xyz;
    let voxel_pos = vec3<i32>(floor(surface_world - geometric * 0.01));

    let metallic = material_metallic_of(material);
    var albedo: vec3<f32>;
    var roughness: f32;
    let cached_ar = textureLoad(surface_albedo_rough_in, coord, 0);
    if (cached_ar.a > 0.0) {
        albedo = cached_ar.rgb * 2.0;
        roughness = cached_ar.a;
    } else if (is_dynamic) {
        let body = dynamic_bodies[body_slot - 1u];
        let local_hit = quat_rotate(body.inv_rotation, pos_depth.xyz - body.pos_rel_radius.xyz);
        let local_n = normalize(quat_rotate(body.inv_rotation, geometric));
        let local_v = normalize(quat_rotate(body.inv_rotation, v));
        let proc = evaluate_procedural_surface_ex(
            material,
            local_hit,
            local_n,
            local_v,
            pos_depth.w,
            false,
        );
        albedo = proc.albedo;
        roughness = proc.roughness;
    } else {
        let proc = evaluate_procedural_surface_ex(
            material,
            surface_world,
            geometric,
            v,
            pos_depth.w,
            false,
        );
        albedo = proc.albedo;
        roughness = proc.roughness;
    }
    // Metals have no diffuse lobe.
    let diffuse_albedo = albedo * (1.0 - metallic);
    let n_dot_v = max(dot(geometric, v), 1e-4);

    // Direct illumination resolved by ReSTIR DI (both sun/celestial lights and
    // active emissive voxels, with Cook-Torrance GGX BRDF and S64 visibility).
    let direct = textureLoad(di_in, coord, 0).rgb;

    // Voxel corner AO applies to near-field opaque static L2 geometry only;
    // porous foliage already resolves 3D micro-voxel self-shadowing, and
    // dynamic bodies / distant L1/L0 macro-voxels shade cleanly without it.
    var ao = 1.0;
    if (!is_dynamic && pos_depth.w <= 24.0 && !material_is_porous_foliage(material)) {
        let ao_fade = 1.0 - smoothstep(18.0, 24.0, pos_depth.w);
        ao = mix(1.0, voxel_ao(voxel_pos, surface_world, geometric), ao_fade);
    }

    // Unified half-resolution bilateral upsample for GI, specular reflections,
    // and subsurface scattering (reads 8 B/texel `half_nd_in` once per tap).
    let need_reflect = metallic > 0.0 || roughness < 0.5;
    let need_sss = material_subsurface_of(material) > 0.01;
    let half_lit = upsample_half_lighting(coord, pos_depth.w, geometric, need_reflect, need_sss);

    // Half-resolution ReSTIR GI (denoised) — zero fake unoccluded sky ambient so
    // sealed underground caves with zero emitters remain genuinely dark.
    let gi_irradiance = half_lit.gi;
    let gi = diffuse_albedo * gi_irradiance * ao;

    // GGX VNDF + Kulla-Conty specular reflections (already Fresnel-weighted,
    // energy-compensated, and gated to `metallic > 0 || roughness < 0.5` inside
    // `reflect.wgsl`), modulated only by Lagarde specular corner AO.
    let spec_ao = clamp(pow(n_dot_v + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
    let reflection = half_lit.reflect * spec_ao;

    // Subtle GI-gated grazing dielectric Fresnel sheen so sunlit grass, bark,
    // and stone edges catch natural rim scatter while sealed caves stay dark.
    let grazing = pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 5.0);
    let dielectric_sheen = (1.0 - metallic)
        * (1.0 - roughness)
        * (1.0 - roughness)
        * grazing
        * 0.14
        * gi_irradiance
        * spec_ao;

    // Half-resolution subsurface scattering (`sss.wgsl`, bilaterally upsampled).
    let sss = half_lit.sss;

    let emission = albedo * material_emission_of(material);

    textureStore(
        hdr_out,
        coord,
        vec4<f32>(direct + gi + reflection + dielectric_sheen + sss + emission, 1.0),
    );
}
