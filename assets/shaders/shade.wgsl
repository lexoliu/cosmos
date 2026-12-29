// Direct and indirect shade resolve.
//
// Combines full-resolution ReSTIR DI (`di_in`, covering both directional sun
// and active emissive voxels with Cook-Torrance GGX BRDF and S64 visibility),
// denoised half-resolution ReSTIR GI (`gi_in`, edge-aware bilateral upsampled
// and modulated by voxel corner AO with zero fake unoccluded sky ambient),
// GGX VNDF + Kulla-Conty specular reflections (`reflect_in`), additive
// subsurface scattering (`sss_in`), seamless 3D triplanar procedural surface
// detail + POM (`procedural_tex.wgsl`), and HDR surface emission.

//!include "common/radiance.wgsl"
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
@group(0) @binding(10) var surface_in: texture_2d<u32>;
@group(0) @binding(11) var transport_in: texture_2d<f32>;

//!include "common/camera.wgsl"
//!include "common/material.wgsl"
//!include "common/noise.wgsl"
//!include "common/brdf.wgsl"

//!include "common/voxel_ao.wgsl"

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
    incidence: f32,
    need_gi: bool,
    need_reflect: bool,
    need_sss: bool,
) -> HalfLighting {
    let size = half_render_size(params.width, params.height);
    let half_limit = vec2<i32>(max(i32(size.x) - 1, 0), max(i32(size.y) - 1, 0));
    // The half-resolution passes sample full coordinates 2*h + 1.
    // Odd pixels coincide with a sample, even pixels lie halfway between.
    let lo = clamp((coord - vec2<i32>(1)) / 2, vec2<i32>(0), half_limit);
    let hi = min(coord / 2, half_limit);
    let span = hi - lo + vec2<i32>(1);

    var gi_acc = vec3<f32>(0.0);
    var refl_acc = vec3<f32>(0.0);
    var sss_acc = vec3<f32>(0.0);
    var weight_sum = 0.0;
    // Project the depth difference onto the surface normal. Neighbouring
    // rays on the same plane differ by at most the pixel diagonal, plus
    // half-float rounding of the stored ray length.
    let tolerance = pixel_radius_m(centre_depth) * 3.0 + centre_depth * 0.0005;

    for (var i = 0; i < span.x * span.y; i += 1) {
        let half_tap = lo + vec2<i32>(i % span.x, i / span.x);
        let tap_nd = textureLoad(half_nd_in, half_tap, 0);
        if (tap_nd.w <= 0.0) {
            continue;
        }
        let n_dot = max(dot(centre_normal, tap_nd.xyz), 0.0);
        let n2 = n_dot * n_dot;
        let n4 = n2 * n2;
        let separation = abs(tap_nd.w - centre_depth) * incidence;
        let w = (n4 * n4) * (1.0 - smoothstep(tolerance, 2.0 * tolerance, separation));
        if (w > 1e-4) {
            if (need_gi) {
                gi_acc += textureLoad(gi_in, half_tap, 0).rgb * w;
            }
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
        // Fade the last incompatible tap instead of amplifying a sliver of
        // background irradiance to full intensity at a silhouette.
        let inv_w = 1.0 / max(weight_sum, 0.25);
        return HalfLighting(gi_acc * inv_w, refl_acc * inv_w, sss_acc * inv_w);
    }
    // No compatible neighbour on this surface. Do not leak light through it.
    return HalfLighting(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    let submerged = (params.scene_flags & SCENE_SUBMERGED) != 0u;
    let normal_material = textureLoad(normal_material_in, coord, 0);
    let material = unpack_gbuffer_material(normal_material.w);
    // A medium exit includes the complete reflected and transmitted
    // paths. At the underwater range limit the eye sees only scatter.
    if ((submerged && (pos_depth.w <= 0.0 || material == 0u || crystal_boundary(normal_material.w)))
        || is_liquid_water(material)) {
        textureStore(hdr_out, coord, textureLoad(transport_in, coord, 0));
        return;
    }
    if (pos_depth.w <= 0.0) {
        textureStore(hdr_out, coord, vec4<f32>(0.0));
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
    let surface = unpack_surface(textureLoad(surface_in, coord, 0).xy);
    let albedo = surface.color;
    let roughness = surface.roughness;
    let n_dot_v = max(dot(surface.normal, v), 1e-4);
    let f0 = primary_f0(material, albedo);
    let diffuse_albedo = surface_diffuse(normal_material.w, albedo, metallic) * (1.0 - fresnel_avg(f0));

    // Direct illumination resolved by ReSTIR DI (both sun/celestial lights and
    // active emissive voxels, with Cook-Torrance GGX BRDF and S64 visibility).
    let direct = textureLoad(di_in, coord, 0).rgb;

    let ao = contact_visibility(voxel_pos, surface_world, geometric, pos_depth.w, material, is_dynamic);

    // Unified half-resolution bilateral upsample for GI, specular reflections,
    // and subsurface scattering (reads 8 B/texel `half_nd_in` once per tap).
    let crystal = crystal_boundary(normal_material.w);
    let need_gi = any(diffuse_albedo > vec3<f32>(0.0));
    let need_reflect = !submerged && traces_reflection(metallic, roughness, crystal);
    let need_sss = !submerged && material_subsurface_of(material) > 0.01 && !crystal;
    let half_lit = upsample_half_lighting(coord, pos_depth.w, geometric, abs(dot(geometric, v)),
                                         need_gi, need_reflect, need_sss);

    // Half-resolution ReSTIR GI (denoised) — zero fake unoccluded sky ambient so
    // sealed underground caves with zero emitters remain genuinely dark.
    let gi_irradiance = half_lit.gi;
    let gi = diffuse_albedo * gi_irradiance * ao;
    if (submerged) {
        // Only the local light at the bed still needs to traverse the
        // eye segment. Water already integrated the refracted sun, the
        // bed's emission and the in-scattered radiance along that ray.
        let beam = textureLoad(transport_in, coord, 0).rgb;
        let local = (direct + gi) * exp(-water_extinction() * pos_depth.w);
        textureStore(hdr_out, coord, vec4<f32>(half_radiance(beam + local), 1.0));
        return;
    }

    // GGX VNDF + Kulla-Conty specular reflections (already Fresnel-weighted,
    // energy-compensated in `reflect.wgsl`), modulated by specular corner AO.
    let spec_ao = clamp(pow(n_dot_v + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
    let reflection = half_lit.reflect * spec_ao;

    // Half-resolution subsurface scattering (`sss.wgsl`, bilaterally upsampled).
    let sss = half_lit.sss;

    let emission = albedo * material_emission_of(material);

    var color = direct + gi + reflection + sss + emission;
    if (crystal) {
        color += textureLoad(transport_in, coord, 0).rgb;
    }
    textureStore(hdr_out, coord, vec4<f32>(half_radiance(color), 1.0));
}
