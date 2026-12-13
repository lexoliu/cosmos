// Direct and indirect lighting resolve.
//
// Reads the G-buffer, shadow mask, denoised GI, GGX/Kulla-Conty reflections,
// and subsurface scattering buffer, evaluates seamless 3D triplanar procedural
// surface detail + POM + normal perturbation, and resolves Cook-Torrance GGX +
// Kulla-Conty multi-scattering into the linear HDR intermediate buffer.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var normal_material_in: texture_2d<u32>;
@group(0) @binding(4) var shadow_in: texture_2d<f32>;
@group(0) @binding(5) var gi_in: texture_2d<f32>;
@group(0) @binding(6) var reflect_in: texture_2d<f32>;
@group(0) @binding(7) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var sss_in: texture_2d<f32>;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
//!include "common/material.wgsl"
//!include "common/brdf.wgsl"
//!include "procedural_tex.wgsl"

/// Direct solar irradiance, in the same arbitrary units as the sky in
/// `common/sky.wgsl`.
const SUN_RADIANCE: vec3<f32> = vec3<f32>(10.8, 9.8, 8.2);

/// Corner ambient occlusion: count occupied neighbours around the hit face.
fn voxel_ao(hit_voxel: vec3<i32>, normal: vec3<f32>) -> f32 {
    let face_axis = vec3<i32>(
        i32(round(normal.x)),
        i32(round(normal.y)),
        i32(round(normal.z)),
    );
    var tangent_a = vec3<i32>(1, 0, 0);
    var tangent_b = vec3<i32>(0, 1, 0);
    if (face_axis.y != 0) {
        tangent_a = vec3<i32>(1, 0, 0);
        tangent_b = vec3<i32>(0, 0, 1);
    } else if (face_axis.x != 0) {
        tangent_a = vec3<i32>(0, 1, 0);
        tangent_b = vec3<i32>(0, 0, 1);
    }

    let root = hit_voxel + face_axis;
    var occupied: i32 = 0;
    if (voxel_occupied(root + tangent_a)) { occupied += 1; }
    if (voxel_occupied(root - tangent_a)) { occupied += 1; }
    if (voxel_occupied(root + tangent_b)) { occupied += 1; }
    if (voxel_occupied(root - tangent_b)) { occupied += 1; }
    if (voxel_occupied(root + tangent_a + tangent_b)) { occupied += 1; }
    if (voxel_occupied(root + tangent_a - tangent_b)) { occupied += 1; }
    if (voxel_occupied(root - tangent_a + tangent_b)) { occupied += 1; }
    if (voxel_occupied(root - tangent_a - tangent_b)) { occupied += 1; }
    return mix(1.0, 0.55, f32(occupied) / 8.0);
}

/// Bilinear-ish 4-tap upsample of a half-resolution buffer within the active
/// DRS sub-viewport.
fn upsample_half(tex: texture_2d<f32>, coord: vec2<i32>) -> vec3<f32> {
    let size = half_render_size(params.width, params.height);
    let limit = vec2<i32>(max(i32(size.x) - 1, 0), max(i32(size.y) - 1, 0));
    let lo = vec2<i32>(min(coord.x / 2, limit.x), min(coord.y / 2, limit.y));
    let hi = vec2<i32>(min(lo.x + 1, limit.x), min(lo.y + 1, limit.y));
    let a = textureLoad(tex, lo, 0).rgb;
    let b = textureLoad(tex, vec2<i32>(hi.x, lo.y), 0).rgb;
    let c = textureLoad(tex, vec2<i32>(lo.x, hi.y), 0).rgb;
    let d = textureLoad(tex, hi, 0).rgb;
    return (a + b + c + d) * 0.25;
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
    let geometric = normalize(decode_normal(normal_material.xyz));
    let material = normal_material.w;

    // Reconstruct exact sub-voxel world hit point and view direction so 3D
    // triplanar procedural textures, POM, and normal perturbation vary smoothly
    // across every pixel of every voxel face.
    let ray_dir = view_ray(jittered_screen_uv(gid.xy));
    let v = -ray_dir;
    let surface_world = camera_origin() + ray_dir * pos_depth.w;
    // `pos_depth.xyz` holds `(hit.voxel + 0.5) - camera_origin()`, so `floor`
    // recovers the exact integer hit voxel coordinate for corner AO.
    let voxel_pos = vec3<i32>(floor(camera_origin() + pos_depth.xyz));

    let metallic = material_metallic_of(material);
    let f0 = material_f0(material);

    let proc = evaluate_procedural_surface(
        material,
        surface_world,
        geometric,
        v,
        pos_depth.w,
    );
    let albedo = proc.albedo;
    let roughness = proc.roughness;
    let n = proc.normal;
    // Metals have no diffuse lobe.
    let diffuse_albedo = albedo * (1.0 - metallic);

    let l = sun_dir();
    let h = normalize(l + v);
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 1e-4);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);

    let lit = textureLoad(shadow_in, coord, 0).r;
    let sun = SUN_RADIANCE * sun_strength() * n_dot_l * lit;

    // Direct sun: energy-conserving Cook-Torrance GGX + Kulla-Conty multi-scatter.
    let fresnel = F_Schlick(v_dot_h, f0);
    let spec_ss = fresnel
        * D_GGX(n_dot_h, roughness)
        * visibility_smith(max(n_dot_l, 1e-4), n_dot_v, roughness);
    let spec_ms = kulla_conty_direct_ms(n_dot_v, max(n_dot_l, 1e-4), roughness, f0);
    let kd = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
    let direct = (kd * albedo * BRDF_INV_PI + spec_ss + spec_ms) * sun;

    // Hemisphere ambient with near-field voxel corner AO.
    let ao = select(1.0, voxel_ao(voxel_pos, geometric), pos_depth.w <= 256.0);
    let sky_ambient = sky_radiance_indirect(n);
    let ground_ambient = sky_radiance_indirect(vec3<f32>(n.x, -abs(n.y) - 0.2, n.z)) * 0.35;
    let hemisphere = mix(ground_ambient, sky_ambient, clamp(0.5 + 0.5 * n.y, 0.0, 1.0));
    let ambient = diffuse_albedo * hemisphere * ao * 0.35;

    // Denoised GI, GGX+Kulla-Conty reflections (already Fresnel- and
    // Kulla-Conty-weighted in `reflect.wgsl`), and additive subsurface scattering.
    let gi = diffuse_albedo * upsample_half(gi_in, coord) * ao * 0.85;
    let spec_ao = clamp(pow(n_dot_v + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
    let reflection = upsample_half(reflect_in, coord) * spec_ao;
    let sss = textureLoad(sss_in, coord, 0).rgb;

    let emission = albedo * material_emission_of(material);

    textureStore(
        hdr_out,
        coord,
        vec4<f32>(direct + ambient + gi + reflection + sss + emission, 1.0),
    );
}
