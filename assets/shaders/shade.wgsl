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

//!include "common/camera.wgsl"
//!include "common/material.wgsl"
//!include "common/noise.wgsl"
//!include "common/brdf.wgsl"
//!include "procedural_tex.wgsl"

fn ao_occluder_weight(world: vec3<i32>) -> f32 {
    let mat = sample_scene(world).material;
    if (mat == 0u) {
        return 0.0;
    }
    let op = material_opacity_of(mat);
    if (op < 0.95) {
        return op * 0.35;
    }
    return 1.0;
}

/// Corner ambient occlusion: count occupied neighbours around the hit face.
///
/// Eight traversal queries per shaded pixel, affordable because `sample_scene`
/// is a hash lookup plus bit tests. Transparent and porous materials contribute
/// reduced occlusion so foliage and glass never darken adjacent ground like bricks.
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
    var occupied = 0.0;
    occupied += ao_occluder_weight(root + tangent_a);
    occupied += ao_occluder_weight(root - tangent_a);
    occupied += ao_occluder_weight(root + tangent_b);
    occupied += ao_occluder_weight(root - tangent_b);
    occupied += ao_occluder_weight(root + tangent_a + tangent_b);
    occupied += ao_occluder_weight(root + tangent_a - tangent_b);
    occupied += ao_occluder_weight(root - tangent_a + tangent_b);
    occupied += ao_occluder_weight(root - tangent_a - tangent_b);
    return mix(1.0, 0.55, occupied / 8.0);
}

fn safe_decode_normal(encoded: vec3<u32>) -> vec3<f32> {
    let n = decode_normal(encoded);
    let len = length(n);
    return select(vec3<f32>(0.0, 1.0, 0.0), n / len, len > 1e-4);
}

/// Edge-aware bilateral 4-tap upsample of a half-resolution lighting buffer
/// within the active DRS sub-viewport. Prevents indirect radiance from bleeding
/// across normal or depth discontinuities.
fn upsample_half_bilateral(
    tex: texture_2d<f32>,
    coord: vec2<i32>,
    centre_depth: f32,
    centre_normal: vec3<f32>,
) -> vec3<f32> {
    let size = half_render_size(params.width, params.height);
    let half_limit = vec2<i32>(max(i32(size.x) - 1, 0), max(i32(size.y) - 1, 0));
    let full_limit = vec2<i32>(max(i32(params.width) - 1, 0), max(i32(params.height) - 1, 0));
    let lo = vec2<i32>(min(coord.x / 2, half_limit.x), min(coord.y / 2, half_limit.y));
    let hi = vec2<i32>(min(lo.x + 1, half_limit.x), min(lo.y + 1, half_limit.y));

    let taps = array<vec2<i32>, 4>(
        lo,
        vec2<i32>(hi.x, lo.y),
        vec2<i32>(lo.x, hi.y),
        hi,
    );

    var accum = vec3<f32>(0.0);
    var weight_sum = 0.0;
    for (var i = 0u; i < 4u; i += 1u) {
        let half_tap = taps[i];
        let full_tap = clamp(half_tap * 2 + vec2<i32>(1, 1), vec2<i32>(0, 0), full_limit);
        let tap_pd = textureLoad(pos_depth_in, full_tap, 0);
        if (tap_pd.w <= 0.0) {
            continue;
        }
        let tap_n = safe_decode_normal(textureLoad(normal_material_in, full_tap, 0).xyz);
        let n_dot = max(dot(centre_normal, tap_n), 0.0);
        let depth_rel = abs(tap_pd.w - centre_depth) / max(centre_depth, 0.25);
        let w = pow(n_dot, 8.0) * exp(-depth_rel * 12.0);
        if (w > 1e-4) {
            accum += textureLoad(tex, half_tap, 0).rgb * w;
            weight_sum += w;
        }
    }
    if (weight_sum > 1e-4) {
        return accum / weight_sum;
    }
    return textureLoad(tex, lo, 0).rgb;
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
    let geometric = safe_decode_normal(normal_material.xyz);
    let material = unpack_gbuffer_material(normal_material.w);
    let body_slot = unpack_gbuffer_body_slot(normal_material.w);
    let is_dynamic = body_slot != 0u;

    let ray_dir = view_ray(jittered_screen_uv(gid.xy));
    let v = -ray_dir;
    let surface_world = camera_origin() + pos_depth.xyz;
    let voxel_pos = vec3<i32>(floor(surface_world - geometric * 0.01));

    let metallic = material_metallic_of(material);
    var albedo: vec3<f32>;
    var roughness: f32;
    var n: vec3<f32>;
    if (is_dynamic) {
        let body = dynamic_bodies[body_slot - 1u];
        let local_hit = quat_rotate(body.inv_rotation, pos_depth.xyz - body.pos_rel_radius.xyz);
        let local_n = normalize(quat_rotate(body.inv_rotation, geometric));
        let local_v = normalize(quat_rotate(body.inv_rotation, v));
        let proc = evaluate_procedural_surface(
            material,
            local_hit,
            local_n,
            local_v,
            pos_depth.w,
        );
        albedo = proc.albedo;
        roughness = proc.roughness;
        n = normalize(quat_rotate(body.rotation, proc.normal));
    } else {
        let proc = evaluate_procedural_surface(
            material,
            surface_world,
            geometric,
            v,
            pos_depth.w,
        );
        albedo = proc.albedo;
        roughness = proc.roughness;
        n = proc.normal;
    }
    // Metals have no diffuse lobe.
    let diffuse_albedo = albedo * (1.0 - metallic);
    let n_dot_v = max(dot(n, v), 1e-4);

    // Direct illumination resolved by ReSTIR DI (both sun/celestial lights and
    // active emissive voxels, with Cook-Torrance GGX BRDF and S64 visibility).
    let direct = textureLoad(di_in, coord, 0).rgb;

    // Voxel corner AO applies to near-field opaque static L2 geometry only;
    // porous foliage already resolves 3D micro-voxel self-shadowing, and
    // dynamic bodies / distant L1/L0 macro-voxels shade cleanly without it.
    let ao = select(
        1.0,
        voxel_ao(voxel_pos, geometric),
        !is_dynamic && pos_depth.w <= 256.0 && !material_is_porous_foliage(material),
    );

    // Half-resolution ReSTIR GI (denoised) — zero fake unoccluded sky ambient so
    // sealed underground caves with zero emitters remain genuinely dark.
    let gi_irradiance = upsample_half_bilateral(gi_in, coord, pos_depth.w, geometric);
    let gi = diffuse_albedo * gi_irradiance * ao;

    // GGX VNDF + Kulla-Conty specular reflections (already Fresnel-weighted,
    // energy-compensated, and gated to `metallic > 0 || roughness < 0.5` inside
    // `reflect.wgsl`), modulated only by Lagarde specular corner AO.
    let spec_ao = clamp(pow(n_dot_v + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
    let reflection = upsample_half_bilateral(reflect_in, coord, pos_depth.w, geometric) * spec_ao;

    // Additive subsurface scattering (`sss.wgsl`, zero when `subsurface == 0`).
    let sss = textureLoad(sss_in, coord, 0).rgb;

    let emission = albedo * material_emission_of(material);

    textureStore(
        hdr_out,
        coord,
        vec4<f32>(direct + gi + reflection + sss + emission, 1.0),
    );
}
