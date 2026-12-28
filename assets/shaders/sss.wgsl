// Subsurface scattering (SSS) pass for translucent materials (ice, leaves,
// wax, water, thin stone).
//
// Dispatches the shared inward `-N` S64 thickness + Beer-Lambert + wrap-diffuse
// transport model (`common/sss.wgsl`) per G-buffer pixel and writes additive
// linear-HDR radiance consumed by `shade.wgsl`.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var normal_material_in: texture_2d<u32>;
@group(0) @binding(4) var sss_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var shadow_in: texture_2d<f32>;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
//!include "common/noise.wgsl"
@group(0) @binding(19) var<uniform> atmo: AtmosphereParams;
@group(0) @binding(20) var linear_sampler: sampler;
//!include "common/cloud_projection.wgsl"
//!include "common/cloud_light.wgsl"
//!include "common/material.wgsl"
//!include "common/sss.wgsl"

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_u = half_render_size(params.width, params.height);
    if (gid.x >= half_u.x || gid.y >= half_u.y) {
        return;
    }
    let out_coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let full_limit = vec2<i32>(max(i32(params.width) - 1, 0), max(i32(params.height) - 1, 0));
    let coord = clamp(out_coord * 2 + vec2<i32>(1, 1), vec2<i32>(0, 0), full_limit);

    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    if (pos_depth.w <= 0.0) {
        textureStore(sss_out, out_coord, vec4<f32>(0.0));
        return;
    }

    let normal_material = textureLoad(normal_material_in, coord, 0);
    let material = unpack_gbuffer_material(normal_material.w);
    if (
        material_subsurface_of(material) <= 1e-4
            || is_liquid_water(material) || crystal_boundary(normal_material.w)
    ) {
        textureStore(sss_out, out_coord, vec4<f32>(0.0));
        return;
    }

    let geom_n = normalize(decode_normal(normal_material.xyz));
    let ray_dir = view_ray(jittered_screen_uv(vec2<u32>(coord)));
    let v = -ray_dir;
    let surface_world = camera_origin() + pos_depth.xyz;

    let known_sun_vis = textureLoad(shadow_in, coord, 0).rgb;
    let body_index = unpack_gbuffer_body_slot(normal_material.w) - 1u;
    let sss = evaluate_sss_with_sun_vis(surface_world, geom_n, v, material, body_index, true, known_sun_vis);
    textureStore(sss_out, out_coord, vec4<f32>(sss, 1.0));
}
