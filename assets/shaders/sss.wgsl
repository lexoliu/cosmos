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

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
//!include "common/material.wgsl"
//!include "common/sss.wgsl"

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    if (pos_depth.w <= 0.0) {
        textureStore(sss_out, coord, vec4<f32>(0.0));
        return;
    }

    let normal_material = textureLoad(normal_material_in, coord, 0);
    let material = unpack_gbuffer_material(normal_material.w);
    if (
        material_subsurface_of(material) <= 1e-4
            || (material == params.water_material_id && material_opacity_of(material) < 0.95)
    ) {
        textureStore(sss_out, coord, vec4<f32>(0.0));
        return;
    }

    let geom_n = normalize(decode_normal(normal_material.xyz));
    let ray_dir = view_ray(jittered_screen_uv(gid.xy));
    let v = -ray_dir;
    let surface_world = camera_origin() + pos_depth.xyz;

    let sss = evaluate_sss(surface_world, geom_n, v, material);
    textureStore(sss_out, coord, vec4<f32>(sss, 1.0));
}
