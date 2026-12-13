// Subsurface scattering (SSS) pass for translucent materials (ice, leaves,
// wax, water, thin stone).
//
// Spec 05 contract:
// - Triggered only when `OpticalProps.subsurface > 0`.
// - Marches inward along `-N` through the S64 voxel hierarchy to measure
//   same-material thickness (in metres) and detect back-face exit into air.
// - Applies Beer-Lambert volumetric attenuation `exp(-thickness * absorption)`,
//   `subsurface_color`, and `wrap_diffuse(N, L, w) = max(0, (N·L + w) / (1 + w))^2`
//   together with backlit forward transmission when sunlight illuminates the
//   opposite face of a thin slab.
// - Added to the HDR radiance buffer in `shade.wgsl`.

//!include "common/types.wgsl"

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/scene.wgsl"
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var normal_material_in: texture_2d<u32>;
@group(0) @binding(4) var sss_out: texture_storage_2d<rgba16float, write>;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"
//!include "common/material.wgsl"

const SSS_SUN_RADIANCE: vec3<f32> = vec3<f32>(10.8, 9.8, 8.2);
const SSS_MAX_THICKNESS_M: f32 = 8.0;
const SSS_MAX_STEPS: u32 = 16u;

/// Spec 05 wrap diffuse lighting: `max(0, (dot(N, L) + w) / (1 + w))^2`.
fn wrap_diffuse(n: vec3<f32>, l: vec3<f32>, w: f32) -> f32 {
    let wrapped = max(0.0, (dot(n, l) + w) / (1.0 + w));
    return wrapped * wrapped;
}

struct ThicknessResult {
    /// Traversed distance through the same translucent medium, in metres.
    thickness_m: f32,
    /// True when the inward `-N` ray exited into empty air within the max depth.
    exited_to_air: bool,
    /// World-space position just outside the back face when `exited_to_air`.
    exit_pos: vec3<f32>,
}

/// Measure translucent medium thickness by marching inward along `-N` through
/// the S64 voxel scene, counting consecutive same-material voxels traversed.
fn measure_inward_thickness(
    start_world: vec3<f32>,
    geom_n: vec3<f32>,
    material: u32,
) -> ThicknessResult {
    let inward = -geom_n;
    let step_sign = vec3<i32>(axis_sign(inward.x), axis_sign(inward.y), axis_sign(inward.z));
    let origin = start_world + inward * 0.002;

    var t = 0.0;
    var cache = empty_chunk_cache();

    for (var i = 0u; i < SSS_MAX_STEPS; i += 1u) {
        let probe = origin + inward * (t + 1e-3);
        let voxel = vec3<i32>(floor(probe));
        let sample = sample_scene_cached_lod(voxel, &cache, SCENE_LOD_L2);

        if (sample.material == 0u) {
            return ThicknessResult(max(t, 0.05), true, origin + inward * (t + 0.01));
        }
        if (sample.material != material) {
            // Hit a different opaque backing material — no back-face exit.
            return ThicknessResult(max(t, 0.05), false, origin + inward * t);
        }

        // Advance to the next voxel boundary along `inward`.
        var t_next = SSS_MAX_THICKNESS_M + 1.0;
        if (abs(inward.x) > 1e-5) {
            let bound = select(f32(voxel.x), f32(voxel.x + 1), step_sign.x > 0);
            t_next = min(t_next, (bound - origin.x) / inward.x);
        }
        if (abs(inward.y) > 1e-5) {
            let bound = select(f32(voxel.y), f32(voxel.y + 1), step_sign.y > 0);
            t_next = min(t_next, (bound - origin.y) / inward.y);
        }
        if (abs(inward.z) > 1e-5) {
            let bound = select(f32(voxel.z), f32(voxel.z + 1), step_sign.z > 0);
            t_next = min(t_next, (bound - origin.z) / inward.z);
        }

        t = max(t_next, t + 0.25);
        if (t >= SSS_MAX_THICKNESS_M) {
            break;
        }
    }

    return ThicknessResult(SSS_MAX_THICKNESS_M, false, origin + inward * SSS_MAX_THICKNESS_M);
}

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
    let material = normal_material.w;
    let subsurface = material_subsurface_of(material);
    if (subsurface <= 1e-4) {
        textureStore(sss_out, coord, vec4<f32>(0.0));
        return;
    }

    let geom_n = normalize(decode_normal(normal_material.xyz));
    let ray_dir = view_ray(jittered_screen_uv(gid.xy));
    let v = -ray_dir;
    let surface_world = camera_origin() + ray_dir * pos_depth.w;

    let absorption = material_absorption_of(material);
    let sss_color = material_subsurface_color_of(material);
    let l = sun_dir();

    // Measure inward `-N` thickness via S64 traversal and evaluate Beer-Lambert
    // volumetric transmittance `exp(-thickness * absorption)`.
    let thick = measure_inward_thickness(surface_world, geom_n, material);
    let transmittance = exp(-thick.thickness_m * absorption);

    // Front/edge wrap diffuse scattering (wraps around edges past dot(N, L) = 0).
    let front_wrap = wrap_diffuse(geom_n, l, subsurface);
    var front_sun_vis = 0.0;
    if (front_wrap > 1e-4) {
        let shadow_hit = trace_scene(surface_world + geom_n * 0.005, l, 64.0);
        front_sun_vis = select(1.0, 0.0, shadow_hit.hit);
    }

    // Backlit transmission when the inward `-N` ray exited into open air on the
    // far side of the slab and sunlight reaches that back face.
    var back_term = 0.0;
    if (thick.exited_to_air) {
        let back_wrap = wrap_diffuse(-geom_n, l, subsurface);
        let h_back = normalize(l + geom_n * 0.25);
        let forward_lobe = pow(clamp(dot(v, -h_back), 0.0, 1.0), 2.5);
        let back_drive = back_wrap * 0.65 + forward_lobe * max(dot(-geom_n, l) + subsurface, 0.0) * 0.45;
        if (back_drive > 1e-4) {
            let back_shadow = trace_scene(thick.exit_pos, l, 64.0);
            let back_vis = select(1.0, 0.0, back_shadow.hit);
            back_term = back_drive * back_vis;
        }
    }

    let sun_irradiance = SSS_SUN_RADIANCE * sun_strength();
    let sss_direct = sss_color
        * subsurface
        * transmittance
        * (front_wrap * front_sun_vis * 0.35 + back_term * 0.85)
        * sun_irradiance;

    // Diffuse sky transmittance through thin edges/leaves even when shadowed.
    let sky_back = sky_radiance_indirect(-geom_n);
    let back_ambient_scale = select(0.10, 0.45, thick.exited_to_air);
    let sss_ambient = sss_color * subsurface * transmittance * sky_back * back_ambient_scale;

    textureStore(sss_out, coord, vec4<f32>(max(sss_direct + sss_ambient, vec3<f32>(0.0)), 1.0));
}
