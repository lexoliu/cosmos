// Shared inward S64 subsurface scattering (SSS) transport model.
//
// Reused identically by both the real-time `sss.wgsl` compute pass and the
// `REFERENCE_MODE` compute path tracer (`reference_pathtrace.wgsl`) per
// Spec 05:
// - Gated on `OpticalProps.subsurface > 0`.
// - Marches inward along `-N` through the S64 voxel hierarchy to measure
//   same-material thickness (in metres) and detect back-face exit into air.
// - Applies Beer-Lambert volumetric attenuation `exp(-thickness * absorption)`,
//   `subsurface_color`, and `wrap_diffuse(N, L, w) = max(0, (N·L + w) / (1 + w))^2`
//   together with backlit forward transmission when sunlight illuminates the
//   opposite face of a thin slab.
//
// Callers must include `common/scene.wgsl`, `common/camera.wgsl`,
// `common/sky.wgsl`, and `common/material.wgsl` before this module.

const SSS_INV_PI: f32 = 0.31830988618;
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
    let inv_inward = vec3<f32>(
        select(0.0, 1.0 / inward.x, abs(inward.x) > 1e-5),
        select(0.0, 1.0 / inward.y, abs(inward.y) > 1e-5),
        select(0.0, 1.0 / inward.z, abs(inward.z) > 1e-5),
    );
    let origin = start_world + inward * 0.002;

    let is_foliage = material_is_porous_foliage(material);
    let max_steps = select(SSS_MAX_STEPS, 4u, is_foliage);
    let max_dist = select(SSS_MAX_THICKNESS_M, 2.5, is_foliage);

    var t = 0.0;
    var cache = empty_chunk_cache();

    for (var i = 0u; i < max_steps; i += 1u) {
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

        // Advance to the next voxel boundary along `inward` using precomputed inverse direction.
        var t_next = max_dist + 1.0;
        if (abs(inward.x) > 1e-5) {
            let bound = select(f32(voxel.x), f32(voxel.x + 1), step_sign.x > 0);
            t_next = min(t_next, (bound - origin.x) * inv_inward.x);
        }
        if (abs(inward.y) > 1e-5) {
            let bound = select(f32(voxel.y), f32(voxel.y + 1), step_sign.y > 0);
            t_next = min(t_next, (bound - origin.y) * inv_inward.y);
        }
        if (abs(inward.z) > 1e-5) {
            let bound = select(f32(voxel.z), f32(voxel.z + 1), step_sign.z > 0);
            t_next = min(t_next, (bound - origin.z) * inv_inward.z);
        }

        t = max(t_next, t + 0.25);
        if (t >= max_dist) {
            break;
        }
    }

    return ThicknessResult(max_dist, false, origin + inward * max_dist);
}

/// Evaluate subsurface scattering radiance at a surface hit point, optionally
/// reusing a precomputed front-face solar visibility mask (`shadow.wgsl`).
fn evaluate_sss_with_sun_vis(
    surface_world: vec3<f32>,
    geom_n: vec3<f32>,
    v: vec3<f32>,
    material: u32,
    has_front_vis: bool,
    known_front_vis: vec3<f32>,
) -> vec3<f32> {
    let subsurface = material_subsurface_of(material);
    if (subsurface <= 1e-4) {
        return vec3<f32>(0.0);
    }

    let absorption = material_absorption_of(material);
    let sss_color = material_subsurface_color_of(material);
    let l = sun_dir();

    // Opaque bulk materials with tiny terminator-wrap subsurface (e.g. grass = 0.08,
    // wood = 0.02) skip the 16-step inward thickness march and backlit ray,
    // evaluating only soft terminator wrap scattering when grazing the sun.
    if (subsurface < 0.12 && !any(absorption > vec3<f32>(1e-5))) {
        let n_dot_l = max(dot(geom_n, l), 0.0);
        let front_wrap = max(wrap_diffuse(geom_n, l, subsurface) - n_dot_l, 0.0);
        if (front_wrap <= 1e-4) {
            return vec3<f32>(0.0);
        }
        var front_sun_vis = known_front_vis;
        if (!has_front_vis) {
            front_sun_vis = trace_shadow_transmittance_coarse(
                surface_world + geom_n * 0.005,
                l,
                32.0,
            ) * cloud_visibility(surface_world, l);
        }
        let sun_irradiance = params.solar * SSS_INV_PI;
        return max(
            sss_color * subsurface * exp(-1.5) * front_sun_vis * (front_wrap * 0.35) * sun_irradiance,
            vec3<f32>(0.0),
        );
    }

    // Measure inward `-N` thickness via S64 traversal and evaluate Beer-Lambert
    // volumetric transmittance `exp(-thickness * absorption)`. For opaque
    // materials whose optical registry leaves `absorption == 0` (e.g. snow),
    // apply a physical default extinction floor (1.5 m^-1) so thick solid
    // terrain does not stay at transmittance = 1.0, while explicit translucent
    // media (ice, leaves, water) follow their exact `absorption`.
    let thick = measure_inward_thickness(surface_world, geom_n, material);
    let has_absorption = any(absorption > vec3<f32>(1e-5));
    let eff_absorption = select(vec3<f32>(1.5), absorption, has_absorption);
    let transmittance = exp(-thick.thickness_m * eff_absorption);

    // Front/edge wrap diffuse scattering: add only the extra terminator wrap
    // energy beyond standard Lambertian diffuse (already shaded by
    // `restir_di.wgsl` and NEE), preventing energy double-counting on sunlit
    // front faces.
    let n_dot_l = max(dot(geom_n, l), 0.0);
    let front_wrap = max(wrap_diffuse(geom_n, l, subsurface) - n_dot_l, 0.0);
    var front_sun_vis = vec3<f32>(0.0);
    if (front_wrap > 1e-4) {
        if (has_front_vis && dot(geom_n, l) > 0.0) {
            front_sun_vis = known_front_vis;
        } else {
            front_sun_vis = trace_shadow_transmittance_coarse(surface_world + geom_n * 0.005, l, 32.0)
                * cloud_visibility(surface_world, l);
        }
    }

    // Backlit transmission when the inward `-N` ray exited into open air on the
    // far side of the slab and sunlight reaches that back face.
    var back_term = vec3<f32>(0.0);
    if (thick.exited_to_air) {
        let back_wrap = wrap_diffuse(-geom_n, l, subsurface);
        let h_back = normalize(l + geom_n * 0.25);
        let forward_lobe = pow(clamp(dot(v, -h_back), 0.0, 1.0), 2.5);
        let back_drive = back_wrap * 0.65 + forward_lobe * max(dot(-geom_n, l) + subsurface, 0.0) * 0.45;
        if (back_drive > 1e-4) {
            let back_vis = trace_shadow_transmittance_coarse(thick.exit_pos, l, 32.0)
                * cloud_visibility(thick.exit_pos, l);
            back_term = back_vis * back_drive;
        }
    }

    let is_foliage = material_is_porous_foliage(material);
    let back_scale = select(0.85, 0.50, is_foliage);
    let sun_irradiance = params.solar * SSS_INV_PI;
    let sss_direct = sss_color
        * subsurface
        * transmittance
        * (front_sun_vis * (front_wrap * 0.35) + back_term * back_scale)
        * sun_irradiance;

    // Diffuse sky transmittance through thin slabs whose back face opens to air
    // (zero when backed by solid opaque matter so sealed interiors stay dark).
    var sss_ambient = vec3<f32>(0.0);
    if (thick.exited_to_air && any(params.sky_filter > vec3<f32>(0.0))) {
        // Integrate the visible fraction of the back hemisphere. In a sealed
        // chamber even a thin slab has no access to diffuse skylight.
        let sky_fraction = 0.5 - 0.5 * dot(geom_n, params.local_up);
        let probe = normalize(params.local_up - geom_n + 0.05 * params.local_up);
        let sky_vis = trace_shadow_transmittance_coarse(thick.exit_pos, probe, 32.0);
        let sky = sky_radiance_indirect(probe) * sky_fraction * sky_vis;
        sss_ambient = sss_color * subsurface * transmittance * sky * back_scale;
    }

    return max(sss_direct + sss_ambient, vec3<f32>(0.0));
}

/// Evaluate subsurface scattering radiance at a surface hit point (path-tracer entry).
fn evaluate_sss(
    surface_world: vec3<f32>,
    geom_n: vec3<f32>,
    v: vec3<f32>,
    material: u32,
) -> vec3<f32> {
    return evaluate_sss_with_sun_vis(surface_world, geom_n, v, material, false, vec3<f32>(0.0));
}
