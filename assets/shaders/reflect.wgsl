// Half-resolution STBN-driven GGX VNDF importance-sampled specular reflections
// with Kulla-Conty energy compensation and tier-scaled 2-bounce specular chain.
//
// Spec 05 contract:
// - Trace metals, smooth finishes and transmissive crystal interfaces.
// - Samples microfacet half-vector `H` from Heitz (2018) GGX VNDF driven by
//   128x128x64 STBN blue noise -> reflection ray `R = reflect(-V, H)`.
// - Weights single-scattering by Fresnel reflectance times G2 / G1 and adds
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

@group(0) @binding(5) var surface_in: texture_2d<u32>;
//!include "common/camera.wgsl"
@group(0) @binding(6) var<uniform> atmo: AtmosphereParams;
@group(0) @binding(8) var linear_sampler: sampler;
//!include "common/cloud_projection.wgsl"
//!include "common/cloud_light.wgsl"
//!include "common/sky.wgsl"
//!include "common/material.wgsl"
//!include "common/noise.wgsl"
//!include "common/brdf.wgsl"
//!include "common/kulla_conty.wgsl"
//!include "common/importance_sample.wgsl"
//!include "common/stbn.wgsl"
//!include "common/water.wgsl"
//!include "procedural_tex.wgsl"
//!include "common/ice_sky.wgsl"
const STORED_RAYS = REFLECT_RAYS;
//!include "common/ice_work.wgsl"
//!include "common/ice_slots.wgsl"

const REFL_MAX_DISTANCE: f32 = 96.0;
const REFL_BOUNCE2_MAX_DISTANCE: f32 = 48.0;

// The transmission pass splits the eye ray at the resolved interface.
// Broaden the reflected lobe with GGX without drawing a second Fresnel
// weight from the stochastic microfacet.
fn reflected_fraction(crystal: bool, material: u32, n_dot_v: f32, v_dot_h: f32,
                      f0: vec3<f32>) -> vec3<f32> {
    if (crystal) {
        return vec3<f32>(fresnel_dielectric_exact(n_dot_v, IOR_AIR, material_ior_of(material)));
    }
    return F_Schlick(v_dot_h, f0);
}

// At each specular contact the transmitted lobe can reach different
// geometry. Retain both paths until their contributions are summed.
struct Reflection {
    light: vec4<f32>,
    first: CrystalRay,
    second: CrystalRay,
}

// Keep opaque and sky returns with the lobe that produced them.
fn trace_reflection_radiance(
    origin: vec3<f32>,
    dir: vec3<f32>,
    max_dist: f32,
    eye_distance: f32,
    allow_second_bounce: bool,
    pixel: vec2<u32>,
    volumes: bool,
    result: ptr<function, Reflection>,
) {
    var footprint = eye_distance;
    var start = origin;
    var ray = dir;
    var limit = max_dist;
    var weight = vec3<f32>(1.0);
    let bounces = select(1u, 2u, allow_second_bounce);
    for (var bounce = 0u; bounce < bounces; bounce++) {
        let hit = trace_scene(start, ray, limit);
        var through = CrystalRay();
        through.visibility = weight;
        let point = start + ray * hit.distance;
        footprint += hit.distance;
        let crystal = volumes && hit.hit && terrain_crystal(hit);
        var roughness: f32;
        var surface = ReflectedHit();
        if (!hit.hit) {
            surface.radiance = cloud_reflection(ray, sky_radiance_indirect(ray));
        } else if (crystal) {
            let finish = secondary_crystal(hit, start, -ray, footprint);
            roughness = finish.roughness;
            surface.normal = dielectric_normal(ray, hit.normal, finish.normal);
            surface.albedo = finish.albedo;
            let f = fresnel_dielectric_exact(dot(-ray, surface.normal), IOR_AIR, medium_ior(hit.material));
            if (f < 1.0) {
                through.footprint = footprint;
                through.medium = hit.material;
                through.normal = hit.normal;
                through.pos = offset_interface(point, -hit.normal);
                through.dir = normalize(refract(ray, surface.normal, IOR_AIR / medium_ior(hit.material)));
                through.layer = bitcast<vec4<u32>>(ice_frost(hit.material, finish.albedo, finish.roughness));
                through.weight = vec3<f32>(1.0 - f);
            }
        } else {
            roughness = material_roughness_of(hit.material);
            surface = shade_reflection_hit(hit, point);
        }
        through.sum = surface.radiance;
        if (bounce == 0u) {
            (*result).first = through;
        } else {
            (*result).second = through;
        }
        if (!hit.hit || bounce + 1u == bounces) {
            break;
        }
        let metal = material_metallic_of(hit.material);
        if (!traces_reflection(metal, roughness, crystal)) {
            break;
        }
        let n = surface.normal;
        let v = -ray;
        let f0 = surface_f0(hit.material, surface.albedo);
        let sample = sample_ggx_vndf(n, v, roughness, stbn_vec2(pixel, params.frame_index, 3u));
        let n_dot_v = max(dot(n, v), 1e-4);
        let v_dot_h = max(dot(v, sample.h), 0.0);
        let f = reflected_fraction(crystal, hit.material, n_dot_v, v_dot_h, f0);
        weight = f * sample.weight_g + kulla_conty_indirect_ms(n_dot_v, roughness, f0);
        ray = sample.dir;
        if (dot(ray, hit.normal) <= 1e-4) {
            ray = normalize(ray - hit.normal * (dot(ray, hit.normal) - 0.15));
        }
        start = point + hit.normal * 0.004;
        limit = REFL_BOUNCE2_MAX_DISTANCE;
    }
}

fn reflect_at(pixel: vec2<u32>, volumes: bool) -> Reflection {
    var result: Reflection;
    let coord = vec2<i32>(pixel);
    let max_xy = vec2<i32>(max(i32(params.width) - 1, 0), max(i32(params.height) - 1, 0));
    let read = clamp(vec2<i32>(coord.x * 2 + 1, coord.y * 2 + 1), vec2<i32>(0, 0), max_xy);

    let pos_depth = textureLoad(pos_depth_in, read, 0);
    if (pos_depth.w <= 0.0) {
        return result;
    }

    let normal_material = textureLoad(normal_material_in, read, 0);
    let surface_material = unpack_gbuffer_material(normal_material.w);
    let surface = unpack_surface(textureLoad(surface_in, read, 0).xy);
    let metallic = material_metallic_of(surface_material);

    // The water pass traces its own wave-normal reflection.
    let crystal = volumes && crystal_boundary(normal_material.w);
    if (is_liquid_water(surface_material) || !traces_reflection(metallic, surface.roughness, crystal)) {
        return result;
    }

    let geom_n = normalize(decode_normal(normal_material.xyz));
    let ray_dir = pos_depth.xyz / pos_depth.w;
    let v = -ray_dir;
    let surface_world = camera_origin() + pos_depth.xyz;

    var n = surface.normal;
    if (crystal) {
        n = dielectric_normal(ray_dir, geom_n, n);
    }
    let f0 = surface_f0(surface_material, surface.color);

    // STBN-driven GGX VNDF importance sampling.
    let u = stbn_vec2(pixel, params.frame_index, 2u);
    let sample = sample_ggx_vndf(n, v, surface.roughness, u);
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

    // A grazing ray across a frozen lake can reach the opposite bank
    // anywhere in the full-detail range used by the reference tracer.
    trace_reflection_radiance(
        origin,
        trace_dir,
        select(REFL_MAX_DISTANCE, SCENE_L2_MAX_DISTANCE, crystal),
        pos_depth.w,
        allow_second_bounce,
        pixel,
        volumes,
        &result,
    );

    let fresnel = reflected_fraction(crystal, surface_material, n_dot_v, v_dot_h, f0);
    let single_scatter = select(vec3<f32>(0.0), fresnel * sample.weight_g, valid_ss);
    let multi_scatter = kulla_conty_indirect_ms(n_dot_v, surface.roughness, f0);
    // Apply the Fresnel fraction to each complete transmission,
    // then the specular weights from the inside out.
    result.first.visibility = single_scatter + multi_scatter;
    let li = result.first.sum + result.second.visibility * result.second.sum;
    result.light = vec4<f32>(max(result.first.visibility * li, vec3<f32>(0.0)), 1.0);
    return result;
}

// Scenes without transparent terrain need no continuation storage.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (all(gid.xy < half_render_size(params.width, params.height))) {
        textureStore(reflect_out, gid.xy, reflect_at(gid.xy, false).light);
    }
}

fn send_reflected(id: u32, source: CrystalRay) {
    var ray = source;
    ray.weight = vec3<f32>(1.0);
    request_sky(id, &ray, ray.medium, radial_up_at(ray.pos));
    enqueue_ice(id, false);
    ice_work.rays[id] = ray;
}

// The first record owns the pixel. Two high bits distinguish first
// only (zero), both, or second only. The other record never resolves.
const BOTH_LOBES = 1u << 30u;
const SECOND_ONLY = 2u << 30u;
const PIXEL_MASK = BOTH_LOBES - 1u;
const FOLLOWER = 0xffffffffu;

var<workgroup> strip_start: u32;

@compute @workgroup_size(REFLECT_LANES)
fn seed_reflections(@builtin(local_invocation_index) lid: u32) {
    let size = half_render_size(params.width, params.height);
    let pixels = size.x * size.y;
    // Reserve the worst case before claiming a strip. Each lane gives
    // back any unused slots. Rejected groups consume no input, so the
    // next page resumes at the first unclaimed strip.
    if (lid == 0u) {
        strip_start = pixels;
        let used = atomicAdd(&ice_work.reserved_rays, STRIP_RAYS);
        if (used <= REFLECT_RAYS - STRIP_RAYS) {
            strip_start = atomicAdd(&ice_work.reflected_groups, 1u) * REFLECT_LANES;
        }
    }
    let lane = workgroupUniformLoad(&strip_start) + lid;
    if (lane >= pixels) {
        return;
    }
    // Adjacent lanes span a small patch of the same surface. Pack the
    // final partial strip without padding, even when a page cuts it.
    let row = 4u * (lane / (4u * size.x));
    let rows = min(size.y - row, 4u);
    let slot = lane - row * size.x;
    let pixel = vec2<u32>(slot / rows, row + slot % rows);
    let index = pixel.y * size.x + pixel.x;
    var sample = reflect_at(pixel, true);
    let first = sample.first.medium != 0u;
    let second = sample.second.medium != 0u;
    let count = u32(first) + u32(second);
    if (count < 2u) {
        release_rays(2u - count);
    }
    if (count == 0u) {
        textureStore(reflect_out, pixel, sample.light);
        return;
    }
    let id = reserve_rays(ICE_REGION_RAYS, count);
    ice_work.lobes[id] = LobePair(
        select(sample.first.sum, sample.second.sum, first),
        select(1.0, sample.first.weight.x, first),
        sample.second.visibility,
        select(1.0, sample.second.weight.x, second),
    );
    if (first) {
        sample.first.pixel = index | select(0u, BOTH_LOBES, second);
        send_reflected(id, sample.first);
        if (second) {
            sample.second.pixel = FOLLOWER;
            send_reflected(id + 1u, sample.second);
        }
    } else {
        sample.second.visibility = sample.first.visibility;
        sample.second.pixel = index | SECOND_ONLY;
        send_reflected(id, sample.second);
    }
}

@compute @workgroup_size(64)
fn resolve_reflections(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= atomicLoad(&ice_work.counts[ICE_REGION_RAYS])) {
        return;
    }
    let packed = ice_work.rays[id].pixel;
    if (packed == FOLLOWER) {
        return;
    }
    let index = packed & PIXEL_MASK;
    let kind = packed & ~PIXEL_MASK;
    let width = half_render_size(params.width, params.height).x;
    let pixel = vec2<u32>(index % width, index / width);
    let info = ice_work.lobes[id];
    let current = ice_work.rays[id].sum;
    let first = info.first_transmission * select(current, info.finished, kind == SECOND_ONLY);
    var value = select(current, info.finished, kind == 0u);
    if (kind == BOTH_LOBES) {
        value = ice_work.rays[id + 1u].sum;
    }
    let second = info.second_transmission * value;
    // Keep the order of the specular sum independent of which lobe finished first.
    let light = ice_work.rays[id].visibility * fma(info.weight, second, first);
    textureStore(reflect_out, pixel, vec4<f32>(max(light, vec3<f32>(0.0)), 1.0));
}
