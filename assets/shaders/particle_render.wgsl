// Screen-tile-binned, back-to-front depth-sorted compute particle renderer:
//   - `bin_main`: projects active particles onto 16x16 screen tiles and atomically
//     appends their indices into per-tile lists (`MAX_PARTICLES_PER_TILE = 64`).
//   - `main`: one 16x16 workgroup per screen tile loads its tile list into
//     workgroup shared memory, deterministically sorts back-to-front by camera
//     depth, depth-tests against G-buffer `position_depth.w`, composites alpha
//     and additive particles in registers, and issues a single conflict-free
//     `textureStore` per pixel into HDR (zero write races).

//!include "common/types.wgsl"
//!include "common/radiance.wgsl"

struct Particle {
    pos_size: vec4<f32>,
    vel_life: vec4<f32>,
    color: vec4<f32>,
    kind_flags: vec4<u32>,
    phys: vec4<f32>,
}

struct TileMeta {
    tiles_x: u32,
    tiles_y: u32,
    max_per_tile: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<uniform> tile_meta: TileMeta;
@group(0) @binding(2) var<storage, read> particles: array<Particle>;
@group(0) @binding(3) var<storage, read_write> tile_counts: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> tile_indices: array<u32>;
@group(0) @binding(5) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(6) var hdr_in: texture_2d<f32>;
@group(0) @binding(7) var hdr_out: texture_storage_2d<rgba16float, write>;

//!include "common/camera.wgsl"

const TILE_SIZE: u32 = 16u;
const MAX_PARTICLES_PER_TILE: u32 = 64u;

/// Project a world-space point into current render-pixel coordinates and
/// camera-forward depth `z`. Returns `vec3(px_x, px_y, z)`.
fn project_particle_curr(world_pos: vec3<f32>) -> vec3<f32> {
    let rel = world_pos - camera_origin();
    let basis = camera_basis();
    let z = dot(rel, basis[2]);
    if (z <= 0.05) {
        return vec3<f32>(-1e6, -1e6, z);
    }
    let w = f32(max(params.width, 1u));
    let h = f32(max(params.height, 1u));
    let aspect = w / h;
    let tan_half = tan(0.5 * radians(params.camera_fov_degrees));
    let ndc_x = dot(rel, basis[0]) / (z * aspect * tan_half);
    let ndc_y = dot(rel, basis[1]) / (z * tan_half);
    let uv_x = 0.5 + 0.5 * ndc_x;
    let uv_y = 0.5 - 0.5 * ndc_y;
    return vec3<f32>(uv_x * w - params.jitter_x, uv_y * h - params.jitter_y, z);
}

fn particle_screen_radius_px(size_m: f32, depth_m: f32) -> f32 {
    let h = f32(max(params.height, 1u));
    let tan_half = tan(0.5 * radians(params.camera_fov_degrees));
    let focal_px = 0.5 * h / max(tan_half, 1e-4);
    return clamp((size_m * focal_px) / max(depth_m, 0.1), 1.0, 256.0);
}

// A 180-degree shutter at 60 Hz. Use the same swept footprint for
// tile coverage and analytic pixel filtering, even at a tile boundary.
fn rain_trail(p: Particle, head: vec2<f32>) -> vec2<f32> {
    if (p.kind_flags.x != 5u) { return vec2<f32>(0.0); }
    let tail = project_particle_curr(p.pos_size.xyz - p.vel_life.xyz / 120.0);
    return select(vec2<f32>(0.0), tail.xy - head, tail.z > 0.05);
}

@compute @workgroup_size(64, 1, 1)
fn bin_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= arrayLength(&particles)) {
        return;
    }
    let p = particles[slot];
    if (p.kind_flags.y == 0u || p.vel_life.w <= 0.0) {
        return;
    }

    let proj = project_particle_curr(p.pos_size.xyz);
    if (proj.z <= 0.05) {
        return;
    }
    let r_px = particle_screen_radius_px(p.pos_size.w, proj.z);
    let end = proj.xy + rain_trail(p, proj.xy);
    let lo = min(proj.xy, end) - vec2<f32>(r_px);
    let hi = max(proj.xy, end) + vec2<f32>(r_px);
    if (any(hi < vec2<f32>(0.0)) || any(lo >= vec2<f32>(f32(params.width), f32(params.height)))) {
        return;
    }
    let first = vec2<u32>(max(floor(lo / f32(TILE_SIZE)), vec2<f32>(0.0)));
    let last = min(vec2<u32>(floor(hi / f32(TILE_SIZE))), vec2<u32>(tile_meta.tiles_x, tile_meta.tiles_y) - 1u);
    let min_x = first.x;
    let max_x = last.x;
    let min_y = first.y;
    let max_y = last.y;

    for (var ty = min_y; ty <= max_y; ty += 1u) {
        for (var tx = min_x; tx <= max_x; tx += 1u) {
            let tile_id = ty * tile_meta.tiles_x + tx;
            let local_slot = atomicAdd(&tile_counts[tile_id], 1u);
            if (local_slot < tile_meta.max_per_tile) {
                tile_indices[tile_id * tile_meta.max_per_tile + local_slot] = slot;
            }
        }
    }
}

var<workgroup> wg_count: u32;
var<workgroup> wg_indices: array<u32, 64>;
var<workgroup> wg_depths: array<f32, 64>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    let tile_id = wg_id.y * tile_meta.tiles_x + wg_id.x;

    if (local_idx == 0u) {
        if (wg_id.x < tile_meta.tiles_x && wg_id.y < tile_meta.tiles_y) {
            let raw_count = atomicLoad(&tile_counts[tile_id]);
            wg_count = min(raw_count, min(tile_meta.max_per_tile, MAX_PARTICLES_PER_TILE));
        } else {
            wg_count = 0u;
        }
    }
    workgroupBarrier();

    let count = wg_count;
    if (local_idx < count) {
        let p_idx = tile_indices[tile_id * tile_meta.max_per_tile + local_idx];
        let p = particles[p_idx];
        let rel = p.pos_size.xyz - camera_origin();
        let depth = dot(rel, camera_basis()[2]);
        wg_indices[local_idx] = p_idx;
        wg_depths[local_idx] = depth;
    }
    workgroupBarrier();

    // Deterministic back-to-front insertion sort (descending camera depth,
    // tie-broken by ascending particle index for cross-run determinism).
    if (local_idx == 0u && count > 1u) {
        for (var i = 1u; i < count; i += 1u) {
            let key_depth = wg_depths[i];
            let key_idx = wg_indices[i];
            var j = i;
            loop {
                if (j == 0u) {
                    break;
                }
                let prev_depth = wg_depths[j - 1u];
                let prev_idx = wg_indices[j - 1u];
                let should_swap = (prev_depth < key_depth)
                    || (prev_depth == key_depth && prev_idx > key_idx);
                if (!should_swap) {
                    break;
                }
                wg_depths[j] = prev_depth;
                wg_indices[j] = prev_idx;
                j -= 1u;
            }
            wg_depths[j] = key_depth;
            wg_indices[j] = key_idx;
        }
    }
    workgroupBarrier();

    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let scene = textureLoad(hdr_in, coord, 0);
    if (count == 0u) {
        textureStore(hdr_out, coord, scene);
        return;
    }

    var hdr = scene_light(scene);
    let geometry = textureLoad(pos_depth_in, coord, 0);
    let scene_depth = geometry.w;
    // Billboards are sorted along the forward axis. Cuboids intersect the
    // actual ray and compare its length directly with geometry.w.
    let forward_depth = dot(geometry.xyz, camera_basis()[2]);
    let pixel_center = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);

    for (var k = 0u; k < count; k += 1u) {
        let p_depth = wg_depths[k];
        if (p_depth <= 0.05) {
            continue;
        }
        let p = particles[wg_indices[k]];
        let proj = project_particle_curr(p.pos_size.xyz);
        let r_px = particle_screen_radius_px(p.pos_size.w, proj.z);
        let offset = pixel_center - proj.xy;
        let trail = rain_trail(p, proj.xy);
        let nearest = clamp(dot(offset, trail) / max(dot(trail, trail), 1e-6), 0.0, 1.0);
        let dist = length(offset - nearest * trail) / r_px;
        if (dist >= 1.0) {
            continue;
        }

        // Mining fragments tumble about independent axes. Intersect a local
        // cuboid with the view ray so each visible face has its own normal.
        if (p.kind_flags.x == 0u) {
            let seed = f32(p.kind_flags.z & 65535u) / 65536.0;
            let age = p.phys.x - p.vel_life.w;
            let angle = seed * 6.2831853 + age * (4.0 + 9.0 * seed);
            let tilt = angle * 0.73;
            let x_axis = vec3<f32>(cos(angle), 0.0, sin(angle));
            let y_axis = vec3<f32>(-sin(angle)*sin(tilt), cos(tilt), cos(angle)*sin(tilt));
            let frame = mat3x3<f32>(x_axis, y_axis, cross(x_axis, y_axis));
            let ray = view_ray((pixel_center + vec2<f32>(params.jitter_x, params.jitter_y)) / vec2<f32>(f32(params.width), f32(params.height)));
            let origin = transpose(frame) * (camera_origin() - p.pos_size.xyz);
            let local_ray = transpose(frame) * ray;
            let inv = select(vec3<f32>(-1.0), vec3<f32>(1.0), local_ray >= vec3<f32>(0.0)) / max(abs(local_ray), vec3<f32>(1e-6));
            let half_size = p.pos_size.w * vec3<f32>(0.5, 0.24 + seed * 0.18, 0.36);
            let mid = -origin * inv;
            let extent = half_size * abs(inv);
            let near = mid - extent;
            let far = mid + extent;
            let entry = max(near.x, max(near.y, near.z));
            if (entry <= 0.0 || entry > min(far.x, min(far.y, far.z)) || (scene_depth > 0.0 && entry > scene_depth)) {
                continue;
            }
            let normal = frame * (-sign(local_ray) * step(vec3<f32>(entry), near));
            let sky = 0.5 + 0.5 * dot(normal, params.local_up);
            let sun = max(dot(normal, sun_dir()), 0.0);
            let visibility = unpack4x8unorm(p.kind_flags.w & 0xfffffffeu);
            // Lambertian fragments receive the same incident beam as intact surfaces.
            let light = vec3<f32>(0.14, 0.19, 0.25) * params.sky_filter * sky * visibility.w * sun_strength()
                + params.solar * (sun / 3.14159265) * visibility.rgb;
            let fade = smoothstep(0.0, 0.18, p.vel_life.w / p.phys.x);
            hdr = mix(hdr, p.color.rgb * light, fade * p.color.a);
            continue;
        }

        if (scene_depth > 0.0 && p_depth > forward_depth) { continue; }

        if (p.kind_flags.x == 10u) {
            // A thin, two-sided blade rotates about its midrib as it falls.
            let age = p.phys.x - p.vel_life.w;
            let phase = f32(p.kind_flags.z & 65535u) * (6.2831853 / 65536.0);
            let azimuth = phase + age * 2.2;
            let angle = phase + age * 5.0;
            let axis = vec2<f32>(cos(azimuth),sin(azimuth));
            let uv = vec2<f32>(dot(offset,axis),dot(offset,vec2<f32>(-axis.y,axis.x))) / r_px;
            let width = 0.48 * abs(cos(angle)) * (1.0 - uv.x * uv.x);
            let blade = clamp((width - abs(uv.y)) * r_px + 0.5, 0.0, 1.0);
            let basis = camera_basis();
            let normal = (basis[1] * axis.x - basis[0] * axis.y) * sin(angle) - basis[2] * cos(angle);
            let visibility = unpack4x8unorm(p.kind_flags.w & 0xfffffffeu);
            let beam = dot(normal,sun_dir());
            let light = params.sky_filter * (0.22 * visibility.w * sun_strength())
                + params.solar * visibility.rgb * ((max(beam,0.0) + 0.55 * max(-beam,0.0)) / 3.14159265);
            let color = p.color.rgb * light * (1.0 + 0.3 * (1.0 - smoothstep(0.0,0.04,abs(uv.y))));
            hdr = mix(hdr, color, blade * p.color.a * smoothstep(0.0,0.4,p.vel_life.w));
            continue;
        }

        // Smooth radial billboard kernel with crisp core and soft anti-aliased edge.
        let falloff = 1.0 - dist * dist;
        let life_frac = clamp(p.vel_life.w / max(p.phys.x, 1e-4), 0.0, 1.0);
        let life_fade = smoothstep(0.0, 0.12, life_frac);
        let alpha = clamp(p.color.a * falloff * falloff * life_fade, 0.0, 1.0);

        if ((p.kind_flags.w & 1u) != 0u) {
            // Additive radiance for fire, sparks, thrusters, explosions, lava bubbles.
            hdr += p.color.rgb * alpha;
        } else {
            // Back-to-front Porter-Duff over for smoke, debris, rain, snow, splash.
            var color = p.color.rgb;
            if (p.kind_flags.x == 5u || p.kind_flags.x == 6u) {
                let visibility = unpack4x8unorm(p.kind_flags.w & 0xfffffffeu);
                // Diffuse scattering from a small sphere averages over 4π.
                color *= params.sky_filter * (0.36 * visibility.w * sun_strength())
                    + params.solar * visibility.rgb / (4.0 * 3.14159265);
            }
            hdr = mix(hdr, color, alpha);
        }
    }

    // Single conflict-free write per pixel.
    textureStore(hdr_out, coord, pack_scene(hdr));
}
