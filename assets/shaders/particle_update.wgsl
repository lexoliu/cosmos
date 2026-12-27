// GPU compute particle simulation (`particle_update.wgsl`).
//
// Advances all active particles in the 100,000-slot pool by `params.delta_time_s`:
//   - Radial planetary gravity relative to `atmo.planet_center_radius`
//   - Authoritative wind drift from `atmo.wind_and_flags.xyz` + linear drag
//   - S64 voxel collision detection (bounce or kill depending on restitution)
//   - Returns expired/killed particle slots atomically back to the GPU free-list.

//!include "common/types.wgsl"

struct Particle {
    pos_size: vec4<f32>,
    vel_life: vec4<f32>,
    color: vec4<f32>,
    kind_flags: vec4<u32>,
    phys: vec4<f32>,
}

struct ParticleCounters {
    free_count: atomic<i32>,
    alive_count: atomic<u32>,
    command_count: u32,
    total_to_emit: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
//!include "common/material.wgsl"
//!include "common/scene.wgsl"
@group(0) @binding(2) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(3) var<storage, read_write> free_list: array<u32>;
@group(0) @binding(4) var<storage, read_write> counters: ParticleCounters;
@group(0) @binding(5) var<uniform> atmo: AtmosphereParams;

//!include "common/camera.wgsl"
//!include "common/sky.wgsl"

const PLANET_GRAVITY_M_S2: f32 = 9.81;

fn kill_particle(slot: u32) {
    particles[slot].kind_flags.y = 0u;
    particles[slot].vel_life.w = 0.0;
    let push_pos = atomicAdd(&counters.free_count, 1);
    if (push_pos >= 0 && u32(push_pos) < arrayLength(&free_list)) {
        free_list[u32(push_pos)] = slot;
    }
    atomicSub(&counters.alive_count, 1u);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= arrayLength(&particles)) {
        return;
    }
    var p = particles[slot];
    if (p.kind_flags.y == 0u) {
        return;
    }

    let dt = clamp(params.delta_time_s, 0.0, 0.25);
    let new_life = p.vel_life.w - dt;
    if (new_life <= 0.0) {
        kill_particle(slot);
        return;
    }

    let pos = p.pos_size.xyz;
    var vel = p.vel_life.xyz;

    // Radial gravity directed toward the planet center (never hardcoded to -Y).
    let planet_center_world = camera_origin() + atmo.planet_center_radius.xyz;
    let to_planet = planet_center_world - pos;
    let dist_center = length(to_planet);
    var gravity_dir = -params.local_up;
    if (dist_center > 1e-3) {
        gravity_dir = to_planet / dist_center;
    }

    let drag = max(p.phys.y, 0.0);
    let grav_scale = p.phys.z;
    let wind = atmo.wind_and_flags.xyz;

    // Acceleration: radial gravity + aerodynamic wind coupling.
    let accel = gravity_dir * (PLANET_GRAVITY_M_S2 * grav_scale)
        + (wind - vel) * drag;
    vel += accel * dt;
    let next_pos = pos + vel * dt;

    // S64 voxel collision check.
    let next_voxel = vec3<i32>(floor(next_pos));
    let hit_mat = sample_scene(next_voxel).material;
    var final_pos = next_pos;

    if (hit_mat != 0u) {
        let bounce = p.phys.w;
        if (bounce <= 0.01) {
            kill_particle(slot);
            return;
        }
        // Estimate collision face normal by testing axis-separated movement.
        let prev_voxel = vec3<i32>(floor(pos));
        let delta_v = next_voxel - prev_voxel;
        if (delta_v.x != 0 && sample_scene(vec3<i32>(next_voxel.x, prev_voxel.y, prev_voxel.z)).material != 0u) {
            vel.x = -vel.x * bounce;
        }
        if (delta_v.y != 0 && sample_scene(vec3<i32>(prev_voxel.x, next_voxel.y, prev_voxel.z)).material != 0u) {
            vel.y = -vel.y * bounce;
        }
        if (delta_v.z != 0 && sample_scene(vec3<i32>(prev_voxel.x, prev_voxel.y, next_voxel.z)).material != 0u) {
            vel.z = -vel.z * bounce;
        }
        if (delta_v.x == 0 && delta_v.y == 0 && delta_v.z == 0) {
            vel = -vel * bounce;
        }
        final_pos = pos;
    }

    if (p.kind_flags.x == 0u) {
        // Compute visibility once per fragment, not once per covered pixel.
        let sun = trace_shadow_transmittance_coarse(final_pos, sun_dir(), 64.0);
        let sky = trace_shadow_transmittance_coarse(final_pos, -gravity_dir, 32.0);
        let sky_y = dot(sky, vec3<f32>(0.2126, 0.7152, 0.0722));
        // Reserve the low bit for the blend mode.
        p.kind_flags.w = (pack4x8unorm(vec4<f32>(sun, sky_y)) & 0xfffffffeu) | (p.kind_flags.w & 1u);
    }
    p.pos_size = vec4<f32>(final_pos, p.pos_size.w);
    p.vel_life = vec4<f32>(vel, new_life);
    particles[slot] = p;
}
