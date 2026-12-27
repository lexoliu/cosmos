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
//!include "common/noise.wgsl"
//!include "common/cloud_projection.wgsl"
//!include "common/cloud_light.wgsl"
@group(0) @binding(20) var linear_sampler: sampler;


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
    let radius_ratio = atmo.planet_center_radius.w / max(dist_center, 1.0);
    let gravity = atmo.spin_gravity.w * radius_ratio * radius_ratio;
    let accel = gravity_dir * (gravity * grav_scale)
        + (wind - vel) * drag;
    vel += accel * dt;
    // Leaves flutter across the wind as they roll, snow has a weaker drift.
    if (p.kind_flags.x == 10u || p.kind_flags.x == 6u) {
        let phase = f32(p.kind_flags.z & 65535u) * (6.2831853 / 65536.0);
        let side = cross(gravity_dir, wind);
        let flutter = select(0.45, 2.8, p.kind_flags.x == 10u);
        vel += side / max(1.0, length(side)) * (flutter * dt * sin(phase + 5.0 * (p.phys.x - new_life)));
    }
    let next_pos = pos + vel * dt;

    // Sweep every crossed cell, including thin roofs at low frame rates.
    var final_pos = next_pos;
    if (any(floor(pos) != floor(next_pos))) {
        let travel = length(vel) * dt;
        let direction = vel / length(vel);
        let hit = trace_static_scene_solid(pos, direction, travel);
        if (hit.hit) {
            if (p.phys.w <= 0.01 || hit.distance <= 0.0) {
                kill_particle(slot);
                return;
            }
            vel -= hit.normal * ((1.0 + p.phys.w) * min(dot(vel, hit.normal), 0.0));
            // Remain on the incident side of the face after the impact.
            final_pos = pos + direction * hit.distance + hit.normal * 0.001;
        }
    } else if (p.vel_life.w == p.phys.x && sample_scene(vec3<i32>(floor(pos))).material != 0u) {
        kill_particle(slot);
        return;
    }

    if (p.kind_flags.x == 0u || p.kind_flags.x == 5u || p.kind_flags.x == 6u || p.kind_flags.x == 10u) {
        // Compute visibility once per fragment, not once per covered pixel.
        let sun = trace_shadow_transmittance_coarse(final_pos, sun_dir(), 64.0)
            * cloud_visibility(final_pos, sun_dir());
        let sky = trace_shadow_transmittance_coarse(final_pos, -gravity_dir, 32.0);
        let sky_y = dot(sky, vec3<f32>(0.2126, 0.7152, 0.0722));
        // Reserve the low bit for the blend mode.
        p.kind_flags.w = (pack4x8unorm(vec4<f32>(sun, sky_y)) & 0xfffffffeu) | (p.kind_flags.w & 1u);
    }
    p.pos_size = vec4<f32>(final_pos, p.pos_size.w);
    p.vel_life = vec4<f32>(vel, new_life);
    particles[slot] = p;
}
