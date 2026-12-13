// GPU compute particle emission (`particle_emit.wgsl`).
//
// Reads CPU-uploaded emitter commands and allocates slots from the 100,000-slot
// GPU free-list stack atomically (safe because emit and update run in separate
// compute passes with a barrier between them).

//!include "common/types.wgsl"

struct Particle {
    /// `xyz` = world position (m), `w` = billboard radius/size (m).
    pos_size: vec4<f32>,
    /// `xyz` = velocity (m/s), `w` = remaining lifetime (s).
    vel_life: vec4<f32>,
    /// Linear HDR RGB color + alpha opacity.
    color: vec4<f32>,
    /// `x` = emitter_type, `y` = alive (0/1), `z` = seed, `w` = flags (bit 0 = additive).
    kind_flags: vec4<u32>,
    /// `x` = max_life_s, `y` = drag, `z` = gravity_scale, `w` = bounce_restitution.
    phys: vec4<f32>,
}

struct EmitterCommand {
    /// `xyz` = world origin (m), `w` = position jitter radius (m).
    origin_spread: vec4<f32>,
    /// `xyz` = base velocity (m/s), `w` = velocity jitter magnitude (m/s).
    vel_jitter: vec4<f32>,
    /// Linear HDR RGB color + alpha.
    color: vec4<f32>,
    /// `x` = size_m, `y` = max_life_s, `z` = drag, `w` = gravity_scale.
    size_life_drag_grav: vec4<f32>,
    /// `x` = emitter_type, `y` = count, `z` = seed, `w` = flags (bit 0 = additive).
    kind_flags: vec4<u32>,
    /// `x` = start_index in flattened emission dispatch, `y` = bounce_restitution, `z/w` = pad.
    dispatch_bounce: vec4<f32>,
}

struct ParticleCounters {
    free_count: atomic<i32>,
    alive_count: atomic<u32>,
    command_count: u32,
    total_to_emit: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> free_list: array<u32>;
@group(0) @binding(3) var<storage, read_write> counters: ParticleCounters;
@group(0) @binding(4) var<storage, read> commands: array<EmitterCommand>;

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn rand_signed(seed: u32) -> f32 {
    return (f32(pcg(seed) & 0x00FFFFFFu) / 16777216.0) * 2.0 - 1.0;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= counters.total_to_emit) {
        return;
    }

    // Locate the emitter command covering `idx`.
    let cmd_count = min(counters.command_count, arrayLength(&commands));
    var found = false;
    var cmd = commands[0];
    var local_i = 0u;
    for (var c = 0u; c < cmd_count; c += 1u) {
        let candidate = commands[c];
        let start = u32(candidate.dispatch_bounce.x);
        let cnt = candidate.kind_flags.y;
        if (idx >= start && idx < start + cnt) {
            cmd = candidate;
            local_i = idx - start;
            found = true;
            break;
        }
    }
    if (!found) {
        return;
    }

    // Atomically pop one slot from the GPU free-list stack.
    let prev_free = atomicSub(&counters.free_count, 1);
    if (prev_free <= 0) {
        atomicAdd(&counters.free_count, 1);
        return;
    }
    let stack_pos = u32(prev_free - 1);
    if (stack_pos >= arrayLength(&free_list)) {
        return;
    }
    let slot = free_list[stack_pos];
    if (slot >= arrayLength(&particles)) {
        return;
    }

    let seed = pcg(cmd.kind_flags.z ^ (local_i * 0x9E3779B1u) ^ (params.frame_index * 0x85EBCA6Bu));
    let pos_jitter = vec3<f32>(
        rand_signed(seed ^ 1u),
        rand_signed(seed ^ 2u),
        rand_signed(seed ^ 3u),
    ) * cmd.origin_spread.w;
    let vel_jitter = vec3<f32>(
        rand_signed(seed ^ 4u),
        rand_signed(seed ^ 5u),
        rand_signed(seed ^ 6u),
    ) * cmd.vel_jitter.w;

    let life = max(cmd.size_life_drag_grav.y, 0.05);
    let size = max(cmd.size_life_drag_grav.x, 0.02);

    particles[slot] = Particle(
        vec4<f32>(cmd.origin_spread.xyz + pos_jitter, size),
        vec4<f32>(cmd.vel_jitter.xyz + vel_jitter, life),
        cmd.color,
        vec4<u32>(cmd.kind_flags.x, 1u, seed, cmd.kind_flags.w),
        vec4<f32>(life, cmd.size_life_drag_grav.z, cmd.size_life_drag_grav.w, cmd.dispatch_bounce.y),
    );
    atomicAdd(&counters.alive_count, 1u);
}
