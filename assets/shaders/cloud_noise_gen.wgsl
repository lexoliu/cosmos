// Precomputes tileable 3D volumetric cloud noise volumes once at startup:
//   - `main`: 128^3 Perlin-Worley base cloud shape (`rgba8unorm`: R = Perlin-Worley,
//     G/B/A = multi-octave Worley FBM)
//   - `detail_main`: 32^3 high-frequency 3D Worley erosion detail (`rgba8unorm`)

@group(0) @binding(0) var base_noise_out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(1) var detail_noise_out: texture_storage_3d<rgba8unorm, write>;

fn hash3_u32(p: vec3<u32>) -> vec3<f32> {
    var q = p * vec3<u32>(1664525u, 1013904223u, 374761393u);
    q.x += q.y * q.z;
    q.y += q.z * q.x;
    q.z += q.x * q.y;
    q = q ^ (q >> vec3<u32>(16u));
    q.x += q.y * q.z;
    q.y += q.z * q.x;
    q.z += q.x * q.y;
    return vec3<f32>(q & vec3<u32>(0x00FFFFFFu)) / 16777216.0;
}

fn wrap_cell(c: vec3<i32>, period: i32) -> vec3<u32> {
    return vec3<u32>(
        u32(((c.x % period) + period) % period),
        u32(((c.y % period) + period) % period),
        u32(((c.z % period) + period) % period),
    );
}

/// Tileable 3D inverted Worley cellular noise in `[0, 1]` (1 = billow core).
fn tileable_worley(uvw: vec3<f32>, freq: f32) -> f32 {
    let period = i32(freq);
    let p = uvw * freq;
    let id = vec3<i32>(floor(p));
    let f = fract(p);
    var min_d2 = 1e6;

    for (var dz = -1; dz <= 1; dz += 1) {
        for (var dy = -1; dy <= 1; dy += 1) {
            for (var dx = -1; dx <= 1; dx += 1) {
                let nb = id + vec3<i32>(dx, dy, dz);
                let rnd = hash3_u32(wrap_cell(nb, period));
                let diff = vec3<f32>(f32(dx), f32(dy), f32(dz)) + rnd - f;
                min_d2 = min(min_d2, dot(diff, diff));
            }
        }
    }
    return clamp(1.0 - sqrt(min_d2), 0.0, 1.0);
}

/// Tileable 3D smooth value noise in `[0, 1]`.
fn tileable_value(uvw: vec3<f32>, freq: f32) -> f32 {
    let period = i32(freq);
    let p = uvw * freq;
    let id = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);

    let c000 = hash3_u32(wrap_cell(id + vec3<i32>(0, 0, 0), period)).x;
    let c100 = hash3_u32(wrap_cell(id + vec3<i32>(1, 0, 0), period)).x;
    let c010 = hash3_u32(wrap_cell(id + vec3<i32>(0, 1, 0), period)).x;
    let c110 = hash3_u32(wrap_cell(id + vec3<i32>(1, 1, 0), period)).x;
    let c001 = hash3_u32(wrap_cell(id + vec3<i32>(0, 0, 1), period)).x;
    let c101 = hash3_u32(wrap_cell(id + vec3<i32>(1, 0, 1), period)).x;
    let c011 = hash3_u32(wrap_cell(id + vec3<i32>(0, 1, 1), period)).x;
    let c111 = hash3_u32(wrap_cell(id + vec3<i32>(1, 1, 1), period)).x;

    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

fn remap_clamped(v: f32, lo: f32, hi: f32) -> f32 {
    return clamp((v - lo) / max(hi - lo, 1e-4), 0.0, 1.0);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 128u || gid.y >= 128u || gid.z >= 128u) {
        return;
    }
    let uvw = (vec3<f32>(f32(gid.x), f32(gid.y), f32(gid.z)) + vec3<f32>(0.5)) / 128.0;
    let p_fbm = tileable_value(uvw, 4.0) * 0.55
        + tileable_value(uvw, 8.0) * 0.30
        + tileable_value(uvw, 16.0) * 0.15;
    let w0 = tileable_worley(uvw, 4.0);
    let w1 = tileable_worley(uvw, 8.0);
    let w2 = tileable_worley(uvw, 16.0);
    let worley_fbm = w0 * 0.625 + w1 * 0.25 + w2 * 0.125;
    let perlin_worley = remap_clamped(p_fbm, 1.0 - worley_fbm, 1.0);
    textureStore(
        base_noise_out,
        vec3<i32>(i32(gid.x), i32(gid.y), i32(gid.z)),
        vec4<f32>(perlin_worley, w0, w1, w2),
    );
}

@compute @workgroup_size(4, 4, 4)
fn detail_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 32u || gid.y >= 32u || gid.z >= 32u) {
        return;
    }
    let uvw = (vec3<f32>(f32(gid.x), f32(gid.y), f32(gid.z)) + vec3<f32>(0.5)) / 32.0;
    let w0 = tileable_worley(uvw, 4.0);
    let w1 = tileable_worley(uvw, 8.0);
    let w2 = tileable_worley(uvw, 16.0);
    textureStore(
        detail_noise_out,
        vec3<i32>(i32(gid.x), i32(gid.y), i32(gid.z)),
        vec4<f32>(w0, w1, w2, 1.0),
    );
}
