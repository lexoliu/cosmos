// Generates a deterministic seeded 1024x1024x6 `r11g11b10float` starfield
// cubemap once at startup (zero binary texture blobs committed to the repo).
//
// Populates ~5,000 prominent blackbody stars (O/B blue-white through M
// orange-red) plus a fainter background star field and a tilted Milky Way
// galactic band modulated by procedural 3D noise. Packs linear HDR RGB into
// IEEE-754 `r11g11b10float` u32 texels copied into a 6-layer Cube texture.

struct StarfieldParams {
    face_size: u32,
    seed: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> star_params: StarfieldParams;
@group(0) @binding(1) var<storage, read_write> cube_texels: array<u32>;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn hash_u32_3(a: u32, b: u32, c: u32) -> u32 {
    return pcg_hash(a ^ pcg_hash(b ^ pcg_hash(c)));
}

fn u32_to_unit(v: u32) -> f32 {
    return f32(v & 0x00FFFFFFu) / 16777216.0;
}

/// Convert cubemap `(face, uv)` in `[-1, 1]^2` to a unit direction vector.
fn cube_face_dir(face: u32, u: f32, v: f32) -> vec3<f32> {
    if (face == 0u) { return normalize(vec3<f32>(1.0, -v, -u)); }
    if (face == 1u) { return normalize(vec3<f32>(-1.0, -v, u)); }
    if (face == 2u) { return normalize(vec3<f32>(u, 1.0, v)); }
    if (face == 3u) { return normalize(vec3<f32>(u, -1.0, -v)); }
    if (face == 4u) { return normalize(vec3<f32>(u, -v, 1.0)); }
    return normalize(vec3<f32>(-u, -v, -1.0));
}

/// Smooth 3D value noise for the Milky Way dust/star-density band.
fn value_noise_3d(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);

    let s = star_params.seed;
    let c000 = u32_to_unit(hash_u32_3(u32(i.x) ^ s, u32(i.y), u32(i.z)));
    let c100 = u32_to_unit(hash_u32_3(u32(i.x + 1) ^ s, u32(i.y), u32(i.z)));
    let c010 = u32_to_unit(hash_u32_3(u32(i.x) ^ s, u32(i.y + 1), u32(i.z)));
    let c110 = u32_to_unit(hash_u32_3(u32(i.x + 1) ^ s, u32(i.y + 1), u32(i.z)));
    let c001 = u32_to_unit(hash_u32_3(u32(i.x) ^ s, u32(i.y), u32(i.z + 1)));
    let c101 = u32_to_unit(hash_u32_3(u32(i.x + 1) ^ s, u32(i.y), u32(i.z + 1)));
    let c011 = u32_to_unit(hash_u32_3(u32(i.x) ^ s, u32(i.y + 1), u32(i.z + 1)));
    let c111 = u32_to_unit(hash_u32_3(u32(i.x + 1) ^ s, u32(i.y + 1), u32(i.z + 1)));

    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

/// Approximate stellar blackbody chromaticity from `t` in `[0, 1]`
/// (0 = M-type orange-red 3200K, 0.5 = G-type white-yellow 5800K, 1 = O/B blue-white 14000K).
fn star_blackbody(t: f32) -> vec3<f32> {
    let red = vec3<f32>(1.0, 0.58, 0.34);
    let white = vec3<f32>(1.0, 0.96, 0.90);
    let blue = vec3<f32>(0.68, 0.82, 1.0);
    if (t < 0.5) {
        return mix(red, white, t * 2.0);
    }
    return mix(white, blue, (t - 0.5) * 2.0);
}

/// Evaluate a jittered star-catalogue layer on a cubemap face.
fn eval_star_layer(
    face: u32,
    px: vec2<f32>,
    cell_size: f32,
    density_prob: f32,
    peak_radiance: f32,
    layer_salt: u32,
) -> vec3<f32> {
    let cell = vec2<i32>(floor(px / cell_size));
    var accum = vec3<f32>(0.0);

    for (var dy = -1; dy <= 1; dy += 1) {
        for (var dx = -1; dx <= 1; dx += 1) {
            let c = cell + vec2<i32>(dx, dy);
            let h0 = hash_u32_3(
                u32(c.x + 4096) ^ (face * 2654435761u),
                u32(c.y + 4096) ^ layer_salt,
                star_params.seed,
            );
            let prob = u32_to_unit(h0);
            if (prob > density_prob) {
                continue;
            }
            let h1 = pcg_hash(h0 ^ 0xA511E9B3u);
            let h2 = pcg_hash(h1 ^ 0x63D83595u);
            let offset = vec2<f32>(
                0.15 + 0.70 * u32_to_unit(h1),
                0.15 + 0.70 * u32_to_unit(h2),
            );
            let star_pos = (vec2<f32>(f32(c.x), f32(c.y)) + offset) * cell_size;
            let dist = length(px - star_pos);
            let mag = pow(u32_to_unit(pcg_hash(h1 ^ 0x1B873593u)), 4.2);
            let radius = mix(0.48, 1.30, sqrt(mag));
            if (dist > radius * 2.4) {
                continue;
            }
            let temp = u32_to_unit(pcg_hash(h2 ^ 0x85EBCA6Bu));
            let core = exp(-(dist * dist) / max(radius * radius * 0.38, 0.06));
            accum += star_blackbody(temp) * (0.015 + peak_radiance * mag) * core;
        }
    }
    return accum;
}

/// Encode non-negative `f32` to unsigned 11-bit (5e/6m) or 10-bit (5e/5m) float.
fn encode_ufloat(val: f32, mantissa_bits: u32) -> u32 {
    let clamped = clamp(val, 0.0, 65024.0);
    if (clamped <= 1e-7) {
        return 0u;
    }
    let bits = bitcast<u32>(clamped);
    let exp32 = i32((bits >> 23u) & 0xFFu) - 127;
    let mant32 = bits & 0x007FFFFFu;
    let exp_out = exp32 + 15;
    if (exp_out <= 0) {
        return 0u;
    }
    if (exp_out >= 31) {
        let max_m = (1u << mantissa_bits) - 1u;
        return (30u << mantissa_bits) | max_m;
    }
    let mant_out = mant32 >> (23u - mantissa_bits);
    return (u32(exp_out) << mantissa_bits) | mant_out;
}

fn pack_r11g11b10f(rgb: vec3<f32>) -> u32 {
    let r = encode_ufloat(rgb.r, 6u);
    let g = encode_ufloat(rgb.g, 6u);
    let b = encode_ufloat(rgb.b, 5u);
    return r | (g << 11u) | (b << 22u);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = star_params.face_size;
    if (gid.x >= size || gid.y >= size || gid.z >= 6u) {
        return;
    }
    let face = gid.z;
    let u = ((f32(gid.x) + 0.5) / f32(size)) * 2.0 - 1.0;
    let v = ((f32(gid.y) + 0.5) / f32(size)) * 2.0 - 1.0;
    let dir = cube_face_dir(face, u, v);

    // Tilted galactic plane normal for the Milky Way band (warm golden galactic
    // core transitioning into cool blue-violet outer arms with dark dust rift).
    let galactic_normal = normalize(vec3<f32>(0.42, 0.78, -0.46));
    let galactic_core_dir = normalize(vec3<f32>(-0.52, 0.48, 0.70));
    let lat = abs(dot(dir, galactic_normal));
    let band_profile = exp(-(lat * lat) / 0.042);
    let core_weight = pow(max(dot(dir, galactic_core_dir), 0.0), 3.0);
    let n0 = value_noise_3d(dir * 4.5);
    let n1 = value_noise_3d(dir * 11.0 + vec3<f32>(3.1, 1.7, 5.3));
    let n2 = value_noise_3d(dir * 24.0 + vec3<f32>(7.3, 13.1, 4.7));
    let dust_rift = smoothstep(0.30, 0.68, value_noise_3d(dir * 7.2 + vec3<f32>(9.2, 4.4, 2.1)));
    let mw_tint = mix(vec3<f32>(0.028, 0.036, 0.058), vec3<f32>(0.056, 0.048, 0.038), core_weight);
    let milky_way = mw_tint
        * band_profile
        * (0.42 + 0.58 * n0)
        * (0.62 + 0.28 * n1 + 0.10 * n2)
        * (1.0 - 0.68 * dust_rift * exp(-(lat * lat) / 0.0085));

    let px = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
    // Layer 0: prominent 1st-3rd magnitude navigation & constellation stars.
    let bright_stars = eval_star_layer(face, px, 26.0, 0.44, 12.0, 0x13579BDFu);
    // Layer 1: crisp medium 4th-magnitude stars denser along the galactic plane.
    let mid_prob = 0.18 + 0.28 * band_profile;
    let mid_stars = eval_star_layer(face, px, 14.0, mid_prob, 2.2, 0x369CF258u);
    // Layer 2: delicate faint Milky Way background star dust.
    let faint_prob = 0.10 + 0.36 * band_profile;
    let faint_stars = eval_star_layer(face, px, 8.0, faint_prob, 0.45, 0x2468ACE0u);

    let color = max(milky_way + bright_stars + mid_stars + faint_stars, vec3<f32>(0.0));
    let idx = face * size * size + gid.y * size + gid.x;
    cube_texels[idx] = pack_r11g11b10f(color);
}
