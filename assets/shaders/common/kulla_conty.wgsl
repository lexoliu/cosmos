// Kulla-Conty (2017) 32x32 `R16Float` multi-scattering LUT texture bindings
// and lookup helpers.
//
// Bound at `@group(0) @binding(19)` (`E(mu, roughness)`) and `@binding(20)`
// (`E_avg(roughness)`) so they never collide with pass-specific bindings
// (`0..=11`), ReSTIR light table (`13`), STBN (`14`), material palette (`15`),
// or dynamic VoxelBody buffers (`16..=18`).
//
// Callers must include `common/brdf.wgsl` before this module.

@group(0) @binding(19) var kulla_conty_e_lut: texture_2d<f32>;
@group(0) @binding(20) var kulla_conty_e_avg_lut: texture_2d<f32>;

const KULLA_CONTY_DIM: f32 = 32.0;

/// Bilinear lookup of directional albedo `E(mu, roughness)` from the 32x32
/// `R16Float` Kulla-Conty LUT without requiring a hardware sampler.
fn kulla_conty_e(mu: f32, roughness: f32) -> f32 {
    let max_idx = i32(KULLA_CONTY_DIM) - 1;
    let fx = clamp(clamp(mu, 0.0, 1.0) * KULLA_CONTY_DIM - 0.5, 0.0, KULLA_CONTY_DIM - 1.0);
    let fy = clamp(clamp(roughness, 0.0, 1.0) * KULLA_CONTY_DIM - 0.5, 0.0, KULLA_CONTY_DIM - 1.0);
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let x1 = min(x0 + 1, max_idx);
    let y1 = min(y0 + 1, max_idx);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);

    let e00 = textureLoad(kulla_conty_e_lut, vec2<i32>(x0, y0), 0).r;
    let e10 = textureLoad(kulla_conty_e_lut, vec2<i32>(x1, y0), 0).r;
    let e01 = textureLoad(kulla_conty_e_lut, vec2<i32>(x0, y1), 0).r;
    let e11 = textureLoad(kulla_conty_e_lut, vec2<i32>(x1, y1), 0).r;

    return mix(mix(e00, e10, tx), mix(e01, e11, tx), ty);
}

/// Linear lookup of hemisphere-averaged albedo `E_avg(roughness)` from the
/// 32x1 `R16Float` Kulla-Conty LUT.
fn kulla_conty_e_avg(roughness: f32) -> f32 {
    let max_idx = i32(KULLA_CONTY_DIM) - 1;
    let fy = clamp(clamp(roughness, 0.0, 1.0) * KULLA_CONTY_DIM - 0.5, 0.0, KULLA_CONTY_DIM - 1.0);
    let y0 = i32(floor(fy));
    let y1 = min(y0 + 1, max_idx);
    let ty = fy - f32(y0);

    let a = textureLoad(kulla_conty_e_avg_lut, vec2<i32>(y0, 0), 0).r;
    let b = textureLoad(kulla_conty_e_avg_lut, vec2<i32>(y1, 0), 0).r;
    return mix(a, b, ty);
}

/// Kulla-Conty multi-scattering specular BRDF lobe `f_ms(V, L)` for direct lights.
fn kulla_conty_direct_ms(n_dot_v: f32, n_dot_l: f32, roughness: f32, f0: vec3<f32>) -> vec3<f32> {
    let e_o = kulla_conty_e(n_dot_v, roughness);
    let e_i = kulla_conty_e(n_dot_l, roughness);
    let e_avg = kulla_conty_e_avg(roughness);
    if (e_avg >= 0.9999) {
        return vec3<f32>(0.0);
    }
    let f_ms = kulla_conty_f_ms(f0, e_avg);
    let denom = max(BRDF_PI * (1.0 - e_avg), 1e-4);
    return f_ms * ((1.0 - e_o) * (1.0 - e_i) / denom);
}

/// Kulla-Conty multi-scattering directional weight `F_ms * (1 - E(N·V, r))` for
/// indirect environment / stochastic GGX reflections.
fn kulla_conty_indirect_ms(n_dot_v: f32, roughness: f32, f0: vec3<f32>) -> vec3<f32> {
    let e_o = kulla_conty_e(n_dot_v, roughness);
    let e_avg = kulla_conty_e_avg(roughness);
    let f_ms = kulla_conty_f_ms(f0, e_avg);
    return f_ms * max(1.0 - e_o, 0.0);
}
