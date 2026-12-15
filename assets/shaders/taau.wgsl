// ComputeTAAU — pure-WGSL temporal anti-aliasing and upscaling.
//
// Operates at full output resolution (`output_width x output_height`) over the
// active DRS sub-viewport (`render_width x render_height`) of the pre-allocated
// graph textures. Performs:
//   1. Closest-depth 3x3 velocity dilation over the `rg16float` motion attachment.
//   2. Unjittered sub-pixel reconstruction of the current frame.
//   3. 5-tap Catmull-Rom history reprojection (prevents multi-frame softening).
//   4. YCoCg 3x3 neighbourhood variance clipping + depth/normal disocclusion
//      gating to eliminate disocclusion ghosting on camera or body motion.
//   5. Subtle energy-preserving sharpening scaled by DRS ratio.

struct TaauParams {
    render_width: u32,
    render_height: u32,
    output_width: u32,
    output_height: u32,
    prev_render_width: u32,
    prev_render_height: u32,
    history_valid: u32,
    is_hdr: u32,
    jitter_x: f32,
    jitter_y: f32,
    sharpen_strength: f32,
    reactive_weight: f32,
    cam_delta_x: f32,
    cam_delta_y: f32,
    cam_delta_z: f32,
    _pad0: f32,
}

struct ExposureState {
    value: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> taau: TaauParams;
@group(0) @binding(1) var color_in: texture_2d<f32>;
@group(0) @binding(2) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(3) var prev_pos_depth_in: texture_2d<f32>;
@group(0) @binding(4) var motion_in: texture_2d<f32>;
@group(0) @binding(5) var normal_material_in: texture_2d<u32>;
@group(0) @binding(6) var prev_normal_material_in: texture_2d<u32>;
@group(0) @binding(7) var history_in: texture_2d<f32>;
@group(0) @binding(8) var history_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var<storage, read> exposure: ExposureState;
@group(0) @binding(10) var linear_sampler: sampler;

const MAX_F16_COLOR: f32 = 65504.0;

fn clamp_render(c: vec2<i32>) -> vec2<i32> {
    return vec2<i32>(
        clamp(c.x, 0, max(i32(taau.render_width) - 1, 0)),
        clamp(c.y, 0, max(i32(taau.render_height) - 1, 0)),
    );
}

fn clamp_prev_render(c: vec2<i32>) -> vec2<i32> {
    return vec2<i32>(
        clamp(c.x, 0, max(i32(taau.prev_render_width) - 1, 0)),
        clamp(c.y, 0, max(i32(taau.prev_render_height) - 1, 0)),
    );
}

fn clamp_output(c: vec2<i32>) -> vec2<i32> {
    return vec2<i32>(
        clamp(c.x, 0, max(i32(taau.output_width) - 1, 0)),
        clamp(c.y, 0, max(i32(taau.output_height) - 1, 0)),
    );
}

fn decode_normal_u32(encoded: vec3<u32>) -> vec3<f32> {
    let n = vec3<f32>(
        bitcast<f32>(encoded.x),
        bitcast<f32>(encoded.y),
        bitcast<f32>(encoded.z),
    );
    let len = length(n);
    return select(vec3<f32>(0.0, 1.0, 0.0), n / len, len > 1e-4);
}

/// Reversible Reinhard-like luminance compression for HDR variance clipping so
/// bright emissive highlights do not inflate neighbourhood variance or ghost.
fn compress_color(c: vec3<f32>) -> vec3<f32> {
    let safe = max(c, vec3<f32>(0.0));
    if (taau.is_hdr == 0u) {
        return safe;
    }
    let luma = dot(safe, vec3<f32>(0.2126, 0.7152, 0.0722));
    return safe / (1.0 + luma);
}

fn decompress_color(c: vec3<f32>) -> vec3<f32> {
    let safe = max(c, vec3<f32>(0.0));
    if (taau.is_hdr == 0u) {
        return clamp(safe, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let luma = min(dot(safe, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.9999);
    return clamp(safe / (1.0 - luma), vec3<f32>(0.0), vec3<f32>(MAX_F16_COLOR));
}

fn rgb_to_ycocg(rgb: vec3<f32>) -> vec3<f32> {
    let co = rgb.r - rgb.b;
    let t = rgb.b + co * 0.5;
    let cg = rgb.g - t;
    let y = t + cg * 0.5;
    return vec3<f32>(y, co, cg);
}

fn ycocg_to_rgb(ycocg: vec3<f32>) -> vec3<f32> {
    let t = ycocg.x - ycocg.z * 0.5;
    let g = ycocg.z + t;
    let b = t - ycocg.y * 0.5;
    let r = b + ycocg.y;
    return vec3<f32>(r, g, b);
}

/// Clip `history` toward `center` onto the AABB `[aabb_min, aabb_max]`.
/// Preserves chromaticity better than axis-independent clamping.
fn clip_aabb(aabb_min: vec3<f32>, aabb_max: vec3<f32>, center: vec3<f32>, history: vec3<f32>) -> vec3<f32> {
    let clamped_center = clamp(center, aabb_min, aabb_max);
    let extents = max((aabb_max - aabb_min) * 0.5, vec3<f32>(1e-5));
    let offset = history - clamped_center;
    let units = abs(offset / extents);
    let max_unit = max(units.x, max(units.y, units.z));
    if (max_unit > 1.0) {
        return clamped_center + offset / max_unit;
    }
    return history;
}

/// Hardware bilinear fetch from `history_in` at normalized output UV (1 TMU tap
/// instead of 4 manual `textureLoad`s — cuts 5-tap Catmull-Rom from 20 to 5 loads).
fn sample_history_bilinear(uv: vec2<f32>) -> vec4<f32> {
    let clamped_uv = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    return textureSampleLevel(history_in, linear_sampler, clamped_uv, 0.0);
}

/// 5-tap Catmull-Rom bicubic history lookup (Jimenez / Filmic SMAA) to prevent
/// repeated bilinear reprojection blur across many frames.
fn sample_history_catmull_rom(uv: vec2<f32>) -> vec4<f32> {
    let out_size = vec2<f32>(f32(taau.output_width), f32(taau.output_height));
    let sample_pos = uv * out_size;
    let tex_pos1 = floor(sample_pos - vec2<f32>(0.5, 0.5)) + vec2<f32>(0.5, 0.5);
    let f = sample_pos - tex_pos1;

    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = vec2<f32>(1.0) + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);

    let w12 = w1 + w2;
    let offset12 = w2 / max(w12, vec2<f32>(1e-5));

    let inv_size = vec2<f32>(1.0) / out_size;
    let uv0 = (tex_pos1 - vec2<f32>(1.0, 1.0)) * inv_size;
    let uv3 = (tex_pos1 + vec2<f32>(2.0, 2.0)) * inv_size;
    let uv12 = (tex_pos1 + offset12) * inv_size;

    let s0 = sample_history_bilinear(vec2<f32>(uv12.x, uv0.y)) * (w12.x * w0.y);
    let s1 = sample_history_bilinear(vec2<f32>(uv0.x, uv12.y)) * (w0.x * w12.y);
    let s2 = sample_history_bilinear(vec2<f32>(uv12.x, uv12.y)) * (w12.x * w12.y);
    let s3 = sample_history_bilinear(vec2<f32>(uv3.x, uv12.y)) * (w3.x * w12.y);
    let s4 = sample_history_bilinear(vec2<f32>(uv12.x, uv3.y)) * (w12.x * w3.y);

    let weight_sum = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    let result = (s0 + s1 + s2 + s3 + s4) / max(weight_sum, 1e-5);
    return vec4<f32>(max(result.rgb, vec3<f32>(0.0)), clamp(result.a, 0.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= taau.output_width || gid.y >= taau.output_height) {
        return;
    }
    let out_coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let out_size = vec2<f32>(f32(taau.output_width), f32(taau.output_height));
    let render_size = vec2<f32>(f32(taau.render_width), f32(taau.render_height));
    let out_uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5, 0.5)) / out_size;

    // Continuous render-space coordinate of this output pixel center.
    let render_pos = out_uv * render_size - vec2<f32>(0.5, 0.5);
    let base_render = vec2<i32>(floor(render_pos + vec2<f32>(0.5, 0.5)));

    // 1. Gather 3x3 render-res neighbourhood:
    //    - Unjittered Gaussian-weighted current sample
    //    - YCoCg mean & variance for anti-ghosting AABB
    //    - Closest-depth texel for silhouette-preserving velocity dilation
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var min_ycocg = vec3<f32>(1e20);
    var max_ycocg = vec3<f32>(-1e20);
    var curr_sum = vec3<f32>(0.0);
    var curr_weight_sum = 0.0;

    var closest_depth = 1e30;
    var closest_coord = clamp_render(base_render);
    var closest_pd = vec4<f32>(0.0);
    var center_raw = vec3<f32>(0.0);
    var any_hit = false;

    let unjittered_pos = render_pos - vec2<f32>(taau.jitter_x, taau.jitter_y);
    let is_exact_native_frame0 =
        taau.history_valid == 0u
        && taau.render_width == taau.output_width
        && taau.render_height == taau.output_height
        && abs(taau.jitter_x) < 1e-5
        && abs(taau.jitter_y) < 1e-5;

    for (var dy = -1; dy <= 1; dy += 1) {
        for (var dx = -1; dx <= 1; dx += 1) {
            let tap = clamp_render(base_render + vec2<i32>(dx, dy));
            let raw_rgb = max(textureLoad(color_in, tap, 0).rgb, vec3<f32>(0.0));
            if (dx == 0 && dy == 0) {
                center_raw = raw_rgb;
            }
            let comp = compress_color(raw_rgb);
            let ycocg = rgb_to_ycocg(comp);

            m1 += ycocg;
            m2 += ycocg * ycocg;
            min_ycocg = min(min_ycocg, ycocg);
            max_ycocg = max(max_ycocg, ycocg);

            // Sub-pixel distance from this render sample (including its jitter)
            // to the output pixel center. Support radius 1.0 (tent filter)
            // reconstructs sub-pixel samples accurately without blurring
            // unjittered native pixels across their 3x3 neighbours.
            let sample_offset = vec2<f32>(tap) - unjittered_pos;
            let w = max(1.0 - abs(sample_offset.x), 0.0) * max(1.0 - abs(sample_offset.y), 0.0);
            curr_sum += comp * w;
            curr_weight_sum += w;

            if (dx == 0 || dy == 0) {
                let pd = textureLoad(pos_depth_in, tap, 0);
                if (dx == 0 && dy == 0 && !any_hit) {
                    closest_pd = pd;
                }
                if (pd.w > 0.0 && pd.w < closest_depth) {
                    closest_depth = pd.w;
                    closest_coord = tap;
                    closest_pd = pd;
                    any_hit = true;
                }
            }
        }
    }

    let current_comp = select(
        curr_sum / max(curr_weight_sum, 1e-5),
        compress_color(center_raw),
        is_exact_native_frame0,
    );

    if (taau.history_valid == 0u) {
        let out_rgb = select(decompress_color(current_comp), center_raw, is_exact_native_frame0);
        textureStore(history_out, out_coord, vec4<f32>(out_rgb, 1.0));
        return;
    }

    // 2. Closest-depth velocity dilation (prevents foreground edges leaving
    //    trails over background pixels).
    let motion = textureLoad(motion_in, closest_coord, 0).xy;
    let prev_uv = out_uv + motion;

    if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv >= vec2<f32>(1.0))) {
        let out_rgb = decompress_color(current_comp);
        textureStore(history_out, out_coord, vec4<f32>(out_rgb, 1.0));
        return;
    }

    // 3. Neighbourhood-aware depth/normal disocclusion test against the
    //    previous G-buffer. Checking the 3x3 around `prev_render_coord` avoids
    //    falsely flagging Halton-jittered silhouette edges (where sub-pixel
    //    jitter alternates between foreground and sky/neighbour faces) so TAAU
    //    actually anti-aliases voxel edges instead of flushing history every frame.
    let curr_pd = closest_pd;
    let prev_render_size = vec2<f32>(f32(taau.prev_render_width), f32(taau.prev_render_height));
    let prev_render_coord = clamp_prev_render(vec2<i32>(floor(prev_uv * prev_render_size)));
    let motion_px = length(motion * out_size);

    var disoccluded = false;
    if (motion_px >= 0.15
        || taau.prev_render_width != taau.render_width
        || taau.prev_render_height != taau.render_height)
    {
        let curr_is_sky = curr_pd.w <= 0.0;
        let cam_delta = vec3<f32>(taau.cam_delta_x, taau.cam_delta_y, taau.cam_delta_z);
        let expected_prev_depth = length(curr_pd.xyz + cam_delta);
        let inv_expected_depth = 1.0 / max(expected_prev_depth, 0.5);
        let curr_n = decode_normal_u32(textureLoad(normal_material_in, closest_coord, 0).xyz);
        var found_match = false;

        // Fast-path: check center reprojected texel first (hits on ~98% of interior
        // pixels, cutting 18 previous-frame G-buffer reads down to 1-2).
        let c_prev_pd = textureLoad(prev_pos_depth_in, prev_render_coord, 0);
        let c_prev_sky = c_prev_pd.w <= 0.0;
        if (curr_is_sky) {
            found_match = c_prev_sky;
        } else if (!c_prev_sky) {
            let depth_diff = abs(c_prev_pd.w - expected_prev_depth) * inv_expected_depth;
            if (depth_diff <= 0.12) {
                let prev_n = decode_normal_u32(textureLoad(prev_normal_material_in, prev_render_coord, 0).xyz);
                if (dot(curr_n, prev_n) >= 0.85) {
                    found_match = true;
                }
            }
        }

        if (!found_match) {
            for (var pdy = -1; pdy <= 1; pdy += 1) {
                for (var pdx = -1; pdx <= 1; pdx += 1) {
                    if (pdx == 0 && pdy == 0) {
                        continue;
                    }
                    let ptap = clamp_prev_render(prev_render_coord + vec2<i32>(pdx, pdy));
                    let prev_pd = textureLoad(prev_pos_depth_in, ptap, 0);
                    let prev_is_sky = prev_pd.w <= 0.0;
                    if (curr_is_sky) {
                        if (prev_is_sky) {
                            found_match = true;
                            break;
                        }
                    } else if (!prev_is_sky) {
                        let depth_diff = abs(prev_pd.w - expected_prev_depth) * inv_expected_depth;
                        if (depth_diff <= 0.12) {
                            let prev_n = decode_normal_u32(textureLoad(prev_normal_material_in, ptap, 0).xyz);
                            if (dot(curr_n, prev_n) >= 0.85) {
                                found_match = true;
                                break;
                            }
                        }
                    }
                }
                if (found_match) {
                    break;
                }
            }
        }
        disoccluded = !found_match;
    }

    // 4. Sample reprojected history with 5-tap Catmull-Rom.
    let history_raw = sample_history_catmull_rom(prev_uv);
    let history_comp = compress_color(history_raw.rgb);
    let history_ycocg = rgb_to_ycocg(history_comp);

    // 5. Neighbourhood variance clipping in YCoCg space (Karis / Salvi).
    let mu = m1 / 9.0;
    let sigma = sqrt(max(m2 / 9.0 - mu * mu, vec3<f32>(0.0)));
    let gamma = select(1.25, 0.5, disoccluded);
    let var_min = max(min_ycocg, mu - gamma * sigma);
    let var_max = min(max_ycocg, mu + gamma * sigma);
    let current_ycocg = rgb_to_ycocg(current_comp);
    let clipped_ycocg = clip_aabb(var_min, var_max, current_ycocg, history_ycocg);
    let clipped_comp = max(ycocg_to_rgb(clipped_ycocg), vec3<f32>(0.0));

    // Measure how far history had to be clipped; strong clipping signals
    // disocclusion or sudden lighting changes (e.g. block edit).
    let clip_dist = length(history_ycocg - clipped_ycocg);

    // Base blend factor scales with render-to-output pixel ratio so lower DRS
    // scales accumulate more sub-pixel samples before locking.
    let area_ratio = clamp(
        (render_size.x * render_size.y) / max(out_size.x * out_size.y, 1.0),
        0.25,
        1.0,
    );
    var alpha = mix(0.06, 0.12, area_ratio);
    alpha = max(alpha, clamp(taau.reactive_weight, 0.0, 1.0));
    alpha += clamp(motion_px * 0.015, 0.0, 0.18);
    alpha += clamp(clip_dist * 1.5, 0.0, 0.55);
    if (disoccluded) {
        alpha = max(alpha, 0.75);
    }
    // Keep exposure referenced so every semantic input binding is live.
    let exp_guard = select(1.0, 1.0, exposure.value >= 0.0);
    alpha = clamp(alpha * exp_guard, 0.05, 1.0);

    var resolved_comp = mix(clipped_comp, current_comp, alpha);

    // 6. Subtle contrast-adaptive sharpening when upscaling below native.
    let upscale_active = taau.render_width < taau.output_width || taau.render_height < taau.output_height;
    if (upscale_active && taau.sharpen_strength > 0.0) {
        let mean_rgb = max(ycocg_to_rgb(mu), vec3<f32>(0.0));
        let detail = resolved_comp - mean_rgb;
        let sharpened = resolved_comp + detail * (taau.sharpen_strength * 0.35);
        // Clamp sharpened result to the local neighbourhood bounds to forbid ringing.
        let min_rgb = max(ycocg_to_rgb(min_ycocg), vec3<f32>(0.0));
        let max_rgb = max(ycocg_to_rgb(max_ycocg), vec3<f32>(0.0));
        resolved_comp = clamp(sharpened, min(min_rgb, resolved_comp), max(max_rgb, resolved_comp));
    }

    let out_rgb = decompress_color(resolved_comp);
    textureStore(history_out, out_coord, vec4<f32>(out_rgb, 1.0));
}
