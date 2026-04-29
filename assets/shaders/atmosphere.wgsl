// Atmosphere + aerial perspective. For sky pixels (no G-buffer hit): write an
// analytical Rayleigh/Mie-flavoured sky with sun disk. For surface pixels:
// blend the shaded HDR colour toward the in-scattered sky colour as distance
// grows. Output is hdr_b.

struct Params {
    width: u32,
    height: u32,
    preset: u32,
    frame_index: u32,
    overlay_value: u32,
    overlay_max: u32,
    exposure: f32,
    _pad0: f32,
    camera_x: i32,
    camera_y: i32,
    camera_z: i32,
    _pad1: u32,
    camera_yaw: f32,
    camera_pitch: f32,
    camera_fov_degrees: f32,
    _pad2: u32,
    sun_dir_x: f32,
    sun_dir_y: f32,
    sun_dir_z: f32,
    _pad3: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var pos_depth_in: texture_2d<f32>;
@group(0) @binding(2) var hdr_in: texture_2d<f32>;
@group(0) @binding(3) var hdr_out: texture_storage_2d<rgba16float, write>;

const RAYLEIGH_BETA: vec3<f32> = vec3<f32>(0.0058, 0.0135, 0.0331);
const MIE_BETA: f32 = 0.012;
const SUN_TINT: vec3<f32> = vec3<f32>(1.85, 1.55, 1.10);
const ZENITH_TINT: vec3<f32> = vec3<f32>(0.42, 0.62, 0.95);
const HORIZON_TINT: vec3<f32> = vec3<f32>(0.85, 0.88, 0.92);

fn forward_dir() -> vec3<f32> {
    let cp = cos(params.camera_pitch);
    return normalize(vec3<f32>(
        sin(params.camera_yaw) * cp,
        sin(params.camera_pitch),
        -cos(params.camera_yaw) * cp,
    ));
}

fn view_ray(uv: vec2<f32>) -> vec3<f32> {
    let aspect = f32(params.width) / f32(params.height);
    let half_fov = 0.5 * radians(params.camera_fov_degrees);
    let screen = vec2<f32>(
        (uv.x * 2.0 - 1.0) * aspect * tan(half_fov),
        (1.0 - uv.y * 2.0) * tan(half_fov),
    );
    let forward = forward_dir();
    let world_up = vec3<f32>(0.0, 1.0, 0.0);
    let right = normalize(cross(forward, world_up));
    let up = normalize(cross(right, forward));
    return normalize(forward + right * screen.x + up * screen.y);
}

fn sun_dir() -> vec3<f32> {
    return normalize(vec3<f32>(params.sun_dir_x, params.sun_dir_y, params.sun_dir_z));
}

fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = 1.0 + g2 - 2.0 * g * cos_theta;
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(max(denom, 0.0001), 1.5));
}

fn rayleigh_phase(cos_theta: f32) -> f32 {
    return (3.0 / (16.0 * 3.14159265)) * (1.0 + cos_theta * cos_theta);
}

fn sky_radiance(view_dir: vec3<f32>) -> vec3<f32> {
    let sun = sun_dir();
    let height = clamp(view_dir.y * 0.5 + 0.5, 0.0, 1.0);
    let zenith = mix(HORIZON_TINT, ZENITH_TINT, smoothstep(0.05, 0.85, height));
    let cos_theta = clamp(dot(view_dir, sun), -1.0, 1.0);
    let rayleigh = rayleigh_phase(cos_theta);
    let mie = henyey_greenstein(cos_theta, 0.78) * MIE_BETA;
    var color = zenith;
    color += RAYLEIGH_BETA * rayleigh * 12.0;
    color += SUN_TINT * mie * 6.0;

    if (cos_theta > 0.9995) {
        color += SUN_TINT * 25.0;
    } else if (cos_theta > 0.9985) {
        let t = (cos_theta - 0.9985) / 0.0010;
        color += SUN_TINT * (4.0 + t * 12.0);
    }

    if (view_dir.y < 0.0) {
        let depth = clamp(-view_dir.y, 0.0, 1.0);
        color = mix(color, vec3<f32>(0.10, 0.11, 0.13), depth * 0.85);
    }

    // Day/night dimming. When the sun drops below the horizon the sky goes
    // dark blue ("astronomical twilight") with a faint horizon glow tracking
    // the sun's azimuth.
    let day_factor = clamp(sun.y * 1.5 + 0.15, 0.04, 1.0);
    let night_color = vec3<f32>(0.012, 0.018, 0.04);
    color = mix(night_color, color * day_factor, day_factor);

    return max(color, vec3<f32>(0.0));
}

fn extinction_factor(distance: f32) -> vec3<f32> {
    return exp(-distance * (RAYLEIGH_BETA + vec3<f32>(MIE_BETA)) * 0.18);
}

fn aerial_perspective(distance: f32, view_dir: vec3<f32>) -> vec3<f32> {
    let sun = sun_dir();
    let cos_theta = clamp(dot(view_dir, sun), -1.0, 1.0);
    let scatter = ZENITH_TINT * (0.65 + 0.35 * smoothstep(-0.2, 1.0, cos_theta));
    let extinction = extinction_factor(distance);
    return scatter * (vec3<f32>(1.0) - extinction);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let pos_depth = textureLoad(pos_depth_in, coord, 0);
    let uv = vec2<f32>(
        (f32(gid.x) + 0.5) / f32(params.width),
        (f32(gid.y) + 0.5) / f32(params.height),
    );
    let view = view_ray(uv);

    if (pos_depth.w <= 0.0) {
        textureStore(hdr_out, coord, vec4<f32>(sky_radiance(view), 1.0));
        return;
    }

    let surface = textureLoad(hdr_in, coord, 0).rgb;
    let distance = pos_depth.w;
    let attenuated = surface * extinction_factor(distance);
    let inscatter = aerial_perspective(distance, view);
    textureStore(hdr_out, coord, vec4<f32>(attenuated + inscatter, 1.0));
}
