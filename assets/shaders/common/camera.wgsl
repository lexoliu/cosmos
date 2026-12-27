// Camera and sun basis, shared by every pass that casts a ray.
//
// These read the module-scope `params` the including shader declares, so they
// work whichever binding index that pass uses.

/// Eye position: the camera voxel plus the sub-voxel offset the client sends.
fn camera_origin() -> vec3<f32> {
    return vec3<f32>(
        f32(params.camera_x) + params.camera_frac_x,
        f32(params.camera_y) + params.camera_frac_y,
        f32(params.camera_z) + params.camera_frac_z,
    );
}

/// Exact `(curr_camera - prev_camera)` translation in metres, computed by
/// subtracting integer voxel coordinates before fractional offsets so precision
/// stays intact kilometres from the world origin.
fn camera_delta_from_prev() -> vec3<f32> {
    return vec3<f32>(
        f32(params.camera_x - params.prev_camera_x) + (params.camera_frac_x - params.prev_camera_frac_x),
        f32(params.camera_y - params.prev_camera_y) + (params.camera_frac_y - params.prev_camera_frac_y),
        f32(params.camera_z - params.prev_camera_z) + (params.camera_frac_z - params.prev_camera_frac_z),
    );
}

fn forward_dir_for(yaw: f32, pitch: f32) -> vec3<f32> {
    let cp = cos(pitch);
    return normalize(vec3<f32>(
        sin(yaw) * cp,
        sin(pitch),
        -cos(yaw) * cp,
    ));
}

fn forward_dir() -> vec3<f32> {
    return forward_dir_for(params.camera_yaw, params.camera_pitch);
}

/// Orthonormal camera basis for arbitrary `(yaw, pitch)`.
fn camera_basis_for(yaw: f32, pitch: f32) -> mat3x3<f32> {
    let forward = forward_dir_for(yaw, pitch);
    let right = vec3<f32>(cos(yaw), 0.0, sin(yaw));
    let up = cross(right, forward);
    return mat3x3<f32>(right, up, forward);
}

fn camera_basis() -> mat3x3<f32> {
    return camera_basis_for(params.camera_yaw, params.camera_pitch);
}

fn prev_camera_basis() -> mat3x3<f32> {
    return camera_basis_for(params.prev_camera_yaw, params.prev_camera_pitch);
}

/// Sub-pixel jittered screen UV for render pixel `pixel` inside the active
/// `(params.width, params.height)` sub-viewport.
fn jittered_screen_uv(pixel: vec2<u32>) -> vec2<f32> {
    return vec2<f32>(
        (f32(pixel.x) + 0.5 + params.jitter_x) / f32(params.width),
        (f32(pixel.y) + 0.5 + params.jitter_y) / f32(params.height),
    );
}

/// Primary ray direction for a normalised screen coordinate.
fn view_ray(uv: vec2<f32>) -> vec3<f32> {
    let aspect = f32(params.width) / f32(params.height);
    let half_fov = 0.5 * radians(params.camera_fov_degrees);
    let screen = vec2<f32>(
        (uv.x * 2.0 - 1.0) * aspect * tan(half_fov),
        (1.0 - uv.y * 2.0) * tan(half_fov),
    );
    let basis = camera_basis();
    return normalize(basis[2] + basis[0] * screen.x + basis[1] * screen.y);
}

/// Project a position expressed relative to the *previous* camera origin into
/// the previous frame's normalised screen UV `[0, 1]^2`. Returns `vec2(-2.0)`
/// when the point lies behind the previous camera plane.
fn project_to_prev_uv(rel_prev: vec3<f32>) -> vec2<f32> {
    let basis = prev_camera_basis();
    let z = dot(rel_prev, basis[2]);
    if (z <= 1e-4) {
        return vec2<f32>(-2.0, -2.0);
    }
    let prev_w = max(params.prev_width, 1u);
    let prev_h = max(params.prev_height, 1u);
    let aspect = f32(prev_w) / f32(prev_h);
    let tan_half = tan(0.5 * radians(params.prev_camera_fov_degrees));
    let x = dot(rel_prev, basis[0]) / (z * aspect * tan_half);
    let y = dot(rel_prev, basis[1]) / (z * tan_half);
    return vec2<f32>(0.5 + 0.5 * x, 0.5 - 0.5 * y);
}

fn sun_dir() -> vec3<f32> {
    return normalize(vec3<f32>(params.sun_dir_x, params.sun_dir_y, params.sun_dir_z));
}

/// Daylight factor: full above the horizon, zero at night, with a short dusk
/// ramp so the transition is not a hard cut.
fn sun_strength() -> f32 {
    return clamp(dot(sun_dir(), params.local_up) * 1.4 + 0.05, 0.0, 1.0);
}

/// Half a pixel in metres on a plane perpendicular to the camera axis.
/// The FOV is vertical, matching view_ray at every aspect ratio.
fn pixel_radius_m(depth: f32) -> f32 {
    return depth * tan(0.5 * radians(params.camera_fov_degrees)) / f32(params.height);
}
