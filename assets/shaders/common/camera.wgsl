// Camera and sun basis, shared by every pass that casts a ray.
//
// These read the module-scope `params` the including shader declares, so they
// work whichever binding index that pass uses.

/// Eye position: the camera voxel plus the sub-voxel offset the client sends.
///
/// The offset used to be hardcoded to half a voxel in x/z and eye height in y,
/// which pinned the eye to the centre of a voxel — the camera could only ever
/// stand on the lattice. Splitting the position this way keeps full precision
/// however far the player walks from the origin, which a plain f32 world
/// position would not.
fn camera_origin() -> vec3<f32> {
    return vec3<f32>(
        f32(params.camera_x) + params.camera_frac_x,
        f32(params.camera_y) + params.camera_frac_y,
        f32(params.camera_z) + params.camera_frac_z,
    );
}

fn forward_dir() -> vec3<f32> {
    let cp = cos(params.camera_pitch);
    return normalize(vec3<f32>(
        sin(params.camera_yaw) * cp,
        sin(params.camera_pitch),
        -cos(params.camera_yaw) * cp,
    ));
}

/// Orthonormal camera basis.
///
/// Deriving `right` from `cross(forward, up)` collapses when the camera looks
/// straight up or down, which produced a NaN basis and a black frame at the
/// pitch limits. Yaw alone defines `right` for a camera with no roll, so it is
/// built from yaw directly and stays valid at every pitch.
fn camera_basis() -> mat3x3<f32> {
    let forward = forward_dir();
    let right = vec3<f32>(cos(params.camera_yaw), 0.0, sin(params.camera_yaw));
    let up = cross(right, forward);
    return mat3x3<f32>(right, up, forward);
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

fn sun_dir() -> vec3<f32> {
    return normalize(vec3<f32>(params.sun_dir_x, params.sun_dir_y, params.sun_dir_z));
}

/// Daylight factor: full above the horizon, zero at night, with a short dusk
/// ramp so the transition is not a hard cut.
fn sun_strength() -> f32 {
    return clamp(sun_dir().y * 1.4 + 0.05, 0.0, 1.0);
}
