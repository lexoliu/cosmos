// Value noise, shared by every pass that breaks up a flat surface.
//
// Voxel faces are perfectly planar, so without a detail signal a wall reads as
// a single flat colour and the scene looks like untextured blocks. These are
// cheap enough to evaluate per pixel in the shading pass.

fn noise_hash2(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453);
}

fn noise_hash3(p: vec3<f32>) -> f32 {
    return fract(sin(dot(p, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);
}

/// Value noise in [-1, 1], smoothstep-interpolated between lattice points.
fn value_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = noise_hash2(i);
    let b = noise_hash2(i + vec2<f32>(1.0, 0.0));
    let c = noise_hash2(i + vec2<f32>(0.0, 1.0));
    let d = noise_hash2(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 2.0 - 1.0;
}

/// Two octaves: a fine grain plus a broader variation. Enough structure for
/// the eye to latch onto without competing with the voxel silhouettes.
fn surface_detail(uv: vec2<f32>) -> f32 {
    let high = value_noise_2d(uv * 12.0);
    let mid = value_noise_2d(uv * 3.5);
    return high * 0.30 + mid * 0.70;
}

/// Triplanar-ish UV: project onto whichever plane the face normal points out
/// of. Voxel normals are axis-aligned, so one plane is always exactly right
/// and no blending is needed.
fn surface_uv(world_pos: vec3<f32>, normal: vec3<f32>) -> vec2<f32> {
    let abs_n = abs(normal);
    if (abs_n.y >= abs_n.x && abs_n.y >= abs_n.z) {
        return world_pos.xz;
    }
    if (abs_n.x >= abs_n.z) {
        return world_pos.zy;
    }
    return world_pos.xy;
}

/// Tangent basis for a face normal, matching the plane `surface_uv` picked.
fn surface_tangents(normal: vec3<f32>) -> mat2x3<f32> {
    let abs_n = abs(normal);
    if (abs_n.y >= abs_n.x && abs_n.y >= abs_n.z) {
        return mat2x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    }
    if (abs_n.x >= abs_n.z) {
        return mat2x3<f32>(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0));
    }
    return mat2x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0));
}

/// Perturb a geometric normal by the analytic gradient of the detail noise, so
/// the surface catches light unevenly instead of shading as a perfect plane.
/// Uses an orthonormal tangent basis around `geometric` so rotated dynamic
/// VoxelBody faces perturb cleanly within their true tangent plane.
fn perturbed_normal(geometric: vec3<f32>, sample_pos: vec3<f32>, amplitude: f32) -> vec3<f32> {
    let uv = surface_uv(sample_pos, geometric);
    let h = 0.04;
    let dx = (value_noise_2d(uv + vec2<f32>(h, 0.0))
        - value_noise_2d(uv - vec2<f32>(h, 0.0))) / (2.0 * h);
    let dy = (value_noise_2d(uv + vec2<f32>(0.0, h))
        - value_noise_2d(uv - vec2<f32>(0.0, h))) / (2.0 * h);
    let basis = basis_around(geometric);
    let perturbed = geometric + basis[0] * (-dx * amplitude) + basis[1] * (-dy * amplitude);
    return normalize(perturbed);
}

/// Three decorrelated values in [0, 1) from an integer seed.
///
/// Every pass that jitters a sample -- GI's hemisphere direction, the shadow
/// ray's offset within the sun's disc -- needs the same thing: a per-pixel,
/// per-frame value that does not band. `sin`-based hashes do band at the
/// magnitudes pixel coordinates reach, so this mixes the bits instead.
fn hash3(p: vec3<u32>) -> vec3<f32> {
    let h = p.xyz ^ (p.yzx >> vec3<u32>(13u, 17u, 5u));
    let s = h * vec3<u32>(0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
    return vec3<f32>(s & vec3<u32>(0x00FFFFFFu)) / 16777216.0;
}

/// An orthonormal basis around `n`. Used wherever a direction has to be
/// perturbed within a cone or hemisphere about it.
fn basis_around(n: vec3<f32>) -> mat2x3<f32> {
    let helper = select(
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(1.0, 0.0, 0.0),
        abs(n.y) > 0.95,
    );
    let t = normalize(cross(helper, n));
    return mat2x3<f32>(t, cross(n, t));
}

/// Integer lattice hashing avoids trigonometric banding far from the origin.
fn proc_hash3_i32(cell: vec3<i32>) -> f32 {
    var h = (u32(cell.x) * 0x9E3779B1u)
        ^ (u32(cell.y) * 0x85EBCA77u)
        ^ (u32(cell.z) * 0xC2B2AE3Du);
    h = (h ^ (h >> 16u)) * 0x45D9F3Bu;
    h = h ^ (h >> 16u);
    return f32(h & 0x00FFFFFFu) / 16777216.0;
}

/// C^2-continuous 3D value noise in `[0, 1]` using quintic Hermite interpolation.
fn value_noise_3d(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    let n000 = proc_hash3_i32(i + vec3<i32>(0, 0, 0));
    let n100 = proc_hash3_i32(i + vec3<i32>(1, 0, 0));
    let n010 = proc_hash3_i32(i + vec3<i32>(0, 1, 0));
    let n110 = proc_hash3_i32(i + vec3<i32>(1, 1, 0));
    let n001 = proc_hash3_i32(i + vec3<i32>(0, 0, 1));
    let n101 = proc_hash3_i32(i + vec3<i32>(1, 0, 1));
    let n011 = proc_hash3_i32(i + vec3<i32>(0, 1, 1));
    let n111 = proc_hash3_i32(i + vec3<i32>(1, 1, 1));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);

    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);

    return mix(nxy0, nxy1, u.z);
}
