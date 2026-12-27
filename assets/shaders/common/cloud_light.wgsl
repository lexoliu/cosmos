@group(0) @binding(21) var cloud_light_map: texture_2d<f32>;

// Surface receivers see nearly parallel sunlight, but rays from two
// different positions cross the cloud base at different points. Project
// each receiver to the lower third of the cloud layer, where most cloud
// water collects, and look up the corresponding camera ray.
fn cloud_visibility(world: vec3<f32>, sun: vec3<f32>) -> f32 {
    if (atmo.cloud_shell.w <= 1e-4) {
        return 1.0;
    }
    let relative = world - camera_origin();
    let origin = relative - atmo.planet_center_radius.xyz;
    let radius = atmo.planet_center_radius.w + mix(atmo.cloud_shell.x, atmo.cloud_shell.y, 1.0 / 3.0);
    let shell = atmo_intersect_sphere(origin, sun, vec3<f32>(0.0), radius);
    if (shell.y <= 0.0) {
        return 1.0;
    }
    let distance = select(shell.y, shell.x, shell.x > 0.0);
    let direction = normalize(relative + distance * sun);
    let cloud = textureSampleLevel(cloud_light_map, linear_sampler, cloud_uv(direction), 0.0);
    return 1.0 - cloud.a;
}

fn cloud_reflection(dir: vec3<f32>, sky: vec3<f32>) -> vec3<f32> {
    if (atmo.cloud_shell.w <= 1e-4) {
        return sky;
    }
    let cloud = textureSampleLevel(cloud_light_map, linear_sampler, cloud_uv(dir), 0.0);
    return sky * (1.0 - cloud.a) + cloud.rgb;
}
