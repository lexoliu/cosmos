// Lambert azimuthal equal-area projection, scaled to a unit disc. Keep
// the singularity on the far side of the ground (or behind an orbital viewer).
fn cloud_pole() -> vec3<f32> {
    let orbital = atmo.solar_irradiance_alt.w >= atmo.cloud_shell.y;
    return select(params.local_up, -params.local_up, orbital);
}

fn cloud_direction(xy: vec2<f32>) -> vec3<f32> {
    let pole = cloud_pole();
    let frame = basis_around(pole);
    let r2 = dot(xy, xy);
    return (frame * xy) * (2.0 * sqrt(max(1.0 - r2, 0.0))) + pole * (1.0 - 2.0 * r2);
}

fn cloud_uv(dir: vec3<f32>) -> vec2<f32> {
    let pole = cloud_pole();
    let tangent = transpose(basis_around(pole)) * dir;
    let xy = tangent * inverseSqrt(max(2.0 + 2.0 * dot(dir, pole), 1e-8));
    return 0.5 * (vec2<f32>(1.0) + xy);
}
