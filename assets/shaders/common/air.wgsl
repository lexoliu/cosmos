// Single and multiple scattering in one homogeneous segment of a camera ray.
// Both the perspective volume and the reference integrator use the same LUTs.
struct AirSegment {
    transmission: vec3<f32>,
    scatter: vec3<f32>,
}

fn air_segment(p: vec3<f32>, dt: f32, sun: vec3<f32>, phase: vec2<f32>,
               direct_visibility: vec3<f32>) -> AirSegment {
    let radius = max(atmo.planet_center_radius.w, 1.0);
    let top = max(atmo.atmo_radii_scales.x, radius + 1.0);
    let distance = length(p);
    let r = max(distance, radius);
    let sun_mu = dot(p / max(distance, 1e-4), sun);
    let density = atmo_density_at(r - radius, atmo);
    let rayleigh = atmo.rayleigh_scattering.rgb * density.x;
    let mie = atmo.mie_scattering_extinction.rgb * density.y;
    let sigma = max(atmo_extinction_from_density(density, atmo), vec3<f32>(1e-7));

    let t_uv = transmittance_lut_uv(r, sun_mu, radius, top);
    let beam = textureSampleLevel(transmittance_lut, linear_sampler, t_uv, 0.0).rgb;
    let ms_uv = multiscatter_lut_uv(r, sun_mu, radius, top);
    let ambient = textureSampleLevel(multiscatter_lut, linear_sampler, ms_uv, 0.0).rgb;
    let horizon = -sqrt(max(1.0 - (radius/r) * (radius/r), 0.0));
    let sunlit = smoothstep(horizon - 0.04, horizon + 0.04, sun_mu);
    let twilight = smoothstep(horizon - 0.14, horizon + 0.06, sun_mu);
    let single = (rayleigh * phase.x + mie * phase.y) * beam * sunlit * direct_visibility;
    let multiple = (rayleigh + mie) * ambient * twilight;
    let transmission = exp(-sigma * dt);
    let integral = (vec3<f32>(1.0) - transmission) / sigma;
    return AirSegment(transmission, (single + multiple) * atmo.solar_irradiance_alt.rgb * integral);
}
