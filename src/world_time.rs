//! Planet-fixed sky coordinates for the authoritative simulation clock.

use cosmos_core::material::MaterialRegistry;
use cosmos_engine::config::TICK_RATE;
use cosmos_planet::{PlanetDef, SatelliteDef};
use cosmos_render::PlanetImpostorGpu;
use glam::{DQuat, DVec3};

/// Start in mid-morning (35% of a rotation) on the chosen planet.
#[must_use]
pub fn new_world_tick(planet: &PlanetDef) -> u64 {
    let day = planet.rotation_period_ticks(TICK_RATE);
    (day / 20) * 7 + (day % 20) * 7 / 20
}

/// Eight conventional lunar phases measured from conjunction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoonPhase {
    /// Unlit new moon near solar conjunction.
    New,
    /// Growing thin crescent moon visible after sunset.
    WaxingCrescent,
    /// Half-lit first-quarter moon high in the evening sky.
    FirstQuarter,
    /// Nearly full waxing gibbous moon.
    WaxingGibbous,
    /// Fully illuminated moon opposing the sun at midnight.
    Full,
    /// Shrinking waning gibbous moon.
    WaningGibbous,
    /// Half-lit last-quarter moon high in the pre-dawn sky.
    LastQuarter,
    /// Thin waning crescent moon visible before sunrise.
    WaningCrescent,
}

/// Classify the configured satellite's orbital phase at the current tick.
#[must_use]
pub fn moon_phase(satellite: &SatelliteDef, tick: u64) -> MoonPhase {
    let f = satellite.orbital_angle(tick, TICK_RATE) / std::f64::consts::TAU;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let octant = (f.mul_add(8.0, 0.5).floor() as u32) % 8;
    match octant {
        0 => MoonPhase::New,
        1 => MoonPhase::WaxingCrescent,
        2 => MoonPhase::FirstQuarter,
        3 => MoonPhase::WaxingGibbous,
        4 => MoonPhase::Full,
        5 => MoonPhase::WaningGibbous,
        6 => MoonPhase::LastQuarter,
        _ => MoonPhase::WaningCrescent,
    }
}

/// Unit direction in the rotating frame of the parent. The line of nodes
/// passes through the midnight meridian. Positive inclination lifts a waxing
/// moon north of the equator and retrograde orbits reverse at π radians.
#[must_use]
pub fn moon_direction(parent: &PlanetDef, satellite: &SatelliteDef, tick: u64) -> DVec3 {
    let pole = DVec3::from_array(parent.spin_axis());
    let rotation = f64::from(parent.rotation_phase(tick, TICK_RATE)) * std::f64::consts::TAU;
    let midnight = DVec3::X.cross(pole);
    let (sin_i, cos_i) = f64::from(satellite.inclination_rad).sin_cos();
    let (sin_a, cos_a) = satellite.orbital_angle(tick, TICK_RATE).sin_cos();
    let in_orbit = midnight * cos_a + (pole * sin_i - DVec3::X * cos_i) * sin_a;
    DQuat::from_axis_angle(pole, rotation) * in_orbit
}

/// Project natural satellites from parent-centred orbits into the camera frame.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "only relative distances and body radii are converted for the GPU"
)]
pub fn satellite_impostors<'a>(
    parent: &'a PlanetDef,
    materials: &'a MaterialRegistry,
    tick: u64,
    camera_origin: [i64; 3],
    camera_offset: [f32; 3],
) -> impl Iterator<Item = PlanetImpostorGpu> + 'a {
    let center = DVec3::new(
        (parent.center.x - camera_origin[0]) as f64,
        (parent.center.y - camera_origin[1]) as f64,
        (parent.center.z - camera_origin[2]) as f64,
    ) - DVec3::from(camera_offset.map(f64::from));
    parent.satellites.iter().map(move |sat| {
        let relative = center + moon_direction(parent, sat, tick) * sat.orbit_radius_m;
        let [r, g, b] = materials[sat.surface_material].optical.albedo;
        PlanetImpostorGpu {
            rel_center_radius: relative.as_vec3().extend(sat.radius_m as f32).to_array(),
            albedo_atmosphere: [r, g, b, 0.0],
            atmo_tint_density: [0.0; 4],
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cosmos_engine::sun_direction_for_planet;

    #[test]
    fn all_new_worlds_start_in_their_local_morning() {
        let planets = cosmos_compiled_assets::planets();
        for planet in planets.iter() {
            let tick = new_world_tick(planet);
            assert!((planet.rotation_phase(tick, TICK_RATE) - 0.35).abs() < 0.001);
            assert!(sun_direction_for_planet(tick, planet, TICK_RATE).y > 0.0);
        }
        assert_eq!(new_world_tick(planets.get_by_name("start").unwrap()), 8400);
    }

    #[test]
    fn inclined_orbit_keeps_phase_across_day_boundaries_and_large_ticks() {
        let planets = cosmos_compiled_assets::planets();
        let start = planets.get_by_name("start").unwrap();
        let moon = &start.satellites[0];
        let day = start.rotation_period_ticks(TICK_RATE);
        let month = 6 * day;
        for (tick, phase, alignment) in [
            (0, MoonPhase::New, 1.0),
            (month / 4, MoonPhase::FirstQuarter, 0.0),
            (month / 2, MoonPhase::Full, -1.0),
            (month * 3 / 4, MoonPhase::LastQuarter, 0.0),
        ] {
            let dir = moon_direction(start, moon, tick);
            let sun = sun_direction_for_planet(tick, start, TICK_RATE).as_dvec3();
            assert_eq!(moon_phase(moon, tick), phase);
            assert!((dir.dot(sun) - alignment).abs() < 1e-6);
            assert!((dir.length() - 1.0).abs() < 1e-10);
        }
        let quarter = moon_direction(start, moon, month / 4);
        assert!(
            (quarter.dot(DVec3::from_array(start.spin_axis()))
                - f64::from(moon.inclination_rad).sin())
            .abs()
                < 1e-8
        );
        assert_eq!(
            moon_direction(start, moon, u64::MAX),
            moon_direction(start, moon, u64::MAX % month)
        );
    }

    #[test]
    fn satellites_use_their_own_radius_material_and_viewer_parallax() {
        let planets = cosmos_compiled_assets::planets();
        let materials = cosmos_compiled_assets::materials();
        for parent in planets.iter() {
            let c = parent.center;
            let origin = [c.x, c.y, c.z];
            let bodies: Vec<_> =
                satellite_impostors(parent, &materials, 0, origin, [0.0; 3]).collect();
            assert_eq!(bodies.len(), parent.satellites.len());
            for (body, sat) in bodies.iter().zip(&parent.satellites) {
                let [x, y, z, r] = body.rel_center_radius;
                let distance = glam::Vec3::new(x, y, z).length();
                assert!((f64::from(distance) - sat.orbit_radius_m).abs() < 0.01);
                assert!(
                    (f64::from(r) - f64::from(i32::try_from(sat.radius_m).unwrap())).abs() < 0.01
                );
                assert_eq!(
                    body.albedo_atmosphere[..3],
                    materials[sat.surface_material].optical.albedo
                );
            }
            let moved = satellite_impostors(
                parent,
                &materials,
                0,
                [c.x + 12, c.y, c.z],
                [0.25, 0.0, 0.0],
            );
            for (old, new) in bodies.iter().zip(moved) {
                assert!((old.rel_center_radius[0] - new.rel_center_radius[0] - 12.25).abs() < 0.01);
            }
        }
    }
}
