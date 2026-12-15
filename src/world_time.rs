//! World clock: how a tick count maps onto the sun and moon positions in the sky.
//!
//! This lived in the client runtime, which meant the session that owns the tick
//! counter could not see it — and so a new world started at tick zero without
//! anyone noticing that tick zero is midnight.

use cosmos_render::{PlanetImpostorDesc, PlanetImpostorGpu};

/// Ticks in a full day/night cycle. At the 20 Hz simulation rate this is a
/// twenty-minute day, matching the pace of the genre.
pub const DAY_LENGTH_TICKS: u64 = 24_000;

/// Number of in-game days in a complete synodic lunar phase cycle (New -> Full -> New).
pub const SYNODIC_MONTH_DAYS: u64 = 8;

/// ~22.4 degrees, close to Earth's.
const AXIAL_TILT_RADIANS: f32 = 0.39;

/// ~5.14 degrees, Earth's Moon orbital inclination relative to the ecliptic.
const LUNAR_INCLINATION_RADIANS: f32 = 0.0897;

/// Initial synodic lunar phase offset on day 0 (~Waxing Gibbous) so the very
/// first night showcases a prominent illuminated moon before cycling through
/// Full, Waning, New, and Waxing Crescent over the 8-day lunar month.
const INITIAL_LUNAR_PHASE_OFFSET: f32 = 0.375;

/// Distance from the viewer to the natural moon impostor in metres.
const MOON_ORBIT_DISTANCE_M: f64 = 240_000.0;

/// Visual radius of the natural moon impostor in metres (~3.0° angular radius).
const MOON_VISUAL_RADIUS_M: f32 = 12_500.0;

/// Tick a fresh world starts at: mid-morning.
///
/// Tick zero is midnight, so a new game used to open in the dark with nothing
/// visible and no way to make light yet — the worst possible first minute of a
/// survival game. Starting just after dawn gives a full day to find shelter,
/// which is what the opening hint tells the player to do.
pub const NEW_WORLD_TICK: u64 = DAY_LENGTH_TICKS * 7 / 20;

/// Eight canonical synodic lunar phases across the 8-day lunar cycle.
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

fn solar_orbital_angle(world_tick: u64) -> f32 {
    const _: () = assert!(DAY_LENGTH_TICKS <= u16::MAX as u64);
    #[allow(clippy::cast_possible_truncation)]
    const DAY_LENGTH_U16: u16 = DAY_LENGTH_TICKS as u16;
    #[allow(clippy::cast_possible_truncation)]
    let tick_in_day = (world_tick % DAY_LENGTH_TICKS) as u16;
    let phase = f32::from(tick_in_day) / f32::from(DAY_LENGTH_U16);
    phase.mul_add(std::f32::consts::TAU, -std::f32::consts::FRAC_PI_2)
}

fn unit_direction_from_orbital_angle(angle: f32, tilt_radians: f32) -> [f32; 3] {
    let (sin_a, cos_a) = angle.sin_cos();
    let (tilt_sin, tilt_cos) = tilt_radians.sin_cos();
    // Rotate the basic (cos, sin, 0) orbital vector about X by the tilt so
    // celestial bodies arc across the sky rather than along the equator.
    let x = cos_a;
    let y = sin_a * tilt_cos;
    let z = sin_a * tilt_sin;
    let length = f32::mul_add(z, z, f32::mul_add(y, y, x * x))
        .sqrt()
        .max(1e-4);
    [x / length, y / length, z / length]
}

/// Unit sun direction for a tick.
///
/// `y > 0` is daytime, `y < 0` night. Sunrise is at phase 0.25.
#[must_use]
pub fn sun_direction(world_tick: u64) -> [f32; 3] {
    unit_direction_from_orbital_angle(solar_orbital_angle(world_tick), AXIAL_TILT_RADIANS)
}

/// Continuous synodic lunar phase in `[0.0, 1.0)`:
/// `0.0` = New Moon, `0.25` = First Quarter, `0.5` = Full Moon, `0.75` = Last Quarter.
#[must_use]
pub fn moon_phase_fraction(world_tick: u64) -> f32 {
    const SYNODIC_TICKS: u64 = DAY_LENGTH_TICKS * SYNODIC_MONTH_DAYS;
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let raw = (((world_tick % SYNODIC_TICKS) as f64) / (SYNODIC_TICKS as f64)) as f32;
    (raw + INITIAL_LUNAR_PHASE_OFFSET).rem_euclid(1.0)
}

/// Discrete 8-phase lunar classification for HUD/diagnostics and tests.
#[must_use]
pub fn moon_phase(world_tick: u64) -> MoonPhase {
    let f = moon_phase_fraction(world_tick);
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

/// Unit moon direction for a tick derived from the synodic phase angle and
/// inclined lunar orbital plane.
///
/// At Full Moon (`phase = 0.5`) the moon opposes the sun (`moon_dir ≈ -sun_dir`),
/// rising high overhead at midnight with 100% solar illumination; at Quarter
/// phases it sits ~90° from the sun, producing crisp half-moon illumination.
#[must_use]
pub fn moon_direction(world_tick: u64) -> [f32; 3] {
    let phase = moon_phase_fraction(world_tick);
    let moon_angle = phase.mul_add(-std::f32::consts::TAU, solar_orbital_angle(world_tick));
    let lunar_tilt = LUNAR_INCLINATION_RADIANS
        .mul_add((phase * std::f32::consts::TAU).sin(), AXIAL_TILT_RADIANS);
    unit_direction_from_orbital_angle(moon_angle, lunar_tilt)
}

/// Build the GPU impostor descriptor for the planet's natural moon at `world_tick`.
#[must_use]
pub fn moon_impostor(
    world_tick: u64,
    camera_origin: [i64; 3],
    camera_offset: [f32; 3],
) -> PlanetImpostorGpu {
    let dir = moon_direction(world_tick);
    #[allow(clippy::cast_possible_truncation)]
    let center_m = [
        camera_origin[0].saturating_add((f64::from(dir[0]) * MOON_ORBIT_DISTANCE_M).round() as i64),
        camera_origin[1].saturating_add((f64::from(dir[1]) * MOON_ORBIT_DISTANCE_M).round() as i64),
        camera_origin[2].saturating_add((f64::from(dir[2]) * MOON_ORBIT_DISTANCE_M).round() as i64),
    ];
    let desc = PlanetImpostorDesc {
        center_m,
        radius_m: MOON_VISUAL_RADIUS_M,
        albedo: [0.80, 0.80, 0.77],
        atmosphere_height_m: 0.0,
        atmosphere_tint: [0.0, 0.0, 0.0],
        atmosphere_intensity: 0.0,
    };
    PlanetImpostorGpu::from_desc(&desc, camera_origin, camera_offset)
}

#[cfg(test)]
mod tests {
    use super::{
        DAY_LENGTH_TICKS, MoonPhase, NEW_WORLD_TICK, SYNODIC_MONTH_DAYS, moon_direction,
        moon_impostor, moon_phase, moon_phase_fraction, sun_direction,
    };

    #[test]
    fn midnight_puts_the_sun_below_the_horizon() {
        assert!(sun_direction(0)[1] < 0.0);
    }

    #[test]
    fn noon_puts_the_sun_high() {
        assert!(sun_direction(DAY_LENGTH_TICKS / 2)[1] > 0.8);
    }

    /// The regression this constant exists for: a new world opened at midnight.
    #[test]
    fn a_new_world_starts_in_daylight() {
        let up = sun_direction(NEW_WORLD_TICK)[1];
        assert!(up > 0.3, "new world starts with the sun at y = {up}");
    }

    #[test]
    fn the_direction_is_a_unit_vector_at_every_phase() {
        for tick in (0..DAY_LENGTH_TICKS).step_by(97) {
            let [x, y, z] = sun_direction(tick);
            let length = f32::mul_add(z, z, f32::mul_add(y, y, x * x)).sqrt();
            assert!(
                (length - 1.0).abs() < 1e-4,
                "tick {tick} gave length {length}"
            );

            let [mx, my, mz] = moon_direction(tick);
            let m_len = f32::mul_add(mz, mz, f32::mul_add(my, my, mx * mx)).sqrt();
            assert!(
                (m_len - 1.0).abs() < 1e-4,
                "moon tick {tick} gave length {m_len}"
            );
        }
    }

    #[test]
    fn lunar_cycle_visits_all_eight_phases_and_full_moon_opposes_sun() {
        let mut seen = Vec::new();
        for day in 0..SYNODIC_MONTH_DAYS {
            let tick = day * DAY_LENGTH_TICKS;
            let phase = moon_phase(tick);
            if !seen.contains(&phase) {
                seen.push(phase);
            }
            if phase == MoonPhase::Full {
                let s = sun_direction(tick);
                let m = moon_direction(tick);
                let dot = s[2].mul_add(m[2], s[1].mul_add(m[1], s[0] * m[0]));
                assert!(
                    dot < -0.95 && m[1] > 0.7,
                    "full moon at midnight must oppose the sun high in the sky (dot={dot}, m={m:?}, f={})",
                    moon_phase_fraction(tick)
                );
            }
            if phase == MoonPhase::FirstQuarter || phase == MoonPhase::LastQuarter {
                let s = sun_direction(tick);
                let m = moon_direction(tick);
                let dot = s[2].mul_add(m[2], s[1].mul_add(m[1], s[0] * m[0]));
                assert!(
                    dot.abs() < 0.15,
                    "quarter moon must sit near quadrature to the sun (dot={dot})"
                );
            }
        }
        assert_eq!(seen.len(), 8, "8-day lunar month must visit all 8 phases");
        let gpu = moon_impostor(DAY_LENGTH_TICKS, [0, 5015, 0], [0.5, 1.62, 0.5]);
        assert!(gpu.rel_center_radius[3] > 1000.0);
    }
}
