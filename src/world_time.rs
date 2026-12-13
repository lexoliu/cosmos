//! World clock: how a tick count maps onto the sun's position in the sky.
//!
//! This lived in the client runtime, which meant the session that owns the tick
//! counter could not see it — and so a new world started at tick zero without
//! anyone noticing that tick zero is midnight.

/// Ticks in a full day/night cycle. At the 20 Hz simulation rate this is a
/// twenty-minute day, matching the pace of the genre.
pub const DAY_LENGTH_TICKS: u64 = 24_000;

/// ~22.4 degrees, close to Earth's.
const AXIAL_TILT_RADIANS: f32 = 0.39;

/// Tick a fresh world starts at: mid-morning.
///
/// Tick zero is midnight, so a new game used to open in the dark with nothing
/// visible and no way to make light yet — the worst possible first minute of a
/// survival game. Starting just after dawn gives a full day to find shelter,
/// which is what the opening hint tells the player to do.
pub const NEW_WORLD_TICK: u64 = DAY_LENGTH_TICKS * 7 / 20;

/// Unit sun direction for a tick.
///
/// `y > 0` is daytime, `y < 0` night. Sunrise is at phase 0.25.
#[must_use]
pub fn sun_direction(world_tick: u64) -> [f32; 3] {
    const _: () = assert!(DAY_LENGTH_TICKS <= u16::MAX as u64);
    #[allow(clippy::cast_possible_truncation)]
    const DAY_LENGTH_U16: u16 = DAY_LENGTH_TICKS as u16;
    #[allow(clippy::cast_possible_truncation)]
    let tick_in_day = (world_tick % DAY_LENGTH_TICKS) as u16;
    let phase = f32::from(tick_in_day) / f32::from(DAY_LENGTH_U16);
    let angle = phase.mul_add(std::f32::consts::TAU, -std::f32::consts::FRAC_PI_2);
    let (sin_a, cos_a) = angle.sin_cos();
    let (tilt_sin, tilt_cos) = AXIAL_TILT_RADIANS.sin_cos();
    // Rotate the basic (cos, sin, 0) sun position about X by the axial tilt so
    // the sun arcs across the sky rather than along the equator.
    let x = cos_a;
    let y = sin_a * tilt_cos;
    let z = sin_a * tilt_sin;
    let length = f32::mul_add(z, z, f32::mul_add(y, y, x * x))
        .sqrt()
        .max(1e-4);
    [x / length, y / length, z / length]
}

#[cfg(test)]
mod tests {
    use super::{DAY_LENGTH_TICKS, NEW_WORLD_TICK, sun_direction};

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
        }
    }
}
