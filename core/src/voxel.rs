use serde::{Deserialize, Serialize};

/// Material registry identifier (`0` = vacuum/none, `1` = `air`).
pub type MaterialId = u16;

/// Reserved material ID representing the absence of solid or fluid material.
pub const VACUUM_MATERIAL_ID: MaterialId = 0;

/// Decode the occupied fraction of a one-metre liquid cell. A gas level
/// represents density instead and does not define a free surface.
#[must_use]
pub fn decode_liquid_fraction(level: u8) -> f64 {
    f64::from(level) / f64::from(u8::MAX)
}

/// Reserved material ID for standard planetary air (`Phase::Gas`).
pub const AIR_MATERIAL_ID: MaterialId = 1;

/// Fixed-point temperature resolution: `raw = round(kelvin * 16.0)`, `K = raw / 16.0`.
pub const TEMPERATURE_UNITS_PER_KELVIN: f32 = 16.0;

/// Fixed-point pressure resolution: `raw = round(pascal / 16.0)`, `Pa = raw * 16.0`.
pub const PASCALS_PER_PRESSURE_UNIT: f32 = 16.0;

/// Default voxel temperature in kelvin (`293.0 K`, exact in `1/16 K` fixed-point).
pub const DEFAULT_TEMPERATURE_KELVIN: f32 = 293.0;

/// Standard sea-level atmospheric pressure in pascals (`1 atm = 101 325 Pa`).
pub const STANDARD_ATMOSPHERE_PASCAL: f32 = 101_325.0;

/// Maximum representable fixed-point temperature in kelvin (`4095.9375 K`).
pub const MAX_ENCODABLE_TEMPERATURE_KELVIN: f32 = u16::MAX as f32 / TEMPERATURE_UNITS_PER_KELVIN;

/// Maximum representable fixed-point pressure in pascals (`1 048 560 Pa`).
pub const MAX_ENCODABLE_PRESSURE_PASCAL: f32 = u16::MAX as f32 * PASCALS_PER_PRESSURE_UNIT;

const DEFAULT_TEMPERATURE_RAW: u16 = 4688; // 293.0 K * 16.0

/// Encodes a temperature in kelvin into the voxel fixed-point representation (`round(K * 16.0)`).
///
/// Values `<= 0.0` or `NaN` clamp to `0`; values above `MAX_ENCODABLE_TEMPERATURE_KELVIN`
/// saturate at `u16::MAX`.
#[must_use]
pub fn encode_temperature_kelvin(kelvin: f32) -> u16 {
    if !kelvin.is_finite() {
        return if kelvin.is_sign_positive() && kelvin.is_infinite() {
            u16::MAX
        } else {
            0
        };
    }
    if kelvin <= 0.0 {
        return 0;
    }
    let scaled = (kelvin * TEMPERATURE_UNITS_PER_KELVIN).round();
    if scaled >= f32::from(u16::MAX) {
        u16::MAX
    } else {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "scaled is finite, non-negative, rounded, and strictly below u16::MAX"
        )]
        let raw = scaled as u16;
        raw
    }
}

/// Decodes a fixed-point temperature value into kelvin (`raw / 16.0`).
#[must_use]
pub const fn decode_temperature_kelvin(raw: u16) -> f32 {
    raw as f32 / TEMPERATURE_UNITS_PER_KELVIN
}

/// Encodes a pressure in pascals into the voxel fixed-point representation (`round(Pa / 16.0)`).
///
/// Values `<= 0.0` or `NaN` clamp to `0`; values above `MAX_ENCODABLE_PRESSURE_PASCAL`
/// saturate at `u16::MAX`.
#[must_use]
pub fn encode_pressure_pascal(pascal: f32) -> u16 {
    if !pascal.is_finite() {
        return if pascal.is_sign_positive() && pascal.is_infinite() {
            u16::MAX
        } else {
            0
        };
    }
    if pascal <= 0.0 {
        return 0;
    }
    let scaled = (pascal / PASCALS_PER_PRESSURE_UNIT).round();
    if scaled >= f32::from(u16::MAX) {
        u16::MAX
    } else {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "scaled is finite, non-negative, rounded, and strictly below u16::MAX"
        )]
        let raw = scaled as u16;
        raw
    }
}

/// Decodes a fixed-point pressure value into pascals (`raw * 16.0`).
#[must_use]
pub const fn decode_pressure_pascal(raw: u16) -> f32 {
    raw as f32 * PASCALS_PER_PRESSURE_UNIT
}

/// Physical payload for one `1 m³` world voxel.
///
/// Raw fixed-point `temperature` (`round(K * 16.0)`) and `pressure` (`round(Pa / 16.0)`)
/// fields are private to `cosmos-core` and must be accessed through the SI conversion
/// methods on `Voxel`.
///
/// Direct access to raw fixed-point fields outside `cosmos-core` is rejected by the compiler:
///
/// ```compile_fail,E0616
/// use cosmos_core::voxel::Voxel;
/// let v = Voxel::VACUUM;
/// let _raw = v.temperature;
/// ```
///
/// ```compile_fail,E0616
/// use cosmos_core::voxel::Voxel;
/// let v = Voxel::VACUUM;
/// let _raw = v.pressure;
/// ```
///
/// ```compile_fail,E0451
/// use cosmos_core::voxel::Voxel;
/// let _v = Voxel {
///     material: 1,
///     fluid_type: 0,
///     fluid_level: 0,
///     temperature: 293,
///     pressure: 0,
/// };
/// ```
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, bitcode::Encode, bitcode::Decode,
)]
pub struct Voxel {
    /// Structural solid material (`0` = no solid block).
    pub material: MaterialId,
    /// Mobile liquid or gas species occupying non-solid space (`0` = none).
    pub fluid_type: MaterialId,
    /// Fill fraction (`0..=255`) for liquids or normalized mass density (`0..=255`) for gases.
    pub fluid_level: u8,
    temperature: u16,
    pressure: u16,
}

impl Voxel {
    /// Empty vacuum voxel at default ambient temperature (`293.0 K`) and `0 Pa`.
    pub const VACUUM: Self = Self {
        material: VACUUM_MATERIAL_ID,
        fluid_type: VACUUM_MATERIAL_ID,
        fluid_level: 0,
        temperature: DEFAULT_TEMPERATURE_RAW,
        pressure: 0,
    };

    /// Constructs a solid voxel at default temperature (`293.0 K`) with no fluid or pressure.
    #[must_use]
    pub const fn solid(material: MaterialId) -> Self {
        Self {
            material,
            fluid_type: VACUUM_MATERIAL_ID,
            fluid_level: 0,
            temperature: DEFAULT_TEMPERATURE_RAW,
            pressure: 0,
        }
    }

    /// Constructs a voxel from SI physical quantities.
    #[must_use]
    pub fn new(
        material: MaterialId,
        fluid_type: MaterialId,
        fluid_level: u8,
        temperature_kelvin: f32,
        pressure_pascal: f32,
    ) -> Self {
        Self {
            material,
            fluid_type,
            fluid_level,
            temperature: encode_temperature_kelvin(temperature_kelvin),
            pressure: encode_pressure_pascal(pressure_pascal),
        }
    }

    /// Returns a copy of this voxel with the specified fluid species and fill level.
    #[must_use]
    pub const fn with_fluid(mut self, fluid_type: MaterialId, fluid_level: u8) -> Self {
        self.fluid_type = fluid_type;
        self.fluid_level = fluid_level;
        self
    }

    /// Returns a copy of this voxel with the specified temperature in kelvin.
    #[must_use]
    pub fn with_temperature_kelvin(mut self, kelvin: f32) -> Self {
        self.set_temperature_kelvin(kelvin);
        self
    }

    /// Returns a copy of this voxel with the specified pressure in pascals.
    #[must_use]
    pub fn with_pressure_pascal(mut self, pascal: f32) -> Self {
        self.set_pressure_pascal(pascal);
        self
    }

    /// Returns the voxel temperature in kelvin (`K`).
    #[must_use]
    pub const fn temperature_kelvin(self) -> f32 {
        decode_temperature_kelvin(self.temperature)
    }

    /// Sets the voxel temperature in kelvin (`K`), clamping to `[0, 4095.9375] K`.
    pub fn set_temperature_kelvin(&mut self, kelvin: f32) {
        self.temperature = encode_temperature_kelvin(kelvin);
    }

    /// Returns the voxel pressure in pascals (`Pa`).
    #[must_use]
    pub const fn pressure_pascal(self) -> f32 {
        decode_pressure_pascal(self.pressure)
    }

    /// Sets the voxel pressure in pascals (`Pa`), clamping to `[0, 1_048_560] Pa`.
    pub fn set_pressure_pascal(&mut self, pascal: f32) {
        self.pressure = encode_pressure_pascal(pascal);
    }

    /// Returns `true` iff this voxel represents vacuum (`material == 0 && fluid_level == 0 && pressure == 0`).
    #[must_use]
    pub const fn is_vacuum(self) -> bool {
        self.material == VACUUM_MATERIAL_ID && self.fluid_level == 0 && self.pressure == 0
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::{
        AIR_MATERIAL_ID, DEFAULT_TEMPERATURE_KELVIN, DEFAULT_TEMPERATURE_RAW,
        MAX_ENCODABLE_PRESSURE_PASCAL, MAX_ENCODABLE_TEMPERATURE_KELVIN, PASCALS_PER_PRESSURE_UNIT,
        STANDARD_ATMOSPHERE_PASCAL, TEMPERATURE_UNITS_PER_KELVIN, Voxel, decode_pressure_pascal,
        decode_temperature_kelvin, encode_pressure_pascal, encode_temperature_kelvin,
    };

    #[test]
    fn voxel_layout_is_ten_bytes() {
        assert_eq!(std::mem::size_of::<Voxel>(), 10);
        assert_eq!(std::mem::align_of::<Voxel>(), 2);
    }

    #[test]
    fn default_temperature_constant_matches_encoder() {
        assert_eq!(
            encode_temperature_kelvin(DEFAULT_TEMPERATURE_KELVIN),
            DEFAULT_TEMPERATURE_RAW
        );
        assert_eq!(
            Voxel::VACUUM.temperature_kelvin(),
            DEFAULT_TEMPERATURE_KELVIN
        );
        assert_eq!(Voxel::VACUUM.pressure_pascal(), 0.0);
        assert!(Voxel::VACUUM.is_vacuum());
    }

    #[test]
    fn vacuum_predicate_matches_spec_criterion() {
        assert!(Voxel::VACUUM.is_vacuum());
        assert!(!Voxel::solid(2).is_vacuum());
        assert!(
            !Voxel::VACUUM
                .with_fluid(AIR_MATERIAL_ID, 128)
                .with_pressure_pascal(STANDARD_ATMOSPHERE_PASCAL)
                .is_vacuum()
        );
        assert!(!Voxel::VACUUM.with_fluid(AIR_MATERIAL_ID, 1).is_vacuum());
        assert!(!Voxel::VACUUM.with_pressure_pascal(16.0).is_vacuum());
        // Gas species tag alone with zero fluid_level and zero pressure is still vacuum.
        assert!(Voxel::VACUUM.with_fluid(AIR_MATERIAL_ID, 0).is_vacuum());
    }

    #[test]
    fn non_finite_and_out_of_range_values_clamp_safely() {
        assert_eq!(encode_temperature_kelvin(f32::NAN), 0);
        assert_eq!(encode_temperature_kelvin(f32::NEG_INFINITY), 0);
        assert_eq!(encode_temperature_kelvin(-50.0), 0);
        assert_eq!(encode_temperature_kelvin(f32::INFINITY), u16::MAX);
        assert_eq!(encode_temperature_kelvin(10_000.0), u16::MAX);

        assert_eq!(encode_pressure_pascal(f32::NAN), 0);
        assert_eq!(encode_pressure_pascal(f32::NEG_INFINITY), 0);
        assert_eq!(encode_pressure_pascal(-100.0), 0);
        assert_eq!(encode_pressure_pascal(f32::INFINITY), u16::MAX);
        assert_eq!(encode_pressure_pascal(10_000_000.0), u16::MAX);
    }

    #[test]
    fn raw_u16_round_trips_losslessly_for_entire_domain() {
        for raw in 0..=u16::MAX {
            assert_eq!(
                encode_temperature_kelvin(decode_temperature_kelvin(raw)),
                raw
            );
            assert_eq!(encode_pressure_pascal(decode_pressure_pascal(raw)), raw);
        }
    }

    #[test]
    fn fluid_type_supports_full_u16_material_id_range() {
        let voxel = Voxel::VACUUM.with_fluid(512, 200);
        assert_eq!(voxel.fluid_type, 512);
        assert_eq!(voxel.fluid_level, 200);
    }

    proptest! {
        #[test]
        fn temperature_si_round_trip_within_half_step(
            kelvin in 0.0f32..=MAX_ENCODABLE_TEMPERATURE_KELVIN,
        ) {
            let mut voxel = Voxel::VACUUM;
            voxel.set_temperature_kelvin(kelvin);
            let decoded = voxel.temperature_kelvin();
            let max_err = 0.5 / TEMPERATURE_UNITS_PER_KELVIN + 1e-6;
            prop_assert!((decoded - kelvin).abs() <= max_err);
        }

        #[test]
        fn pressure_si_round_trip_within_half_step(
            pascal in 0.0f32..=MAX_ENCODABLE_PRESSURE_PASCAL,
        ) {
            let mut voxel = Voxel::VACUUM;
            voxel.set_pressure_pascal(pascal);
            let decoded = voxel.pressure_pascal();
            let max_err = 0.5f32.mul_add(PASCALS_PER_PRESSURE_UNIT, 1e-4);
            prop_assert!((decoded - pascal).abs() <= max_err);
        }
    }
}
