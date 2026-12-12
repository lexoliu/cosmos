//! Internal SI fixed-point voxel conversion bridge.
//!
//! Encodes SI kelvin (`round(K * 16.0)`) and pascals (`round(Pa / 16.0)`) per
//! `specs/03-world-voxel-and-planet-model.md`. Once `cosmos-core` exposes its
//! private-field SI accessors and widened `MaterialId` `fluid_type`, only this
//! module needs to delegate directly to `cosmos_core::voxel::Voxel`.

use cosmos_core::voxel::{MaterialId, Voxel};

pub const TEMPERATURE_UNITS_PER_KELVIN: f32 = 16.0;
pub const PASCALS_PER_PRESSURE_UNIT: f32 = 16.0;
pub const MAX_TEMPERATURE_K: f32 = (u16::MAX as f32) / TEMPERATURE_UNITS_PER_KELVIN;
pub const MAX_PRESSURE_PA: f32 = (u16::MAX as f32) * PASCALS_PER_PRESSURE_UNIT;
pub const STANDARD_AMBIENT_TEMP_K: f32 = 293.15;
pub const DEEP_SPACE_TEMP_K: f32 = 2.7;

#[must_use]
#[inline]
pub fn encode_temperature_kelvin(kelvin: f32) -> u16 {
    if !kelvin.is_finite() {
        return 0;
    }
    (kelvin.clamp(0.0, MAX_TEMPERATURE_K) * TEMPERATURE_UNITS_PER_KELVIN).round() as u16
}

#[must_use]
#[inline]
pub fn temperature_kelvin(voxel: Voxel) -> f32 {
    f32::from(voxel.temperature) / TEMPERATURE_UNITS_PER_KELVIN
}

#[inline]
pub fn set_temperature_kelvin(voxel: &mut Voxel, kelvin: f32) {
    voxel.temperature = encode_temperature_kelvin(kelvin);
}

#[must_use]
#[inline]
pub fn encode_pressure_pascal(pascal: f32) -> u16 {
    if !pascal.is_finite() {
        return 0;
    }
    (pascal.clamp(0.0, MAX_PRESSURE_PA) / PASCALS_PER_PRESSURE_UNIT).round() as u16
}

#[must_use]
#[inline]
pub fn pressure_pascal(voxel: Voxel) -> f32 {
    f32::from(voxel.pressure) * PASCALS_PER_PRESSURE_UNIT
}

#[must_use]
#[inline]
pub fn fluid_type(voxel: Voxel) -> MaterialId {
    MaterialId::from(voxel.fluid_type)
}

#[inline]
pub fn set_fluid(voxel: &mut Voxel, fluid: MaterialId, level: u8) {
    voxel.fluid_type = u8::try_from(fluid).expect("fluid MaterialId exceeds u8");
    voxel.fluid_level = level;
}

#[inline]
pub fn clear_fluid(voxel: &mut Voxel) {
    voxel.fluid_type = 0;
    voxel.fluid_level = 0;
}

#[must_use]
#[inline]
pub fn is_vacuum(voxel: Voxel) -> bool {
    voxel.material == 0 && voxel.fluid_level == 0 && voxel.pressure == 0
}

#[must_use]
#[inline]
pub fn make_voxel(
    material: MaterialId,
    fluid: MaterialId,
    fluid_level: u8,
    temperature_k: f32,
    pressure_pa: f32,
) -> Voxel {
    let mut voxel = Voxel {
        material,
        fluid_type: 0,
        fluid_level: 0,
        temperature: encode_temperature_kelvin(temperature_k),
        pressure: encode_pressure_pascal(pressure_pa),
    };
    set_fluid(&mut voxel, fluid, fluid_level);
    voxel
}

#[must_use]
#[inline]
pub fn make_vacuum(temperature_k: f32) -> Voxel {
    Voxel {
        material: 0,
        fluid_type: 0,
        fluid_level: 0,
        temperature: encode_temperature_kelvin(temperature_k),
        pressure: 0,
    }
}
