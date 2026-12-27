use std::f32::consts::FRAC_PI_2;

use bytemuck::{Pod, Zeroable};
use encase::ShaderType;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::signal::SignalBehavior;
use crate::text::{GameStr, static_str};
use crate::voxel::{AIR_MATERIAL_ID, MaterialId, VACUUM_MATERIAL_ID};

/// Minimum physically plausible specific heat (`J/(kg·K)`) for non-vacuum matter,
/// rejecting accidental `kJ/(kg·K)` entries.
const MIN_SI_SPECIFIC_HEAT_J_PER_KG_K: f32 = 50.0;

/// Minimum physically plausible density (`kg/m³`) for non-vacuum solids and liquids,
/// rejecting accidental `g/cm³` entries.
const MIN_CONDENSED_DENSITY_KG_PER_M3: f32 = 10.0;

/// Upper bound on molar mass (`kg/mol`), rejecting accidental `g/mol` entries.
const MAX_SI_MOLAR_MASS_KG_PER_MOL: f32 = 10.0;

/// Matter phase at standard reference conditions (`293.15 K`, `101 325 Pa`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    /// Rigid structural solid.
    Solid,
    /// Mobile liquid.
    Liquid,
    /// Compressible gas.
    Gas,
    /// Ionized plasma.
    Plasma,
}

/// GPU-uploadable optical shading properties for a material.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Pod, Zeroable, ShaderType)]
pub struct OpticalProps {
    /// Linear sRGB diffuse albedo (`0..=1`).
    pub albedo: [f32; 3],
    /// GGX perceptual roughness (`0..=1`).
    pub roughness: f32,
    /// Dielectric (`0`) to conductor (`1`) metallic factor.
    pub metallic: f32,
    /// HDR emissive radiance multiplier (`>= 0`, uncapped).
    pub emission: f32,
    /// Index of refraction (`>= 1`).
    pub ior: f32,
    /// Optical opacity (`0..=1`).
    pub opacity: f32,
    /// Volumetric absorption coefficient per metre (`>= 0`).
    pub absorption: [f32; 3],
    /// Subsurface scattering intensity (`0..=1`).
    pub subsurface: f32,
    /// Linear sRGB tint for subsurface scattering (`0..=1`).
    pub subsurface_color: [f32; 3],
    /// Explicit struct padding to 16-byte alignment.
    #[allow(
        clippy::pub_underscore_fields,
        reason = "explicit 16-byte GPU struct alignment padding field"
    )]
    pub _padding: f32,
}

/// Complete SI physical, thermal, mechanical, acoustic, optical, and behavioral
/// definition of a voxel material.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialDef {
    /// Localization key resolved at the UI boundary (e.g. `material.stone`).
    pub display_name_key: GameStr,
    /// Bulk density in `kg/m³`.
    pub density: f32,
    /// Phase at `293.15 K`, `101 325 Pa`.
    pub phase_at_293k: Phase,
    /// Solid-to-liquid melting point at `1 atm` in kelvin (`K`).
    pub melting_point: f32,
    /// Liquid-to-gas boiling point at `1 atm` in kelvin (`K`).
    pub boiling_point: f32,
    /// Combustion onset temperature in kelvin (`K`), or `None` if non-flammable.
    #[serde(default)]
    pub ignition_point: Option<f32>,
    /// Molar mass in `kg/mol`.
    pub molar_mass: f32,
    /// Thermal conductivity in `W/(m·K)`.
    pub thermal_conductivity: f32,
    /// Isobaric specific heat capacity in `J/(kg·K)`.
    pub specific_heat: f32,
    /// Specific latent heat of fusion in `J/kg`.
    pub latent_heat_fusion: f32,
    /// Specific latent heat of vaporization in `J/kg`.
    #[serde(alias = "latent_heat_vaporisation")]
    pub latent_heat_vaporization: f32,
    /// Dynamic viscosity in `Pa·s`.
    pub viscosity: f32,
    /// Stefan-Boltzmann radiative emissivity (`0..=1`).
    pub emissivity: f32,
    /// Mohs-equivalent hardness (`0..=10`).
    pub hardness: f32,
    /// Tensile fracture strength in pascals (`Pa`).
    pub tensile_strength: f32,
    /// Compressive fracture strength in pascals (`Pa`).
    pub compressive_strength: f32,
    /// Granular angle of repose in radians (`0..=π/2`).
    pub slide_angle: f32,
    /// Low/mid/high frequency acoustic absorption coefficients (`0..=1`).
    pub sound_absorption: [f32; 3],
    /// Bulk acoustic phase velocity in `m/s`.
    pub sound_speed: f32,
    /// Optical shading properties.
    pub optical: OpticalProps,
    /// Whether the material falls and slides like granular media.
    pub granular: bool,
    /// Role in the signal network.
    pub signal: SignalBehavior,
    /// Whether this material can host a soil overlay.
    pub is_soil: bool,
    /// Whether this material can host a crop overlay.
    pub is_farmland: bool,
}

/// Typed fail-fast error returned when loading or validating a `MaterialRegistry`.
#[derive(Debug, Error)]
pub enum MaterialLoadError {
    /// TOML deserialization error.
    #[error("failed to parse materials TOML: {0}")]
    Toml(#[from] toml::de::Error),
    /// Material id `0` is reserved for vacuum.
    #[error("material `{name}` cannot use reserved vacuum id 0")]
    ReservedVacuumId {
        /// Offending material name.
        name: String,
    },
    /// Duplicate numeric material id.
    #[error("duplicate material id {id} shared by `{first}` and `{second}`")]
    DuplicateId {
        /// Duplicate material id.
        id: MaterialId,
        /// First material claiming `id`.
        first: String,
        /// Second material claiming `id`.
        second: String,
    },
    /// Material ids must form a contiguous range `1..=max_id`.
    #[error("material ids must be contiguous 1..={expected_max}, found {count} entries")]
    NonContiguousIds {
        /// Highest material id present.
        expected_max: MaterialId,
        /// Number of non-vacuum materials present.
        count: usize,
    },
    /// Material id `1` must be reserved for `air` (`Phase::Gas`).
    #[error("material id 1 must be `air` (Phase::Gas), found `{found}`")]
    InvalidAirReservation {
        /// Actual material name or missing marker at id 1.
        found: String,
    },
    /// Invalid or non-localized display name key.
    #[error("material `{name}` has invalid localization key `{key}` (expected `material.<id>`)")]
    InvalidLocalizationKey {
        /// Material identifier.
        name: String,
        /// Rejected display name key.
        key: String,
    },
    /// Out-of-bounds or non-SI physical/optical field.
    #[error("material `{name}` field `{field}` has invalid value {value}: {reason}")]
    OutOfBounds {
        /// Material identifier.
        name: String,
        /// Name of the offending field.
        field: &'static str,
        /// Invalid numeric value.
        value: f32,
        /// Human-readable bound description.
        reason: &'static str,
    },
    /// Melting point exceeds boiling point.
    #[error(
        "material `{name}` melting_point ({melting_point} K) exceeds boiling_point ({boiling_point} K)"
    )]
    InvertedPhasePoints {
        /// Material identifier.
        name: String,
        /// Melting point in kelvin.
        melting_point: f32,
        /// Boiling point in kelvin.
        boiling_point: f32,
    },
    /// Empty material identifier.
    #[error("material name must not be empty (id {id})")]
    EmptyName {
        /// Material id.
        id: MaterialId,
    },
}

/// Dense lookup table of all registered voxel materials indexed by `MaterialId`.
#[derive(Debug, Default, Clone)]
pub struct MaterialRegistry {
    materials: Vec<MaterialDef>,
    names: Vec<GameStr>,
    by_name: FxHashMap<String, MaterialId>,
}

/// Compile-time expanded static entry for `MaterialRegistry::from_static_entries`.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticMaterialEntry {
    /// Material registry identifier (e.g. `"stone"`).
    pub name: &'static str,
    /// Stable numeric id (`>= 1`; `1` is reserved for `"air"`).
    pub id: MaterialId,
    /// Material definition in SI units.
    pub def: MaterialDef,
}

impl MaterialRegistry {
    /// Constructs a validated `MaterialRegistry` from compile-time static entries.
    ///
    /// # Panics
    ///
    /// Panics if the static entries violate any `MaterialLoadError` invariant.
    #[must_use]
    pub fn from_static_entries(entries: &[StaticMaterialEntry]) -> Self {
        Self::try_from_static_entries(entries)
            .unwrap_or_else(|error| panic!("invalid static material registry: {error}"))
    }

    /// Fallibly constructs and validates a `MaterialRegistry` from static entries.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialLoadError`] if any material fails SI bounds, key, or ID validation.
    pub fn try_from_static_entries(
        entries: &[StaticMaterialEntry],
    ) -> Result<Self, MaterialLoadError> {
        let items = entries
            .iter()
            .map(|entry| (GameStr::Borrowed(entry.name), entry.id, entry.def.clone()))
            .collect();
        Self::build_validated(items)
    }

    /// Parses and validates a `MaterialRegistry` from TOML text, failing fast on
    /// any non-SI value, out-of-range field, invalid localization key, or id error.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialLoadError`] if TOML parsing fails or any material fails validation.
    pub fn from_toml_str(input: &str) -> Result<Self, MaterialLoadError> {
        #[derive(Deserialize)]
        struct MaterialTable {
            materials: FxHashMap<String, MaterialEntry>,
        }

        #[derive(Debug, Clone, Deserialize)]
        struct MaterialEntry {
            id: MaterialId,
            #[serde(flatten)]
            def: MaterialDef,
        }

        let parsed: MaterialTable = toml::from_str(input)?;
        let items = parsed
            .materials
            .into_iter()
            .map(|(name, entry)| (GameStr::Owned(name), entry.id, entry.def))
            .collect();
        Self::build_validated(items)
    }

    fn build_validated(
        mut ordered: Vec<(GameStr, MaterialId, MaterialDef)>,
    ) -> Result<Self, MaterialLoadError> {
        ordered.sort_by_key(|(_, id, _)| *id);

        for (name, id, _) in &ordered {
            if name.is_empty() {
                return Err(MaterialLoadError::EmptyName { id: *id });
            }
            if *id == VACUUM_MATERIAL_ID {
                return Err(MaterialLoadError::ReservedVacuumId {
                    name: name.as_ref().to_owned(),
                });
            }
        }

        let max_id = ordered.last().map_or(0, |(_, id, _)| *id);
        let expected_count = usize::from(max_id);
        let mut materials: Vec<Option<MaterialDef>> = vec![None; expected_count + 1];
        let mut names: Vec<Option<GameStr>> = vec![None; expected_count + 1];
        let mut by_name = FxHashMap::default();

        materials[0] = Some(MaterialDef::vacuum());
        names[0] = Some(static_str("vacuum"));
        by_name.insert("vacuum".to_owned(), VACUUM_MATERIAL_ID);

        for (name, id, def) in ordered {
            validate_material_def(name.as_ref(), &def)?;
            let index = usize::from(id);
            if let Some(existing) = names.get(index).and_then(|slot| slot.as_ref()) {
                return Err(MaterialLoadError::DuplicateId {
                    id,
                    first: existing.as_ref().to_owned(),
                    second: name.as_ref().to_owned(),
                });
            }
            by_name.insert(name.as_ref().to_owned(), id);
            names[index] = Some(name);
            materials[index] = Some(def);
        }

        let present_count = materials
            .iter()
            .skip(1)
            .filter(|slot| slot.is_some())
            .count();
        if present_count != expected_count {
            return Err(MaterialLoadError::NonContiguousIds {
                expected_max: max_id,
                count: present_count,
            });
        }

        let materials: Vec<MaterialDef> = materials
            .into_iter()
            .map(|slot| slot.expect("validated contiguous material slot"))
            .collect();
        let names: Vec<GameStr> = names
            .into_iter()
            .map(|slot| slot.expect("validated contiguous material name slot"))
            .collect();

        if materials.len() <= usize::from(AIR_MATERIAL_ID) {
            return Err(MaterialLoadError::InvalidAirReservation {
                found: "<missing>".to_owned(),
            });
        }
        let air_name = names[usize::from(AIR_MATERIAL_ID)].as_ref();
        let air_def = &materials[usize::from(AIR_MATERIAL_ID)];
        if air_name != "air" || air_def.phase_at_293k != Phase::Gas {
            return Err(MaterialLoadError::InvalidAirReservation {
                found: format!("{air_name} ({:?})", air_def.phase_at_293k),
            });
        }

        Ok(Self {
            materials,
            names,
            by_name,
        })
    }

    /// Number of material slots, i.e. one past the highest valid id.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.materials.len()
    }

    /// Always false for a parsed registry: id 0 (vacuum) is always present.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }

    /// Returns the material definition for `id`, or `None` if out of range.
    #[must_use]
    pub fn get(&self, id: MaterialId) -> Option<&MaterialDef> {
        self.materials.get(usize::from(id))
    }

    /// Material of a block occupying the structural slot.
    ///
    /// Freezing conserves the water species in storage. Its mechanical,
    /// optical and inventory properties are those of ice once solidified.
    #[must_use]
    pub fn solid_form(&self, species: MaterialId) -> MaterialId {
        if self.name_of(species) == Some("water")
            && let Some(ice) = self.id_of("ice")
        {
            return ice;
        }
        species
    }

    /// Looks up the numeric `MaterialId` for a material identifier name.
    #[must_use]
    pub fn id_of(&self, name: &str) -> Option<MaterialId> {
        self.by_name.get(name).copied()
    }

    /// Returns the identifier name for `id`, or `None` if out of range.
    #[must_use]
    pub fn name_of(&self, id: MaterialId) -> Option<&str> {
        self.names.get(usize::from(id)).map(GameStr::as_ref)
    }

    /// Iterates over all registered `(id, name, def)` tuples including vacuum (`0`).
    ///
    /// # Panics
    ///
    /// Panics when advancing the iterator if the registry contains more than `u16::MAX` materials.
    pub fn iter(&self) -> impl Iterator<Item = (MaterialId, &str, &MaterialDef)> {
        self.materials.iter().enumerate().map(|(index, def)| {
            let id = MaterialId::try_from(index).expect("material index fits in MaterialId");
            (id, self.names[index].as_ref(), def)
        })
    }
}

impl std::ops::Index<MaterialId> for MaterialRegistry {
    type Output = MaterialDef;

    fn index(&self, index: MaterialId) -> &Self::Output {
        self.get(index).expect("material id missing from registry")
    }
}

impl MaterialDef {
    /// Returns the reserved vacuum (`id = 0`) material definition.
    #[must_use]
    pub const fn vacuum() -> Self {
        Self {
            display_name_key: static_str("material.vacuum"),
            density: 0.0,
            phase_at_293k: Phase::Gas,
            melting_point: 0.0,
            boiling_point: 0.0,
            ignition_point: None,
            molar_mass: 0.0,
            thermal_conductivity: 0.0,
            specific_heat: 0.0,
            latent_heat_fusion: 0.0,
            latent_heat_vaporization: 0.0,
            viscosity: 0.0,
            emissivity: 0.0,
            hardness: 0.0,
            tensile_strength: 0.0,
            compressive_strength: 0.0,
            slide_angle: 0.0,
            sound_absorption: [1.0, 1.0, 1.0],
            sound_speed: 0.0,
            optical: OpticalProps {
                albedo: [0.0, 0.0, 0.0],
                roughness: 1.0,
                metallic: 0.0,
                emission: 0.0,
                ior: 1.0,
                opacity: 0.0,
                absorption: [0.0, 0.0, 0.0],
                subsurface: 0.0,
                subsurface_color: [0.0, 0.0, 0.0],
                _padding: 0.0,
            },
            granular: false,
            signal: SignalBehavior::None,
            is_soil: false,
            is_farmland: false,
        }
    }
}

fn validate_material_def(name: &str, def: &MaterialDef) -> Result<(), MaterialLoadError> {
    if !is_valid_localization_key(def.display_name_key.as_ref()) {
        return Err(MaterialLoadError::InvalidLocalizationKey {
            name: name.to_owned(),
            key: def.display_name_key.as_ref().to_owned(),
        });
    }

    check_positive_finite(
        name,
        "density",
        def.density,
        "must be finite and > 0 kg/m^3",
    )?;
    if matches!(def.phase_at_293k, Phase::Solid | Phase::Liquid)
        && def.density < MIN_CONDENSED_DENSITY_KG_PER_M3
    {
        return Err(MaterialLoadError::OutOfBounds {
            name: name.to_owned(),
            field: "density",
            value: def.density,
            reason: "solid/liquid density must be >= 10 kg/m^3 (SI kg/m^3, not g/cm^3)",
        });
    }

    check_positive_finite(
        name,
        "molar_mass",
        def.molar_mass,
        "must be finite and > 0 kg/mol",
    )?;
    if def.molar_mass > MAX_SI_MOLAR_MASS_KG_PER_MOL {
        return Err(MaterialLoadError::OutOfBounds {
            name: name.to_owned(),
            field: "molar_mass",
            value: def.molar_mass,
            reason: "must be <= 10 kg/mol (SI kg/mol, not g/mol)",
        });
    }

    validate_thermal_and_fluid_props(name, def)?;

    check_unit_interval(name, "emissivity", def.emissivity)?;
    check_range(
        name,
        "hardness",
        def.hardness,
        0.0,
        10.0,
        "must be in 0..=10 Mohs",
    )?;
    check_non_negative_finite(name, "tensile_strength", def.tensile_strength)?;
    check_non_negative_finite(name, "compressive_strength", def.compressive_strength)?;
    check_range(
        name,
        "slide_angle",
        def.slide_angle,
        0.0,
        FRAC_PI_2 + 1e-4,
        "must be in 0..=pi/2 radians (not degrees)",
    )?;

    for &band in &def.sound_absorption {
        check_unit_interval(name, "sound_absorption", band)?;
    }
    check_positive_finite(
        name,
        "sound_speed",
        def.sound_speed,
        "must be finite and > 0 m/s",
    )?;

    validate_optical_props(name, &def.optical)?;

    Ok(())
}

fn validate_thermal_and_fluid_props(
    name: &str,
    def: &MaterialDef,
) -> Result<(), MaterialLoadError> {
    check_non_negative_finite(name, "melting_point", def.melting_point)?;
    check_non_negative_finite(name, "boiling_point", def.boiling_point)?;
    if def.melting_point > def.boiling_point {
        return Err(MaterialLoadError::InvertedPhasePoints {
            name: name.to_owned(),
            melting_point: def.melting_point,
            boiling_point: def.boiling_point,
        });
    }

    if let Some(ignition) = def.ignition_point {
        check_positive_finite(
            name,
            "ignition_point",
            ignition,
            "flammable ignition_point must be finite and > 0 K (omit for non-flammable)",
        )?;
    }

    check_non_negative_finite(name, "thermal_conductivity", def.thermal_conductivity)?;
    check_positive_finite(
        name,
        "specific_heat",
        def.specific_heat,
        "must be finite and > 0 J/(kg*K)",
    )?;
    if def.specific_heat < MIN_SI_SPECIFIC_HEAT_J_PER_KG_K {
        return Err(MaterialLoadError::OutOfBounds {
            name: name.to_owned(),
            field: "specific_heat",
            value: def.specific_heat,
            reason: "must be >= 50 J/(kg*K) (SI J/(kg*K), not kJ/(kg*K))",
        });
    }

    check_non_negative_finite(name, "latent_heat_fusion", def.latent_heat_fusion)?;
    check_non_negative_finite(
        name,
        "latent_heat_vaporization",
        def.latent_heat_vaporization,
    )?;

    check_non_negative_finite(name, "viscosity", def.viscosity)?;
    if matches!(def.phase_at_293k, Phase::Liquid | Phase::Gas) && def.viscosity <= 0.0 {
        return Err(MaterialLoadError::OutOfBounds {
            name: name.to_owned(),
            field: "viscosity",
            value: def.viscosity,
            reason: "liquid/gas viscosity must be > 0 Pa*s",
        });
    }

    Ok(())
}

fn validate_optical_props(name: &str, opt: &OpticalProps) -> Result<(), MaterialLoadError> {
    for &channel in &opt.albedo {
        check_unit_interval(name, "optical.albedo", channel)?;
    }
    check_unit_interval(name, "optical.roughness", opt.roughness)?;
    check_unit_interval(name, "optical.metallic", opt.metallic)?;
    check_non_negative_finite(name, "optical.emission", opt.emission)?;
    if !opt.ior.is_finite() || opt.ior < 1.0 {
        return Err(MaterialLoadError::OutOfBounds {
            name: name.to_owned(),
            field: "optical.ior",
            value: opt.ior,
            reason: "index of refraction must be finite and >= 1.0",
        });
    }
    check_unit_interval(name, "optical.opacity", opt.opacity)?;
    for &channel in &opt.absorption {
        check_non_negative_finite(name, "optical.absorption", channel)?;
    }
    check_unit_interval(name, "optical.subsurface", opt.subsurface)?;
    for &channel in &opt.subsurface_color {
        check_unit_interval(name, "optical.subsurface_color", channel)?;
    }

    Ok(())
}

fn is_valid_localization_key(key: &str) -> bool {
    let Some(suffix) = key.strip_prefix("material.") else {
        return false;
    };
    !suffix.is_empty()
        && suffix
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'.')
}

fn check_positive_finite(
    name: &str,
    field: &'static str,
    value: f32,
    reason: &'static str,
) -> Result<(), MaterialLoadError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(MaterialLoadError::OutOfBounds {
            name: name.to_owned(),
            field,
            value,
            reason,
        });
    }
    Ok(())
}

fn check_non_negative_finite(
    name: &str,
    field: &'static str,
    value: f32,
) -> Result<(), MaterialLoadError> {
    if !value.is_finite() || value < 0.0 {
        return Err(MaterialLoadError::OutOfBounds {
            name: name.to_owned(),
            field,
            value,
            reason: "must be finite and >= 0",
        });
    }
    Ok(())
}

fn check_unit_interval(
    name: &str,
    field: &'static str,
    value: f32,
) -> Result<(), MaterialLoadError> {
    check_range(
        name,
        field,
        value,
        0.0,
        1.0,
        "must be finite and within 0..=1",
    )
}

fn check_range(
    name: &str,
    field: &'static str,
    value: f32,
    min: f32,
    max: f32,
    reason: &'static str,
) -> Result<(), MaterialLoadError> {
    if !value.is_finite() || value < min || value > max {
        return Err(MaterialLoadError::OutOfBounds {
            name: name.to_owned(),
            field,
            value,
            reason,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::voxel::AIR_MATERIAL_ID;

    use super::{MaterialLoadError, MaterialRegistry, Phase};

    const VALID_AIR_TOML: &str = r#"
[materials.air]
id = 1
display_name_key = "material.air"
density = 1.204
phase_at_293k = "Gas"
melting_point = 59.75
boiling_point = 78.8
molar_mass = 0.02897
thermal_conductivity = 0.0257
specific_heat = 1005.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 205000.0
viscosity = 0.00001825
emissivity = 0.05
hardness = 0.0
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.0
sound_absorption = [0.01, 0.02, 0.04]
sound_speed = 343.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [1.0, 1.0, 1.0], roughness = 1.0, metallic = 0.0, emission = 0.0, ior = 1.0003, opacity = 0.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }
"#;

    #[test]
    fn materials_asset_loads_with_si_units_and_air_id_one() {
        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials");

        assert_eq!(materials.id_of("vacuum"), Some(0));
        assert_eq!(materials.id_of("air"), Some(AIR_MATERIAL_ID));
        assert_eq!(materials[AIR_MATERIAL_ID].phase_at_293k, Phase::Gas);
        assert!((materials[AIR_MATERIAL_ID].molar_mass - 0.02897).abs() < 1e-5);
        assert!(
            materials.len() >= 35,
            "expected ~35 materials, got {}",
            materials.len() - 1
        );

        for required in [
            "air",
            "stone",
            "dirt",
            "iron",
            "water",
            "wood",
            "furnace",
            "pump",
            "iron_ore",
            "service_robot",
            "processor_block",
            "oxygen",
            "carbon_dioxide",
            "ash",
            "ice",
            "snow",
            "lava",
            "grass",
            "sand",
            "leaves",
            "glass",
            "copper_ore",
            "copper",
            "steel",
            "flesh",
            "bone",
            "chitin",
            "scale",
        ] {
            let id = materials
                .id_of(required)
                .unwrap_or_else(|| panic!("missing required material `{required}`"));
            let def = &materials[id];
            assert!(
                def.display_name_key.starts_with("material."),
                "material `{required}` must use localization key"
            );
        }

        let water = materials.id_of("water").expect("water");
        assert!(materials[water].density > 900.0 && materials[water].density < 1100.0);
        assert!(materials[water].specific_heat > 4000.0);
        assert!(materials[water].latent_heat_vaporization > 2_000_000.0);

        let iron = materials.id_of("iron").expect("iron");
        assert!(materials[iron].density > 7000.0);
        assert!(materials[iron].specific_heat > 400.0);
    }

    #[test]
    fn rejects_non_si_density_and_slide_angle_in_degrees() {
        let bad_density = format!(
            "{VALID_AIR_TOML}\n\
            [materials.stone]\n\
            id = 2\n\
            display_name_key = \"material.stone\"\n\
            density = 2.5\n\
            phase_at_293k = \"Solid\"\n\
            melting_point = 1500.0\n\
            boiling_point = 2950.0\n\
            molar_mass = 0.06008\n\
            thermal_conductivity = 2.9\n\
            specific_heat = 790.0\n\
            latent_heat_fusion = 420000.0\n\
            latent_heat_vaporization = 4500000.0\n\
            viscosity = 0.0\n\
            emissivity = 0.9\n\
            hardness = 6.0\n\
            tensile_strength = 4800000.0\n\
            compressive_strength = 130000000.0\n\
            slide_angle = 0.7854\n\
            sound_absorption = [0.1, 0.1, 0.1]\n\
            sound_speed = 5950.0\n\
            granular = false\n\
            signal = \"None\"\n\
            is_soil = false\n\
            is_farmland = false\n\
            optical = {{ albedo = [0.5, 0.5, 0.5], roughness = 1.0, metallic = 0.0, emission = 0.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }}\n"
        );
        let err = MaterialRegistry::from_toml_str(&bad_density).unwrap_err();
        assert!(matches!(
            err,
            MaterialLoadError::OutOfBounds {
                field: "density",
                ..
            }
        ));

        let bad_angle = bad_density
            .replace("density = 2.5", "density = 2650.0")
            .replace("slide_angle = 0.7854", "slide_angle = 45.0");
        let err = MaterialRegistry::from_toml_str(&bad_angle).unwrap_err();
        assert!(matches!(
            err,
            MaterialLoadError::OutOfBounds {
                field: "slide_angle",
                ..
            }
        ));
    }

    #[test]
    fn rejects_zero_ignition_point_non_si_specific_heat_and_raw_display_text() {
        let bad_ignition = VALID_AIR_TOML.replace(
            "boiling_point = 78.8",
            "boiling_point = 78.8\nignition_point = 0.0",
        );
        assert!(matches!(
            MaterialRegistry::from_toml_str(&bad_ignition),
            Err(MaterialLoadError::OutOfBounds {
                field: "ignition_point",
                ..
            })
        ));

        let bad_cp = VALID_AIR_TOML.replace("specific_heat = 1005.0", "specific_heat = 1.0");
        assert!(matches!(
            MaterialRegistry::from_toml_str(&bad_cp),
            Err(MaterialLoadError::OutOfBounds {
                field: "specific_heat",
                ..
            })
        ));

        let bad_key = VALID_AIR_TOML.replace("material.air", "Planetary Air");
        assert!(matches!(
            MaterialRegistry::from_toml_str(&bad_key),
            Err(MaterialLoadError::InvalidLocalizationKey { .. })
        ));
    }

    #[test]
    fn rejects_missing_air_reservation_and_id_zero() {
        let renamed_air = VALID_AIR_TOML.replace("[materials.air]", "[materials.nitrogen]");
        assert!(matches!(
            MaterialRegistry::from_toml_str(&renamed_air),
            Err(MaterialLoadError::InvalidAirReservation { .. })
        ));

        let id_zero = VALID_AIR_TOML.replace("id = 1", "id = 0");
        assert!(matches!(
            MaterialRegistry::from_toml_str(&id_zero),
            Err(MaterialLoadError::ReservedVacuumId { .. })
        ));
    }
}
