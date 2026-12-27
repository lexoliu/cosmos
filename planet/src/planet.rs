use std::f32::consts::PI;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::WorldPos;
use cosmos_core::material::{MaterialDef, MaterialRegistry, Phase};
use cosmos_core::voxel::{MAX_ENCODABLE_TEMPERATURE_KELVIN, MaterialId};

/// Newtonian gravitational constant `G` in SI units (`m^3 / (kg * s^2)`).
pub const GRAVITATIONAL_CONSTANT: f64 = 6.674_30e-11;

/// Archetype classification for a planetary body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlanetKind {
    /// Temperate starter world with breathable atmosphere and surface oceans.
    Starter,
    /// Arid world with extreme diurnal temperature swings.
    Desert,
    /// Cryogenic world with ice crusts and sub-freezing oceans.
    Frozen,
    /// Tectonically active world with magma oceans and high surface heat.
    Volcanic,
    /// High-pressure gas giant with deep atmospheric envelope.
    GasGiant,
    /// Airless rocky belt body.
    AsteroidBelt,
    /// High-radiation world with intense ionizing anomalies.
    Radiation,
}

impl PlanetKind {
    /// Canonical lowercase snake-case identifier tag for this archetype.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Starter => "starter",
            Self::Desert => "desert",
            Self::Frozen => "frozen",
            Self::Volcanic => "volcanic",
            Self::GasGiant => "gas_giant",
            Self::AsteroidBelt => "asteroid_belt",
            Self::Radiation => "radiation",
        }
    }

    /// All seven supported [`PlanetKind`] archetypes in canonical order.
    #[must_use]
    pub const fn all() -> [Self; 7] {
        [
            Self::Starter,
            Self::Desert,
            Self::Frozen,
            Self::Volcanic,
            Self::GasGiant,
            Self::AsteroidBelt,
            Self::Radiation,
        ]
    }
}

/// Fractal noise parameters governing radial terrain elevation displacement.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoiseParams {
    /// Base spatial frequency in cycles per metre (`> 0.0`).
    pub frequency: f32,
    /// Maximum radial elevation displacement in metres (`>= 0.0`).
    pub amplitude: f32,
    /// Number of fractal octaves (`>= 1`).
    pub octaves: u8,
    /// Frequency multiplier between successive octaves (`> 0.0`).
    pub lacunarity: f32,
    /// Amplitude decay multiplier per octave (`0.0..=1.0`).
    pub gain: f32,
}

/// Parameters governing 3D domain-warped cave carving and underground features.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CaveParams {
    /// Base cellular noise frequency in cycles per metre (`> 0.0`).
    pub frequency: f32,
    /// Normalized cellular distance threshold above which rock is carved into cave air.
    pub threshold: f32,
    /// Domain warp displacement amplitude in metres (`>= 0.0`).
    pub warp_amplitude: f32,
    /// Minimum depth below the surface in metres before caves can form.
    pub min_depth: i64,
    /// Maximum depth below the surface in metres where caves can form.
    pub max_depth: i64,
    /// Probability (`0.0..=1.0`) of generating basin lakes on cave floors.
    pub lake_chance: f32,
    /// Probability (`0.0..=1.0`) of spawning mineral crystal clusters on cave surfaces.
    pub crystal_chance: f32,
    /// Probability (`0.0..=1.0`) of spawning bioluminescent fungi on cave surfaces.
    pub mushroom_chance: f32,
}

/// Natural satellite orbiting a parent planet, expressed in SI units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SatelliteDef {
    /// Unique satellite name within its parent planet.
    pub name: String,
    /// Orbital semi-major radius from the parent planet's center in metres.
    pub orbit_radius_m: f64,
    /// Orbital period around the parent planet in seconds.
    pub orbital_period_seconds: f32,
    /// Satellite body radius in metres.
    pub radius_m: i64,
    /// Satellite mass in kilograms.
    pub mass_kg: f64,
    /// Orbital inclination relative to the parent equatorial plane in radians (`0..=pi`).
    pub inclination_rad: f32,
    /// Initial orbital phase angle at `t = 0` in radians.
    pub initial_phase_rad: f32,
    /// Dominant surface material ID for the satellite body.
    pub surface_material: MaterialId,
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the registry validates positive periods, resolved to the nearest simulation tick"
)]
fn period_ticks(seconds: f32, rate: std::num::NonZeroU32) -> u64 {
    (f64::from(seconds) * f64::from(rate.get()))
        .round()
        .max(1.0) as u64
}

#[expect(
    clippy::cast_precision_loss,
    reason = "reduce whole cycles in integer ticks before conversion"
)]
fn cycle_fraction(tick: u64, period: u64) -> f64 {
    (tick % period) as f64 / period as f64
}

impl SatelliteDef {
    /// Orbital angle in radians from conjunction, including the initial phase.
    #[must_use]
    pub fn orbital_angle(&self, tick: u64, rate: std::num::NonZeroU32) -> f64 {
        let phase = cycle_fraction(tick, period_ticks(self.orbital_period_seconds, rate));
        phase
            .mul_add(std::f64::consts::TAU, f64::from(self.initial_phase_rad))
            .rem_euclid(std::f64::consts::TAU)
    }
}

/// Compile-time static representation of a [`SatelliteDef`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticSatelliteDef {
    /// Unique satellite name within its parent planet.
    pub name: &'static str,
    /// Orbital semi-major radius from the parent planet's center in metres.
    pub orbit_radius_m: f64,
    /// Orbital period around the parent planet in seconds.
    pub orbital_period_seconds: f32,
    /// Satellite body radius in metres.
    pub radius_m: i64,
    /// Satellite mass in kilograms.
    pub mass_kg: f64,
    /// Orbital inclination relative to the parent equatorial plane in radians (`0..=pi`).
    pub inclination_rad: f32,
    /// Initial orbital phase angle at `t = 0` in radians.
    pub initial_phase_rad: f32,
    /// Dominant surface material ID for the satellite body.
    pub surface_material: MaterialId,
}

/// Where on a planet a player starts, as a surface column.
///
/// Only the horizontal position is authored. The altitude is a property of the
/// generated terrain -- `radius` displaced by up to `noise_params.amplitude`
/// voxels of noise -- so it is resolved by
/// [`crate::generator::resolve_spawn_point`] when the registry is built rather
/// than written down and left to go stale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpawnColumn {
    /// World X coordinate of the spawn surface column.
    pub x: i64,
    /// World Z coordinate of the spawn surface column.
    pub z: i64,
}

/// Conductive growth of a freshwater ice cover before the first simulation tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeaIce {
    /// Solid phase in the material registry.
    pub material: MaterialId,
    /// Stefan coefficient 2 k t / (ρ L) in m²/K for the initial cold season.
    pub depth_squared_per_kelvin: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ColdSeason {
    material: MaterialId,
    freezing_seconds: f32,
}

fn ice_properties<'a>(
    planet: &PlanetDef,
    material: MaterialId,
    materials: &'a MaterialRegistry,
) -> Result<&'a MaterialDef, PlanetLoadError> {
    let ice = materials
        .get(material)
        .ok_or_else(|| PlanetLoadError::UnknownMaterial {
            planet: planet.name.clone(),
            field: "initial_ice.material",
            material,
        })?;
    if planet.sea_level.is_none()
        || materials.id_of("water") != Some(planet.sea_material)
        || !materials.get(planet.sea_material).is_some_and(|water| {
            water.phase_at_293k == Phase::Liquid
                && (water.melting_point - ice.melting_point).abs() <= f32::EPSILON
        })
        || ice.phase_at_293k != Phase::Solid
        || (ice.melting_point - cosmos_simulate::FREEZING_POINT_WATER_K).abs() > f32::EPSILON
        || ice.thermal_conductivity <= 0.0
        || ice.latent_heat_fusion <= 0.0
    {
        return Err(invalid_field(
            &planet.name,
            "initial_ice.material",
            "requires a water ocean and conductive solid ice with positive latent heat and the water melting point",
        ));
    }
    Ok(ice)
}

impl ColdSeason {
    fn resolve(
        self,
        planet: &PlanetDef,
        materials: &MaterialRegistry,
    ) -> Result<SeaIce, PlanetLoadError> {
        if !self.freezing_seconds.is_finite() || self.freezing_seconds <= 0.0 {
            return Err(invalid_field(
                &planet.name,
                "initial_ice.freezing_seconds",
                "must be finite and positive",
            ));
        }
        let ice = ice_properties(planet, self.material, materials)?;
        Ok(SeaIce {
            material: self.material,
            depth_squared_per_kelvin: 2.0 * ice.thermal_conductivity * self.freezing_seconds
                / (ice.density * ice.latent_heat_fusion),
        })
    }
}

/// Complete physical, climatic, terrain, and orbital specification of a planet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanetDef {
    /// Unique planetary identifier name.
    pub name: String,
    /// Archetype classification.
    pub planet_kind: PlanetKind,
    /// Center coordinate of the planet in the shared `i64` voxel universe.
    pub center: WorldPos,
    /// Mean surface radius in voxels (= metres).
    pub radius: i64,
    /// Planetary mass in kilograms (`g = G * mass_kg / r^2`).
    pub mass_kg: f64,
    /// Deterministic world-generation seed.
    pub seed: u64,
    /// Default surface crust material ID.
    pub surface_material: MaterialId,
    /// Default subsurface rock material ID.
    pub subsurface_material: MaterialId,
    /// Planetary core material ID.
    pub core_material: MaterialId,
    /// Whether the planet retains an atmospheric envelope.
    pub has_atmosphere: bool,
    /// Vertical extent of the atmosphere above `radius`, in metres.
    pub atmosphere_height: i64,
    /// Barometric scale height `H` in metres (`0.0` when airless).
    pub scale_height_m: f32,
    /// Dominant atmospheric gas material (`0` when airless).
    pub atmosphere_gas: MaterialId,
    /// Mean surface atmospheric pressure in pascals (`0.0` when airless).
    pub surface_pressure_pa: f32,
    /// Mean surface reference temperature in kelvin.
    pub surface_temperature_k: f32,
    /// Radial distance of sea level from `center` in metres (`None` = dry).
    pub sea_level: Option<i64>,
    /// Liquid material ID filling basins below `sea_level` (`0` when dry).
    pub sea_material: MaterialId,
    /// Initial ice growth resolved from the cold season and ice material.
    #[serde(skip)]
    pub sea_ice: Option<SeaIce>,
    /// Axial obliquity in radians (`0..=pi`).
    pub axial_tilt_rad: f32,
    /// Sidereal rotation period in seconds.
    pub rotation_period_seconds: f32,
    /// Fractal terrain elevation noise configuration.
    pub noise_params: NoiseParams,
    /// Ordered list of biome names sampled across this planet's climate space.
    pub biome_table: Vec<String>,
    /// 3D cave generation configuration.
    pub cave_params: CaveParams,
    /// Optional authored surface column for resolving a player spawn point.
    pub spawn_column: Option<SpawnColumn>,
    /// Natural satellites orbiting this planet.
    #[serde(default)]
    pub satellites: Vec<SatelliteDef>,
    /// Resolved from `spawn_column` against generated terrain when the
    /// registry is built; never read from the asset file.
    #[serde(skip)]
    pub spawn_point: Option<WorldPos>,
}

impl PlanetDef {
    /// Surface gravitational acceleration `g = G * M / r^2` in `m/s^2`.
    #[must_use]
    pub fn surface_gravity_m_s2(&self) -> f64 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "planetary radius in metres fits well within f64 52-bit mantissa"
        )]
        let r = self.radius as f64;
        GRAVITATIONAL_CONSTANT * self.mass_kg / (r * r)
    }

    /// Unit geographic spin axis oriented along `+Z` and tilted toward `+Y` by `axial_tilt_rad`
    /// in the YZ plane, so `±Z` are the polar caps and the `+Y` spawn hemisphere sits at
    /// temperate mid-latitude rather than directly on a pole.
    #[must_use]
    pub fn spin_axis(&self) -> [f64; 3] {
        cosmos_core::direction::spin_axis(self.axial_tilt_rad)
    }

    /// Duration of a day, resolved to the nearest simulation tick.
    #[must_use]
    pub fn rotation_period_ticks(&self, rate: std::num::NonZeroU32) -> u64 {
        period_ticks(self.rotation_period_seconds, rate)
    }

    /// Fraction of one rotation since midnight at the prime meridian.
    #[must_use]
    #[expect(clippy::cast_possible_truncation, reason = "the phase is in [0,1)")]
    pub fn rotation_phase(&self, tick: u64, rate: std::num::NonZeroU32) -> f32 {
        cycle_fraction(tick, self.rotation_period_ticks(rate)) as f32
    }

    /// Outer radius of the planet's atmosphere (or surface if airless), in metres.
    #[must_use]
    pub const fn outer_atmosphere_radius(&self) -> i64 {
        if self.has_atmosphere {
            self.radius + self.atmosphere_height
        } else {
            self.radius
        }
    }
}

/// Compile-time static representation of a [`PlanetDef`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticPlanetDef {
    /// Unique planetary identifier name.
    pub name: &'static str,
    /// Archetype classification.
    pub planet_kind: PlanetKind,
    /// Center coordinate of the planet in the shared `i64` voxel universe.
    pub center: WorldPos,
    /// Mean surface radius in voxels (= metres).
    pub radius: i64,
    /// Planetary mass in kilograms.
    pub mass_kg: f64,
    /// Deterministic world-generation seed.
    pub seed: u64,
    /// Default surface crust material ID.
    pub surface_material: MaterialId,
    /// Default subsurface rock material ID.
    pub subsurface_material: MaterialId,
    /// Planetary core material ID.
    pub core_material: MaterialId,
    /// Whether the planet retains an atmospheric envelope.
    pub has_atmosphere: bool,
    /// Vertical extent of the atmosphere above `radius`, in metres.
    pub atmosphere_height: i64,
    /// Barometric scale height `H` in metres.
    pub scale_height_m: f32,
    /// Dominant atmospheric gas material (`0` when airless).
    pub atmosphere_gas: MaterialId,
    /// Mean surface atmospheric pressure in pascals.
    pub surface_pressure_pa: f32,
    /// Mean surface reference temperature in kelvin.
    pub surface_temperature_k: f32,
    /// Radial distance of sea level from `center` in metres (`None` = dry).
    pub sea_level: Option<i64>,
    /// Liquid material ID filling basins below `sea_level`.
    pub sea_material: MaterialId,
    /// Initial ice growth resolved from the cold season and ice material.
    pub sea_ice: Option<SeaIce>,
    /// Axial obliquity in radians (`0..=pi`).
    pub axial_tilt_rad: f32,
    /// Sidereal rotation period in seconds.
    pub rotation_period_seconds: f32,
    /// Fractal terrain elevation noise configuration.
    pub noise_params: NoiseParams,
    /// Static biome name table sampled across this planet's climate space.
    pub biome_table: &'static [&'static str],
    /// 3D cave generation configuration.
    pub cave_params: CaveParams,
    /// Optional authored surface column for resolving a player spawn point.
    pub spawn_column: Option<SpawnColumn>,
    /// Static list of natural satellites orbiting this planet.
    pub satellites: &'static [StaticSatelliteDef],
}

/// Fail-fast validation or TOML parsing error when loading [`PlanetRegistry`].
#[derive(Debug, Error)]
pub enum PlanetLoadError {
    /// TOML deserialization failure.
    #[error("failed to parse planets TOML: {0}")]
    Toml(#[from] toml::de::Error),
    /// A planet field violated physical or structural bounds.
    #[error("planet '{planet}' has invalid field '{field}': {reason}")]
    InvalidField {
        /// Name of the invalid planet.
        planet: String,
        /// Name of the invalid field.
        field: &'static str,
        /// Explanation of the violated invariant.
        reason: String,
    },
    /// A satellite field violated physical or structural bounds.
    #[error("planet '{planet}' satellite '{satellite}' has invalid field '{field}': {reason}")]
    InvalidSatelliteField {
        /// Name of the parent planet.
        planet: String,
        /// Name of the invalid satellite.
        satellite: String,
        /// Name of the invalid field.
        field: &'static str,
        /// Explanation of the violated invariant.
        reason: String,
    },
    /// A planet referenced a biome name absent from [`BiomeRegistry`].
    #[error("planet '{planet}' references unknown biome '{biome}'")]
    UnknownBiome {
        /// Name of the referencing planet.
        planet: String,
        /// Missing biome name.
        biome: String,
    },
    /// A planet field referenced a material ID absent from [`MaterialRegistry`].
    #[error("planet '{planet}' field '{field}' references unknown material id {material}")]
    UnknownMaterial {
        /// Name of the referencing planet.
        planet: String,
        /// Field containing the unknown material ID.
        field: &'static str,
        /// Unrecognized material ID.
        material: MaterialId,
    },
    /// A planet's authored spawn column had no traversable surface voxel.
    #[error("planet '{planet}' spawn column ({x}, {z}) has no surface to stand on")]
    UnresolvableSpawn {
        /// Name of the planet whose spawn failed to resolve.
        planet: String,
        /// Spawn column world X coordinate.
        x: i64,
        /// Spawn column world Z coordinate.
        z: i64,
    },
}

fn invalid_field(planet: &str, field: &'static str, reason: impl Into<String>) -> PlanetLoadError {
    PlanetLoadError::InvalidField {
        planet: planet.to_owned(),
        field,
        reason: reason.into(),
    }
}

fn invalid_satellite(
    planet: &str,
    satellite: &str,
    field: &'static str,
    reason: impl Into<String>,
) -> PlanetLoadError {
    PlanetLoadError::InvalidSatelliteField {
        planet: planet.to_owned(),
        satellite: satellite.to_owned(),
        field,
        reason: reason.into(),
    }
}

/// Validate all physical, atmospheric, terrain, cave, and orbital invariants on
/// `planet`.
///
/// # Errors
///
/// Returns [`PlanetLoadError::InvalidField`] or
/// [`PlanetLoadError::InvalidSatelliteField`] if any parameter is non-finite or
/// out of SI bounds.
pub fn validate_planet_def(planet: &PlanetDef) -> Result<(), PlanetLoadError> {
    let name = planet.name.as_str();
    if name.is_empty() {
        return Err(invalid_field(name, "name", "must not be empty"));
    }
    if planet.radius <= 0 {
        return Err(invalid_field(name, "radius", "must be strictly positive"));
    }
    if !planet.mass_kg.is_finite() || planet.mass_kg <= 0.0 {
        return Err(invalid_field(
            name,
            "mass_kg",
            "must be finite and strictly positive",
        ));
    }
    for (field, id) in [
        ("surface_material", planet.surface_material),
        ("subsurface_material", planet.subsurface_material),
        ("core_material", planet.core_material),
    ] {
        if id == 0 {
            return Err(invalid_field(name, field, "must be non-zero"));
        }
    }

    validate_atmosphere(planet, name)?;
    validate_climate_and_sea(planet, name)?;
    validate_noise_and_caves(planet, name)?;
    validate_satellites(planet, name)?;
    Ok(())
}

fn validate_atmosphere(planet: &PlanetDef, name: &str) -> Result<(), PlanetLoadError> {
    if planet.has_atmosphere {
        if planet.atmosphere_height <= 0 {
            return Err(invalid_field(
                name,
                "atmosphere_height",
                "must be strictly positive when has_atmosphere is true",
            ));
        }
        if !planet.scale_height_m.is_finite() || planet.scale_height_m <= 0.0 {
            return Err(invalid_field(
                name,
                "scale_height_m",
                "must be finite and strictly positive when has_atmosphere is true",
            ));
        }
        if planet.atmosphere_gas == 0 {
            return Err(invalid_field(
                name,
                "atmosphere_gas",
                "must be non-zero when has_atmosphere is true",
            ));
        }
        if !planet.surface_pressure_pa.is_finite() || planet.surface_pressure_pa <= 0.0 {
            return Err(invalid_field(
                name,
                "surface_pressure_pa",
                "must be finite and strictly positive when has_atmosphere is true",
            ));
        }
    } else {
        if planet.atmosphere_height != 0 {
            return Err(invalid_field(
                name,
                "atmosphere_height",
                "must be 0 when has_atmosphere is false",
            ));
        }
        if planet.scale_height_m != 0.0 {
            return Err(invalid_field(
                name,
                "scale_height_m",
                "must be 0.0 when has_atmosphere is false",
            ));
        }
        if planet.atmosphere_gas != 0 {
            return Err(invalid_field(
                name,
                "atmosphere_gas",
                "must be 0 when has_atmosphere is false",
            ));
        }
        if planet.surface_pressure_pa != 0.0 {
            return Err(invalid_field(
                name,
                "surface_pressure_pa",
                "must be 0.0 when has_atmosphere is false",
            ));
        }
    }
    Ok(())
}

fn validate_climate_and_sea(planet: &PlanetDef, name: &str) -> Result<(), PlanetLoadError> {
    if !planet.surface_temperature_k.is_finite()
        || !(1.0..=MAX_ENCODABLE_TEMPERATURE_KELVIN).contains(&planet.surface_temperature_k)
    {
        return Err(invalid_field(
            name,
            "surface_temperature_k",
            format!("must be finite and within 1.0..={MAX_ENCODABLE_TEMPERATURE_KELVIN} K"),
        ));
    }

    if let Some(ice) = planet.sea_ice
        && (ice.material == 0
            || planet.sea_level.is_none()
            || !ice.depth_squared_per_kelvin.is_finite()
            || ice.depth_squared_per_kelvin <= 0.0)
    {
        return Err(invalid_field(
            name,
            "initial_ice",
            "requires a sea, nonzero material and a finite positive growth coefficient",
        ));
    }
    match planet.sea_level {
        Some(sea_r) => {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "noise amplitude is bounded below half planet radius"
            )]
            let amp_ceil = planet.noise_params.amplitude.ceil().max(0.0) as i64;
            let max_sea = planet.radius + amp_ceil + 64;
            if sea_r <= 0 || sea_r > max_sea {
                return Err(invalid_field(
                    name,
                    "sea_level",
                    format!("must be within 1..={max_sea} m from planet center"),
                ));
            }
            if planet.sea_material == 0 {
                return Err(invalid_field(
                    name,
                    "sea_material",
                    "must be non-zero when sea_level is set",
                ));
            }
        }
        None => {
            if planet.sea_material != 0 {
                return Err(invalid_field(
                    name,
                    "sea_material",
                    "must be 0 when sea_level is omitted",
                ));
            }
        }
    }

    if !planet.axial_tilt_rad.is_finite() || !(0.0..=PI).contains(&planet.axial_tilt_rad) {
        return Err(invalid_field(
            name,
            "axial_tilt_rad",
            "must be finite and within 0..=pi rad",
        ));
    }
    if !planet.rotation_period_seconds.is_finite() || planet.rotation_period_seconds <= 0.0 {
        return Err(invalid_field(
            name,
            "rotation_period_seconds",
            "must be finite and strictly positive",
        ));
    }
    Ok(())
}

fn validate_noise_and_caves(planet: &PlanetDef, name: &str) -> Result<(), PlanetLoadError> {
    let noise = planet.noise_params;
    if !noise.frequency.is_finite() || noise.frequency <= 0.0 {
        return Err(invalid_field(
            name,
            "noise_params.frequency",
            "must be finite and strictly positive",
        ));
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "planet radius bound comparison tolerates f32 precision"
    )]
    let half_radius = planet.radius as f32 * 0.5;
    if !noise.amplitude.is_finite() || noise.amplitude < 0.0 || noise.amplitude >= half_radius {
        return Err(invalid_field(
            name,
            "noise_params.amplitude",
            "must be finite, non-negative, and less than half the planet radius",
        ));
    }
    if noise.octaves == 0 {
        return Err(invalid_field(name, "noise_params.octaves", "must be >= 1"));
    }
    if !noise.lacunarity.is_finite() || noise.lacunarity <= 0.0 {
        return Err(invalid_field(
            name,
            "noise_params.lacunarity",
            "must be finite and strictly positive",
        ));
    }
    if !noise.gain.is_finite() || !(0.0..=1.0).contains(&noise.gain) {
        return Err(invalid_field(
            name,
            "noise_params.gain",
            "must be finite and within 0.0..=1.0",
        ));
    }

    if planet.biome_table.is_empty() || planet.biome_table.iter().any(String::is_empty) {
        return Err(invalid_field(
            name,
            "biome_table",
            "must contain at least one non-empty biome name",
        ));
    }

    let cave = planet.cave_params;
    if !cave.frequency.is_finite() || cave.frequency <= 0.0 {
        return Err(invalid_field(
            name,
            "cave_params.frequency",
            "must be finite and strictly positive",
        ));
    }
    if !cave.threshold.is_finite() {
        return Err(invalid_field(
            name,
            "cave_params.threshold",
            "must be finite",
        ));
    }
    if !cave.warp_amplitude.is_finite() || cave.warp_amplitude < 0.0 {
        return Err(invalid_field(
            name,
            "cave_params.warp_amplitude",
            "must be finite and non-negative",
        ));
    }
    if cave.min_depth < 0 || cave.max_depth < cave.min_depth {
        return Err(invalid_field(
            name,
            "cave_params.depth",
            "requires 0 <= min_depth <= max_depth",
        ));
    }
    for (field, chance) in [
        ("cave_params.lake_chance", cave.lake_chance),
        ("cave_params.crystal_chance", cave.crystal_chance),
        ("cave_params.mushroom_chance", cave.mushroom_chance),
    ] {
        if !chance.is_finite() || !(0.0..=1.0).contains(&chance) {
            return Err(invalid_field(
                name,
                field,
                "must be finite and within 0.0..=1.0",
            ));
        }
    }
    Ok(())
}

fn validate_satellites(planet: &PlanetDef, name: &str) -> Result<(), PlanetLoadError> {
    for sat in &planet.satellites {
        if sat.name.is_empty() {
            return Err(invalid_satellite(
                name,
                &sat.name,
                "name",
                "must not be empty",
            ));
        }
        if sat.radius_m <= 0 {
            return Err(invalid_satellite(
                name,
                &sat.name,
                "radius_m",
                "must be strictly positive",
            ));
        }
        if !sat.mass_kg.is_finite() || sat.mass_kg <= 0.0 {
            return Err(invalid_satellite(
                name,
                &sat.name,
                "mass_kg",
                "must be finite and strictly positive",
            ));
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "planetary and satellite radii fit well within f64 52-bit mantissa"
        )]
        let min_orbit = (planet.radius + sat.radius_m) as f64;
        if !sat.orbit_radius_m.is_finite() || sat.orbit_radius_m <= min_orbit {
            return Err(invalid_satellite(
                name,
                &sat.name,
                "orbit_radius_m",
                format!("must exceed planet radius + satellite radius ({min_orbit} m)"),
            ));
        }
        if !sat.orbital_period_seconds.is_finite() || sat.orbital_period_seconds <= 0.0 {
            return Err(invalid_satellite(
                name,
                &sat.name,
                "orbital_period_seconds",
                "must be finite and strictly positive",
            ));
        }
        if !sat.inclination_rad.is_finite() || !(0.0..=PI).contains(&sat.inclination_rad) {
            return Err(invalid_satellite(
                name,
                &sat.name,
                "inclination_rad",
                "must be finite and within 0..=pi rad",
            ));
        }
        if !sat.initial_phase_rad.is_finite() {
            return Err(invalid_satellite(
                name,
                &sat.name,
                "initial_phase_rad",
                "must be finite",
            ));
        }
        if sat.surface_material == 0 {
            return Err(invalid_satellite(
                name,
                &sat.name,
                "surface_material",
                "must be non-zero",
            ));
        }
    }

    Ok(())
}

/// Registry of validated planetary definitions indexed by insertion order and
/// name.
#[derive(Debug, Default, Clone)]
pub struct PlanetRegistry {
    planets: Vec<PlanetDef>,
    by_name: FxHashMap<String, usize>,
}

impl PlanetRegistry {
    /// Build a [`PlanetRegistry`] from compile-time static planet definitions,
    /// validating bounds and resolving spawn points.
    ///
    /// # Panics
    ///
    /// Panics if any static planet definition fails validation or spawn
    /// resolution.
    #[must_use]
    pub fn from_static_planets(planets: &'static [StaticPlanetDef]) -> Self {
        let mut ordered = planets.to_vec();
        ordered.sort_by(|a, b| a.name.cmp(b.name));

        let mut runtime = Vec::with_capacity(ordered.len());
        let mut by_name = FxHashMap::default();
        for (index, planet) in ordered.into_iter().enumerate() {
            by_name.insert(planet.name.to_owned(), index);
            let def = PlanetDef {
                name: planet.name.to_owned(),
                planet_kind: planet.planet_kind,
                center: planet.center,
                radius: planet.radius,
                mass_kg: planet.mass_kg,
                seed: planet.seed,
                surface_material: planet.surface_material,
                subsurface_material: planet.subsurface_material,
                core_material: planet.core_material,
                has_atmosphere: planet.has_atmosphere,
                atmosphere_height: planet.atmosphere_height,
                scale_height_m: planet.scale_height_m,
                atmosphere_gas: planet.atmosphere_gas,
                surface_pressure_pa: planet.surface_pressure_pa,
                surface_temperature_k: planet.surface_temperature_k,
                sea_level: planet.sea_level,
                sea_material: planet.sea_material,
                sea_ice: planet.sea_ice,
                axial_tilt_rad: planet.axial_tilt_rad,
                rotation_period_seconds: planet.rotation_period_seconds,
                noise_params: planet.noise_params,
                biome_table: planet
                    .biome_table
                    .iter()
                    .map(|biome| (*biome).to_owned())
                    .collect(),
                cave_params: planet.cave_params,
                spawn_column: planet.spawn_column,
                satellites: planet
                    .satellites
                    .iter()
                    .map(|sat| SatelliteDef {
                        name: sat.name.to_owned(),
                        orbit_radius_m: sat.orbit_radius_m,
                        orbital_period_seconds: sat.orbital_period_seconds,
                        radius_m: sat.radius_m,
                        mass_kg: sat.mass_kg,
                        inclination_rad: sat.inclination_rad,
                        initial_phase_rad: sat.initial_phase_rad,
                        surface_material: sat.surface_material,
                    })
                    .collect(),
                spawn_point: None,
            };
            validate_planet_def(&def)
                .unwrap_or_else(|error| panic!("invalid static planet definition: {error}"));
            runtime.push(def);
        }

        let mut registry = Self {
            planets: runtime,
            by_name,
        };
        registry
            .resolve_spawn_points()
            .unwrap_or_else(|error| panic!("{error}"));
        registry
    }

    /// Fill in every planet's `spawn_point` from its authored spawn column.
    ///
    /// Runs once, here, so that callers that read `spawn_point` get a
    /// position the terrain actually supports without each having to resolve
    /// it -- and so a planet whose column has no surface fails at load rather
    /// than by dropping a player into rock.
    fn resolve_spawn_points(&mut self) -> Result<(), PlanetLoadError> {
        for planet in &mut self.planets {
            let Some(column) = planet.spawn_column else {
                continue;
            };
            let resolved =
                crate::generator::resolve_spawn_point(planet, column).ok_or_else(|| {
                    PlanetLoadError::UnresolvableSpawn {
                        planet: planet.name.clone(),
                        x: column.x,
                        z: column.z,
                    }
                })?;
            planet.spawn_point = Some(resolved);
        }
        Ok(())
    }

    /// Parse planets, resolve cold-season heat transfer from the materials and locate spawn points.
    ///
    /// # Errors
    ///
    /// Returns [`PlanetLoadError`] on TOML syntax errors, invalid planet or
    /// satellite bounds, or unresolvable spawn columns.
    pub fn from_toml_str(
        input: &str,
        materials: &MaterialRegistry,
    ) -> Result<Self, PlanetLoadError> {
        #[derive(Deserialize)]
        struct PlanetAsset {
            #[serde(flatten)]
            planet: PlanetDef,
            initial_ice: Option<ColdSeason>,
        }
        #[derive(Deserialize)]
        struct PlanetTable {
            planets: FxHashMap<String, PlanetAsset>,
        }

        let parsed: PlanetTable = toml::from_str(input)?;
        let mut ordered = parsed.planets.into_iter().collect::<Vec<_>>();
        ordered.sort_by(|a, b| a.0.cmp(&b.0));

        let mut planets = Vec::with_capacity(ordered.len());
        let mut by_name = FxHashMap::default();
        for (index, (name, asset)) in ordered.into_iter().enumerate() {
            let mut def = asset.planet;
            def.name.clone_from(&name);
            def.sea_ice = asset
                .initial_ice
                .map(|season| season.resolve(&def, materials))
                .transpose()?;
            validate_planet_def(&def)?;
            by_name.insert(name, index);
            planets.push(def);
        }

        let mut registry = Self { planets, by_name };
        registry.resolve_spawn_points()?;
        Ok(registry)
    }

    /// Fail-fast cross-reference validation against loaded biome and material registries.
    ///
    /// # Errors
    ///
    /// Returns [`PlanetLoadError::UnknownBiome`] or
    /// [`PlanetLoadError::UnknownMaterial`] if any reference is missing.
    pub fn validate_references(
        &self,
        biomes: &BiomeRegistry,
        materials: &MaterialRegistry,
    ) -> Result<(), PlanetLoadError> {
        for planet in &self.planets {
            for biome in &planet.biome_table {
                if biomes.get_by_name(biome).is_none() {
                    return Err(PlanetLoadError::UnknownBiome {
                        planet: planet.name.clone(),
                        biome: biome.clone(),
                    });
                }
            }
            for (field, id) in [
                ("surface_material", planet.surface_material),
                ("subsurface_material", planet.subsurface_material),
                ("core_material", planet.core_material),
            ] {
                if materials.get(id).is_none() {
                    return Err(PlanetLoadError::UnknownMaterial {
                        planet: planet.name.clone(),
                        field,
                        material: id,
                    });
                }
            }
            if planet.has_atmosphere && materials.get(planet.atmosphere_gas).is_none() {
                return Err(PlanetLoadError::UnknownMaterial {
                    planet: planet.name.clone(),
                    field: "atmosphere_gas",
                    material: planet.atmosphere_gas,
                });
            }
            if planet.sea_level.is_some() && materials.get(planet.sea_material).is_none() {
                return Err(PlanetLoadError::UnknownMaterial {
                    planet: planet.name.clone(),
                    field: "sea_material",
                    material: planet.sea_material,
                });
            }
            if let Some(ice) = planet.sea_ice {
                ice_properties(planet, ice.material, materials)?;
            }
            for sat in &planet.satellites {
                if materials.get(sat.surface_material).is_none() {
                    return Err(PlanetLoadError::UnknownMaterial {
                        planet: planet.name.clone(),
                        field: "satellites.surface_material",
                        material: sat.surface_material,
                    });
                }
            }
        }
        Ok(())
    }

    /// Number of planets in the registry.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.planets.len()
    }

    /// Whether the registry contains no planets.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.planets.is_empty()
    }

    /// Look up a planet definition by registry index.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&PlanetDef> {
        self.planets.get(index)
    }

    /// Look up a planet definition by unique planet name.
    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<&PlanetDef> {
        self.by_name
            .get(name)
            .and_then(|&index| self.planets.get(index))
    }

    /// Iterate over all registered planet definitions in deterministic order.
    pub fn iter(&self) -> impl Iterator<Item = &PlanetDef> {
        self.planets.iter()
    }
}

#[cfg(test)]
pub(crate) fn test_materials() -> MaterialRegistry {
    MaterialRegistry::from_toml_str(include_str!("../../assets/materials.toml"))
        .expect("parse materials.toml")
}

#[cfg(test)]
pub(crate) fn test_planets() -> PlanetRegistry {
    PlanetRegistry::from_toml_str(include_str!("../../assets/planets.toml"), &test_materials())
        .expect("parse planets.toml")
}

#[cfg(test)]
mod tests {
    use super::{test_materials, test_planets as load_planets};
    use cosmos_core::biome::BiomeRegistry;

    use super::{PlanetKind, PlanetLoadError, PlanetRegistry};

    #[test]
    fn loads_all_seven_archetypes_from_assets() {
        let registry = load_planets();
        assert_eq!(registry.len(), 7);

        for kind in PlanetKind::all() {
            assert!(
                registry.iter().any(|planet| planet.planet_kind == kind),
                "missing planet archetype {kind:?} in assets/planets.toml"
            );
        }

        let start = registry.get_by_name("start").expect("start planet");
        // Spec 03 fixes the starter planet at a 5 km surface radius; the
        // horizon, the orbit numbers and the gameplay distances are all
        // derived from it, so it is pinned here rather than left to drift.
        assert_eq!(start.radius, 5000);
        assert_eq!(start.atmosphere_height, 8000);
        assert!((start.scale_height_m - 1200.0).abs() < 1e-3);
        assert!((start.surface_pressure_pa - 101_325.0).abs() < 1.0);
        assert!((start.surface_temperature_k - 288.0).abs() < 1e-3);
        assert!((start.rotation_period_seconds - 1200.0).abs() < 1e-3);
        assert!((start.surface_gravity_m_s2() - 9.81).abs() < 0.05);
        assert_eq!(start.surface_material, 6);
        assert_eq!(start.core_material, 2);
        assert!(start.has_atmosphere);
        assert_eq!(start.atmosphere_gas, cosmos_core::voxel::AIR_MATERIAL_ID);
        assert_eq!(start.planet_kind, PlanetKind::Starter);
        assert!(
            !start.biome_table.is_empty(),
            "start planet must define biomes"
        );
        assert!(
            !start.satellites.is_empty(),
            "start planet must define satellites"
        );
        assert!(start.spawn_point.is_some());

        let frozen = registry.get_by_name("frozen").expect("frozen planet");
        assert_eq!(frozen.surface_material, 16);
        assert_eq!(frozen.sea_material, 5);

        let gas_giant = registry.get_by_name("gas_giant").expect("gas_giant planet");
        assert_eq!(gas_giant.planet_kind, PlanetKind::GasGiant);
        assert!(gas_giant.radius >= 15_000);
        assert!(gas_giant.surface_pressure_pa >= 1_000_000.0);

        let belt = registry
            .get_by_name("asteroid_belt")
            .expect("asteroid_belt planet");
        assert_eq!(belt.planet_kind, PlanetKind::AsteroidBelt);
        assert!(!belt.has_atmosphere);
        assert_eq!(belt.surface_pressure_pa, 0.0);
        assert_eq!(belt.atmosphere_gas, 0);

        // The spawn must sit on the surface the generator actually produces,
        // not at the radius: the terrain noise displaces it by up to
        // `amplitude` voxels, and a spawn pinned to `radius + 4` buried the
        // player in whichever hillside the noise happened to raise there.
        let spawn = start.spawn_point.expect("resolved start spawn");
        let column = start.spawn_column.expect("start spawn column");
        assert_eq!(spawn.x, column.x);
        assert_eq!(spawn.z, column.z);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "start planet noise amplitude is small and fits in i64"
        )]
        let amplitude = start.noise_params.amplitude.ceil() as i64 + 2;
        assert!(
            (start.radius - amplitude..=start.radius + amplitude).contains(&spawn.y),
            "resolved spawn {} outside the terrain band around radius {}",
            spawn.y,
            start.radius
        );
    }

    #[test]
    fn planets_cross_references_validate_against_assets() {
        let planets = load_planets();
        let biomes = BiomeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/biomes.toml"
        )))
        .expect("parse biomes.toml");
        let materials = test_materials();
        planets
            .validate_references(&biomes, &materials)
            .expect("all planet biome/material references must be valid");
    }

    #[test]
    fn rejects_invalid_si_bounds_fail_fast() {
        let base = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        ));

        let materials = test_materials();
        for (from, to, field) in [
            (
                "freezing_seconds = 10368000",
                "freezing_seconds = 0",
                "initial_ice.freezing_seconds",
            ),
            (
                "initial_ice = { material = 16",
                "initial_ice = { material = 2",
                "initial_ice.material",
            ),
            (
                "sea_material = 5",
                "sea_material = 3",
                "initial_ice.material",
            ),
        ] {
            let invalid = base.replacen(from, to, 1);
            assert!(matches!(
                PlanetRegistry::from_toml_str(&invalid, &materials),
                Err(PlanetLoadError::InvalidField { field: actual, .. }) if actual == field
            ));
        }

        let bad_mass = base.replacen("mass_kg = 3.6745e18", "mass_kg = -1.0", 1);
        assert!(matches!(
            PlanetRegistry::from_toml_str(&bad_mass, &materials),
            Err(PlanetLoadError::InvalidField {
                field: "mass_kg",
                ..
            })
        ));

        let bad_scale = base.replacen("scale_height_m = 1200.0", "scale_height_m = 0.0", 1);
        assert!(matches!(
            PlanetRegistry::from_toml_str(&bad_scale, &materials),
            Err(PlanetLoadError::InvalidField {
                field: "scale_height_m",
                ..
            })
        ));

        let bad_tilt = base.replacen("axial_tilt_rad = 0.4091", "axial_tilt_rad = 4.5", 1);
        assert!(matches!(
            PlanetRegistry::from_toml_str(&bad_tilt, &materials),
            Err(PlanetLoadError::InvalidField {
                field: "axial_tilt_rad",
                ..
            })
        ));

        let bad_orbit = base.replacen("orbit_radius_m = 22000.0", "orbit_radius_m = 100.0", 1);
        assert!(matches!(
            PlanetRegistry::from_toml_str(&bad_orbit, &materials),
            Err(PlanetLoadError::InvalidSatelliteField {
                field: "orbit_radius_m",
                ..
            })
        ));
    }
}
