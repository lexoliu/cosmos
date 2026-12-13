use std::f32::consts::PI;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::WorldPos;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::{MAX_ENCODABLE_TEMPERATURE_KELVIN, MaterialId};

/// Newtonian gravitational constant `G` in SI units (`m^3 / (kg * s^2)`).
pub const GRAVITATIONAL_CONSTANT: f64 = 6.674_30e-11;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlanetKind {
    Starter,
    Desert,
    Frozen,
    Volcanic,
    GasGiant,
    AsteroidBelt,
    Radiation,
}

impl PlanetKind {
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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoiseParams {
    pub frequency: f32,
    pub amplitude: f32,
    pub octaves: u8,
    pub lacunarity: f32,
    pub gain: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CaveParams {
    pub frequency: f32,
    pub threshold: f32,
    pub warp_amplitude: f32,
    pub min_depth: i64,
    pub max_depth: i64,
    pub lake_chance: f32,
    pub crystal_chance: f32,
    pub mushroom_chance: f32,
}

/// Natural satellite orbiting a parent planet, expressed in SI units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SatelliteDef {
    pub name: String,
    pub orbit_radius_m: f64,
    pub orbital_period_seconds: f32,
    pub radius_m: i64,
    pub mass_kg: f64,
    pub inclination_rad: f32,
    pub initial_phase_rad: f32,
    pub surface_material: MaterialId,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticSatelliteDef {
    pub name: &'static str,
    pub orbit_radius_m: f64,
    pub orbital_period_seconds: f32,
    pub radius_m: i64,
    pub mass_kg: f64,
    pub inclination_rad: f32,
    pub initial_phase_rad: f32,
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
    pub x: i64,
    pub z: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanetDef {
    pub name: String,
    pub planet_kind: PlanetKind,
    pub center: WorldPos,
    /// Mean surface radius in voxels (= metres).
    pub radius: i64,
    /// Planetary mass in kilograms (`g = G * mass_kg / r^2`).
    pub mass_kg: f64,
    pub seed: u64,
    pub surface_material: MaterialId,
    pub subsurface_material: MaterialId,
    pub core_material: MaterialId,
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
    pub sea_material: MaterialId,
    /// Axial obliquity in radians (`0..=pi`).
    pub axial_tilt_rad: f32,
    /// Sidereal rotation period in seconds.
    pub rotation_period_seconds: f32,
    pub noise_params: NoiseParams,
    pub biome_table: Vec<String>,
    pub cave_params: CaveParams,
    pub spawn_column: Option<SpawnColumn>,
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
        let r = self.radius as f64;
        GRAVITATIONAL_CONSTANT * self.mass_kg / (r * r)
    }

    /// Unit spin axis tilted from `+Y` by `axial_tilt_rad` in the XY plane.
    #[must_use]
    pub fn spin_axis(&self) -> [f64; 3] {
        let tilt = f64::from(self.axial_tilt_rad);
        [tilt.sin(), tilt.cos(), 0.0]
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticPlanetDef {
    pub name: &'static str,
    pub planet_kind: PlanetKind,
    pub center: WorldPos,
    pub radius: i64,
    pub mass_kg: f64,
    pub seed: u64,
    pub surface_material: MaterialId,
    pub subsurface_material: MaterialId,
    pub core_material: MaterialId,
    pub has_atmosphere: bool,
    pub atmosphere_height: i64,
    pub scale_height_m: f32,
    pub atmosphere_gas: MaterialId,
    pub surface_pressure_pa: f32,
    pub surface_temperature_k: f32,
    pub sea_level: Option<i64>,
    pub sea_material: MaterialId,
    pub axial_tilt_rad: f32,
    pub rotation_period_seconds: f32,
    pub noise_params: NoiseParams,
    pub biome_table: &'static [&'static str],
    pub cave_params: CaveParams,
    pub spawn_column: Option<SpawnColumn>,
    pub satellites: &'static [StaticSatelliteDef],
}

#[derive(Debug, Error)]
pub enum PlanetLoadError {
    #[error("failed to parse planets TOML: {0}")]
    Toml(#[from] toml::de::Error),
    #[error("planet '{planet}' has invalid field '{field}': {reason}")]
    InvalidField {
        planet: String,
        field: &'static str,
        reason: String,
    },
    #[error("planet '{planet}' satellite '{satellite}' has invalid field '{field}': {reason}")]
    InvalidSatelliteField {
        planet: String,
        satellite: String,
        field: &'static str,
        reason: String,
    },
    #[error("planet '{planet}' references unknown biome '{biome}'")]
    UnknownBiome { planet: String, biome: String },
    #[error("planet '{planet}' field '{field}' references unknown material id {material}")]
    UnknownMaterial {
        planet: String,
        field: &'static str,
        material: MaterialId,
    },
    #[error("planet '{planet}' spawn column ({x}, {z}) has no surface to stand on")]
    UnresolvableSpawn { planet: String, x: i64, z: i64 },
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
    if planet.surface_material == 0 {
        return Err(invalid_field(name, "surface_material", "must be non-zero"));
    }
    if planet.subsurface_material == 0 {
        return Err(invalid_field(
            name,
            "subsurface_material",
            "must be non-zero",
        ));
    }
    if planet.core_material == 0 {
        return Err(invalid_field(name, "core_material", "must be non-zero"));
    }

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

    if !planet.surface_temperature_k.is_finite()
        || !(1.0..=MAX_ENCODABLE_TEMPERATURE_KELVIN).contains(&planet.surface_temperature_k)
    {
        return Err(invalid_field(
            name,
            "surface_temperature_k",
            format!("must be finite and within 1.0..={MAX_ENCODABLE_TEMPERATURE_KELVIN} K"),
        ));
    }

    match planet.sea_level {
        Some(sea_r) => {
            let max_sea = planet.radius + planet.noise_params.amplitude.ceil().max(0.0) as i64 + 64;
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

    let noise = planet.noise_params;
    if !noise.frequency.is_finite() || noise.frequency <= 0.0 {
        return Err(invalid_field(
            name,
            "noise_params.frequency",
            "must be finite and strictly positive",
        ));
    }
    if !noise.amplitude.is_finite()
        || noise.amplitude < 0.0
        || noise.amplitude >= planet.radius as f32 * 0.5
    {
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

#[derive(Debug, Default, Clone)]
pub struct PlanetRegistry {
    planets: Vec<PlanetDef>,
    by_name: FxHashMap<String, usize>,
}

impl PlanetRegistry {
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

    pub fn from_toml_str(input: &str) -> Result<Self, PlanetLoadError> {
        #[derive(Deserialize)]
        struct PlanetTable {
            planets: FxHashMap<String, PlanetDef>,
        }

        let parsed: PlanetTable = toml::from_str(input)?;
        let mut ordered = parsed.planets.into_iter().collect::<Vec<_>>();
        ordered.sort_by(|a, b| a.0.cmp(&b.0));

        let mut planets = Vec::with_capacity(ordered.len());
        let mut by_name = FxHashMap::default();
        for (index, (name, mut def)) in ordered.into_iter().enumerate() {
            def.name = name.clone();
            validate_planet_def(&def)?;
            by_name.insert(name, index);
            planets.push(def);
        }

        let mut registry = Self { planets, by_name };
        registry.resolve_spawn_points()?;
        Ok(registry)
    }

    /// Fail-fast cross-reference validation against loaded biome and material registries.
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

    #[must_use]
    pub fn len(&self) -> usize {
        self.planets.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.planets.is_empty()
    }

    #[must_use]
    pub fn get(&self, index: usize) -> Option<&PlanetDef> {
        self.planets.get(index)
    }

    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<&PlanetDef> {
        self.by_name
            .get(name)
            .and_then(|&index| self.planets.get(index))
    }

    pub fn iter(&self) -> impl Iterator<Item = &PlanetDef> {
        self.planets.iter()
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::biome::BiomeRegistry;
    use cosmos_core::material::MaterialRegistry;

    use super::{PlanetKind, PlanetLoadError, PlanetRegistry};

    fn load_planets() -> PlanetRegistry {
        PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets.toml")
    }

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
        assert!(!start.biome_table.is_empty());
        assert!(!start.satellites.is_empty());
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
        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials.toml");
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

        let bad_mass = base.replacen("mass_kg = 3.6745e18", "mass_kg = -1.0", 1);
        assert!(matches!(
            PlanetRegistry::from_toml_str(&bad_mass),
            Err(PlanetLoadError::InvalidField {
                field: "mass_kg",
                ..
            })
        ));

        let bad_scale = base.replacen("scale_height_m = 1200.0", "scale_height_m = 0.0", 1);
        assert!(matches!(
            PlanetRegistry::from_toml_str(&bad_scale),
            Err(PlanetLoadError::InvalidField {
                field: "scale_height_m",
                ..
            })
        ));

        let bad_tilt = base.replacen("axial_tilt_rad = 0.4091", "axial_tilt_rad = 4.5", 1);
        assert!(matches!(
            PlanetRegistry::from_toml_str(&bad_tilt),
            Err(PlanetLoadError::InvalidField {
                field: "axial_tilt_rad",
                ..
            })
        ));

        let bad_orbit = base.replacen("orbit_radius_m = 22000.0", "orbit_radius_m = 100.0", 1);
        assert!(matches!(
            PlanetRegistry::from_toml_str(&bad_orbit),
            Err(PlanetLoadError::InvalidSatelliteField {
                field: "orbit_radius_m",
                ..
            })
        ));
    }
}
