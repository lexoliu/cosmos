use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use cosmos_core::coord::WorldPos;
use cosmos_core::voxel::MaterialId;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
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
    pub radius: i64,
    pub seed: u64,
    pub surface_material: MaterialId,
    pub subsurface_material: MaterialId,
    pub core_material: MaterialId,
    pub has_atmosphere: bool,
    pub atmosphere_height: i64,
    pub sea_level: Option<i64>,
    pub sea_material: MaterialId,
    pub noise_params: NoiseParams,
    pub biome_table: Vec<String>,
    pub cave_params: CaveParams,
    pub spawn_column: Option<SpawnColumn>,
    /// Resolved from `spawn_column` against generated terrain when the
    /// registry is built; never read from the asset file.
    #[serde(skip)]
    pub spawn_point: Option<WorldPos>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticPlanetDef {
    pub name: &'static str,
    pub planet_kind: PlanetKind,
    pub center: WorldPos,
    pub radius: i64,
    pub seed: u64,
    pub surface_material: MaterialId,
    pub subsurface_material: MaterialId,
    pub core_material: MaterialId,
    pub has_atmosphere: bool,
    pub atmosphere_height: i64,
    pub sea_level: Option<i64>,
    pub sea_material: MaterialId,
    pub noise_params: NoiseParams,
    pub biome_table: &'static [&'static str],
    pub cave_params: CaveParams,
    pub spawn_column: Option<SpawnColumn>,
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
            runtime.push(PlanetDef {
                name: planet.name.to_owned(),
                planet_kind: planet.planet_kind,
                center: planet.center,
                radius: planet.radius,
                seed: planet.seed,
                surface_material: planet.surface_material,
                subsurface_material: planet.subsurface_material,
                core_material: planet.core_material,
                has_atmosphere: planet.has_atmosphere,
                atmosphere_height: planet.atmosphere_height,
                sea_level: planet.sea_level,
                sea_material: planet.sea_material,
                noise_params: planet.noise_params,
                biome_table: planet
                    .biome_table
                    .iter()
                    .map(|biome| (*biome).to_owned())
                    .collect(),
                cave_params: planet.cave_params,
                spawn_column: planet.spawn_column,
                spawn_point: None,
            });
        }

        let mut registry = Self {
            planets: runtime,
            by_name,
        };
        registry.resolve_spawn_points();
        registry
    }

    /// Fill in every planet's `spawn_point` from its authored spawn column.
    ///
    /// Runs once, here, so that the ~40 places that read `spawn_point` get a
    /// position the terrain actually supports without each having to resolve
    /// it -- and so a planet whose column has no surface fails at load rather
    /// than by dropping a player into rock.
    fn resolve_spawn_points(&mut self) {
        for planet in &mut self.planets {
            let Some(column) = planet.spawn_column else {
                continue;
            };
            planet.spawn_point = Some(
                crate::generator::resolve_spawn_point(planet, column).unwrap_or_else(|| {
                    panic!(
                        "planet {} has spawn column ({}, {}) with no surface to stand on",
                        planet.name, column.x, column.z
                    )
                }),
            );
        }
    }

    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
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
            by_name.insert(name, index);
            planets.push(def);
        }

        let mut registry = Self { planets, by_name };
        registry.resolve_spawn_points();
        Ok(registry)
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
    use super::{PlanetKind, PlanetRegistry};

    #[test]
    fn loads_start_planet_from_assets() {
        let registry = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets.toml");
        let start = registry.get_by_name("start").expect("start planet");
        // Spec 03 fixes the starter planet at a 5 km surface radius; the
        // horizon, the orbit numbers and the gameplay distances are all
        // derived from it, so it is pinned here rather than left to drift.
        assert_eq!(start.radius, 5000);
        assert_eq!(start.atmosphere_height, 8000);
        assert_eq!(start.surface_material, 5);
        assert_eq!(start.core_material, 1);
        assert!(start.has_atmosphere);
        assert_eq!(start.planet_kind, PlanetKind::Starter);
        assert!(!start.biome_table.is_empty());
        assert!(start.spawn_point.is_some());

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
}
