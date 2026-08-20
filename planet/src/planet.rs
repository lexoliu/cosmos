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
    pub spawn_point: Option<WorldPos>,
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
                spawn_point: planet.spawn_point,
            });
        }

        Self {
            planets: runtime,
            by_name,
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

        Ok(Self { planets, by_name })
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
    }
}
