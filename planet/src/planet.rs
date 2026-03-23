use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use cosmos_core::coord::WorldPos;
use cosmos_core::voxel::MaterialId;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoiseParams {
    pub frequency: f32,
    pub amplitude: f32,
    pub octaves: u8,
    pub lacunarity: f32,
    pub gain: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanetDef {
    pub name: String,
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
    pub spawn_point: Option<WorldPos>,
}

#[derive(Debug, Default, Clone)]
pub struct PlanetRegistry {
    planets: Vec<PlanetDef>,
    by_name: FxHashMap<String, usize>,
}

impl PlanetRegistry {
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

    #[must_use]
    pub fn iter(&self) -> impl Iterator<Item = &PlanetDef> {
        self.planets.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::PlanetRegistry;

    #[test]
    fn loads_start_planet_from_assets() {
        let registry = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets.toml");
        let start = registry.get_by_name("start").expect("start planet");
        assert_eq!(start.radius, 256);
        assert_eq!(start.surface_material, 5);
        assert_eq!(start.core_material, 1);
        assert!(start.has_atmosphere);
        assert!(start.spawn_point.is_some());
    }
}
