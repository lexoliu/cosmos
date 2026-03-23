use serde::{Deserialize, Serialize};

use crate::voxel::MaterialId;

pub type BiomeId = u16;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BiomeDef {
    pub name: String,
    pub surface_material: MaterialId,
    pub subsurface_material: MaterialId,
    pub vegetation_density: f32,
    pub tree_species: Vec<String>,
    pub creature_species: Vec<String>,
    pub ore_weights: Vec<BiomeOreWeight>,
    pub base_temperature: f32,
    pub precipitation: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BiomeOreWeight {
    pub material: MaterialId,
    pub weight: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticBiomeDef {
    pub name: &'static str,
    pub surface_material: MaterialId,
    pub subsurface_material: MaterialId,
    pub vegetation_density: f32,
    pub tree_species: &'static [&'static str],
    pub creature_species: &'static [&'static str],
    pub ore_weights: &'static [BiomeOreWeight],
    pub base_temperature: f32,
    pub precipitation: f32,
}

#[derive(Debug, Default, Clone)]
pub struct BiomeRegistry {
    biomes: Vec<BiomeDef>,
}

impl BiomeRegistry {
    #[must_use]
    pub fn from_static_biomes(biomes: &'static [StaticBiomeDef]) -> Self {
        Self::new(
            biomes
                .iter()
                .map(|biome| BiomeDef {
                    name: biome.name.to_owned(),
                    surface_material: biome.surface_material,
                    subsurface_material: biome.subsurface_material,
                    vegetation_density: biome.vegetation_density,
                    tree_species: biome
                        .tree_species
                        .iter()
                        .map(|species| (*species).to_owned())
                        .collect(),
                    creature_species: biome
                        .creature_species
                        .iter()
                        .map(|species| (*species).to_owned())
                        .collect(),
                    ore_weights: biome.ore_weights.to_vec(),
                    base_temperature: biome.base_temperature,
                    precipitation: biome.precipitation,
                })
                .collect(),
        )
    }

    #[must_use]
    pub fn new(biomes: Vec<BiomeDef>) -> Self {
        for biome in &biomes {
            assert!(!biome.name.is_empty(), "biome name must not be empty");
            assert!(
                (0.0..=1.0).contains(&biome.vegetation_density),
                "biome {} vegetation_density must be within 0..=1",
                biome.name
            );
            assert!(
                (0.0..=1.0).contains(&biome.precipitation),
                "biome {} precipitation must be within 0..=1",
                biome.name
            );
            assert!(
                !biome.tree_species.is_empty(),
                "biome {} must define at least one tree species",
                biome.name
            );
            assert!(
                !biome.creature_species.is_empty(),
                "biome {} must define at least one creature species",
                biome.name
            );
            assert!(
                !biome.ore_weights.is_empty(),
                "biome {} must define ore weights",
                biome.name
            );
            for ore in &biome.ore_weights {
                assert!(
                    ore.weight > 0.0,
                    "biome {} ore weight must be positive",
                    biome.name
                );
            }
        }
        Self { biomes }
    }

    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct BiomeTable {
            biome: Vec<BiomeDef>,
        }

        let parsed: BiomeTable = toml::from_str(input)?;
        Ok(Self::new(parsed.biome))
    }

    #[must_use]
    pub fn get(&self, id: BiomeId) -> Option<&BiomeDef> {
        self.biomes.get(usize::from(id))
    }

    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<&BiomeDef> {
        self.biomes.iter().find(|biome| biome.name == name)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.biomes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.biomes.is_empty()
    }

    #[must_use]
    pub fn iter(&self) -> impl Iterator<Item = (BiomeId, &BiomeDef)> {
        self.biomes
            .iter()
            .enumerate()
            .map(|(index, biome)| (index as BiomeId, biome))
    }
}

#[cfg(test)]
mod tests {
    use super::BiomeRegistry;

    #[test]
    fn biomes_asset_loads() {
        let registry = BiomeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/biomes.toml"
        )))
        .expect("parse biomes.toml");
        assert!(!registry.is_empty());
        assert!(registry.len() >= 4);
        let temperate = registry.get(0).expect("temperate biome");
        assert!(temperate.vegetation_density > 0.0);
        assert!(!temperate.tree_species.is_empty());
    }
}
