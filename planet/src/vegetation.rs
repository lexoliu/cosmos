use cosmos_core::vegetation::{
    CanopyAlgorithm, LSystemDef, LSystemRule, TreeGrowthStage, VegetationSpeciesDef,
};
use serde::Deserialize;

#[derive(Debug, Clone, PartialEq)]
pub struct StaticVegetationSpeciesDef {
    pub name: &'static str,
    pub trunk_material: u16,
    pub leaf_material: u16,
    pub lsystem: StaticLSystemDef,
    pub canopy_algorithm: CanopyAlgorithm,
    pub growth_stages: &'static [TreeGrowthStage],
    pub biomes: &'static [&'static str],
    pub min_spacing: u8,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StaticLSystemDef {
    pub axiom: &'static str,
    pub rules: &'static [StaticLSystemRule],
    pub iterations: u8,
    pub segment_length: u8,
    pub branch_angle: f32,
    pub trunk_radius: u8,
    pub randomness: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticLSystemRule {
    pub symbol: char,
    pub expansion: &'static str,
}

#[derive(Debug, Default, Clone)]
pub struct VegetationRegistry {
    species: Vec<VegetationSpeciesDef>,
}

impl VegetationRegistry {
    #[must_use]
    pub fn from_static_species(species: &'static [StaticVegetationSpeciesDef]) -> Self {
        Self::new(
            species
                .iter()
                .map(|entry| VegetationSpeciesDef {
                    name: entry.name.to_owned(),
                    trunk_material: entry.trunk_material,
                    leaf_material: entry.leaf_material,
                    lsystem: LSystemDef {
                        axiom: entry.lsystem.axiom.to_owned(),
                        rules: entry
                            .lsystem
                            .rules
                            .iter()
                            .map(|rule| LSystemRule {
                                symbol: rule.symbol,
                                expansion: rule.expansion.to_owned(),
                            })
                            .collect(),
                        iterations: entry.lsystem.iterations,
                        segment_length: entry.lsystem.segment_length,
                        branch_angle: entry.lsystem.branch_angle,
                        trunk_radius: entry.lsystem.trunk_radius,
                        randomness: entry.lsystem.randomness,
                    },
                    canopy_algorithm: entry.canopy_algorithm.clone(),
                    growth_stages: entry.growth_stages.to_vec(),
                    biomes: entry
                        .biomes
                        .iter()
                        .map(|biome| (*biome).to_owned())
                        .collect(),
                    min_spacing: entry.min_spacing,
                })
                .collect(),
        )
    }

    #[must_use]
    pub fn new(species: Vec<VegetationSpeciesDef>) -> Self {
        for entry in &species {
            assert!(
                !entry.name.is_empty(),
                "vegetation species name must not be empty"
            );
            assert!(
                !entry.growth_stages.is_empty(),
                "vegetation species {} must define growth stages",
                entry.name
            );
            assert!(
                !entry.biomes.is_empty(),
                "vegetation species {} must reference biomes",
                entry.name
            );
        }
        Self { species }
    }

    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct VegetationTable {
            species: Vec<VegetationSpeciesDef>,
        }

        let parsed: VegetationTable = toml::from_str(input)?;
        Ok(Self::new(parsed.species))
    }

    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<&VegetationSpeciesDef> {
        self.species.iter().find(|entry| entry.name == name)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.species.len()
    }

    /// Whether this holds nothing at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.species.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &VegetationSpeciesDef> {
        self.species.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::VegetationRegistry;

    #[test]
    fn vegetation_asset_loads() {
        let registry = VegetationRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/vegetation.toml"
        )))
        .expect("parse vegetation.toml");
        assert!(registry.len() >= 4);
        assert!(registry.get_by_name("oak").is_some());
    }
}
