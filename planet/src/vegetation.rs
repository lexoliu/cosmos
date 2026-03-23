use cosmos_core::vegetation::VegetationSpeciesDef;
use serde::Deserialize;

#[derive(Debug, Default, Clone)]
pub struct VegetationRegistry {
    species: Vec<VegetationSpeciesDef>,
}

impl VegetationRegistry {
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

    #[must_use]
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
