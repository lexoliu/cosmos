use serde::{Deserialize, Serialize};

use crate::voxel::MaterialId;

/// Registry index identifying a planetary biome.
pub type BiomeId = u16;

/// Per-metre vertical coverage of one type of plant tissue. Bit zero
/// marks the uppermost voxel. A generated tree spans at most 28 metres.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlantLayer {
    /// Material of the highest occupied voxel. Empty layers have mask zero.
    pub material: MaterialId,
    /// Elevation of the uppermost voxel centre relative to mean radius.
    pub top_m: i32,
    /// Bit n marks the voxel n metres below the uppermost voxel.
    pub mask: u32,
}

/// Ground and vegetation for one radial column. Retaining empty levels
/// lets an observer see shafts of daylight under distant tree crowns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceColumn {
    /// Material exposed at the ground or sea surface.
    pub material: MaterialId,
    /// Ground or sea surface elevation relative to mean radius.
    pub elevation_m: f32,
    /// Woody stems and branches.
    pub wood: PlantLayer,
    /// Leaf clusters.
    pub leaves: PlantLayer,
}

/// Ecological, geological, and climatic parameters for a biome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BiomeDef {
    /// Unique biome identifier.
    pub name: String,
    /// Primary surface soil or rock material.
    pub surface_material: MaterialId,
    /// Subsurface regolith or bedrock material.
    pub subsurface_material: MaterialId,
    /// Sediment or ice in the wave-washed shore zone.
    pub shore_material: MaterialId,
    /// Bed material beneath deeper water.
    pub seabed_material: MaterialId,
    /// Normalized vegetation cover density in `0..=1`.
    pub vegetation_density: f32,
    /// Tree species names eligible to spawn in this biome.
    pub tree_species: Vec<String>,
    /// Creature species names eligible to spawn in this biome.
    pub creature_species: Vec<String>,
    /// Relative ore spawn weights for underground veins.
    pub ore_weights: Vec<BiomeOreWeight>,
    /// Mean surface temperature in kelvin (`K`).
    pub base_temperature: f32,
    /// Normalized precipitation factor in `0..=1`.
    pub precipitation: f32,
}

/// Weighted ore generation entry for a biome.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BiomeOreWeight {
    /// Ore voxel material identifier.
    pub material: MaterialId,
    /// Positive relative selection weight.
    pub weight: f32,
}

/// Compile-time static representation of a [`BiomeDef`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticBiomeDef {
    /// Unique static biome identifier.
    pub name: &'static str,
    /// Primary surface material.
    pub surface_material: MaterialId,
    /// Subsurface material.
    pub subsurface_material: MaterialId,
    /// Sediment or ice in the wave-washed shore zone.
    pub shore_material: MaterialId,
    /// Bed material beneath deeper water.
    pub seabed_material: MaterialId,
    /// Normalized vegetation cover density in `0..=1`.
    pub vegetation_density: f32,
    /// Static slice of eligible tree species identifiers.
    pub tree_species: &'static [&'static str],
    /// Static slice of eligible creature species identifiers.
    pub creature_species: &'static [&'static str],
    /// Static slice of ore generation weights.
    pub ore_weights: &'static [BiomeOreWeight],
    /// Mean surface temperature in kelvin (`K`).
    pub base_temperature: f32,
    /// Normalized precipitation factor in `0..=1`.
    pub precipitation: f32,
}

/// Loaded registry of biome definitions indexed by [`BiomeId`].
#[derive(Debug, Default, Clone)]
pub struct BiomeRegistry {
    biomes: Vec<BiomeDef>,
}

impl BiomeRegistry {
    /// Builds a [`BiomeRegistry`] from compile-time static biome definitions.
    ///
    /// # Panics
    ///
    /// Panics if any biome fails [`Self::new`] validation.
    #[must_use]
    pub fn from_static_biomes(biomes: &'static [StaticBiomeDef]) -> Self {
        Self::new(
            biomes
                .iter()
                .map(|biome| BiomeDef {
                    name: biome.name.to_owned(),
                    surface_material: biome.surface_material,
                    subsurface_material: biome.subsurface_material,
                    shore_material: biome.shore_material,
                    seabed_material: biome.seabed_material,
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

    /// Validates and wraps a list of [`BiomeDef`] entries into a [`BiomeRegistry`].
    ///
    /// # Panics
    ///
    /// Panics if any biome has an empty name, out-of-range `vegetation_density` or
    /// `precipitation` (`0..=1`), missing trees for vegetated biomes, empty ore lists, or non-positive ore weights.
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
            if biome.vegetation_density > 0.0 {
                assert!(
                    !biome.tree_species.is_empty(),
                    "biome {} with positive vegetation_density must define at least one tree species",
                    biome.name
                );
            }
            // Bare ice and mineral surfaces can support no resident fauna.
            assert!(
                biome.base_temperature.is_finite() && biome.base_temperature > 0.0,
                "biome {} requires a positive finite temperature in kelvin",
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

    /// Parses a biome registry from TOML text containing `[[biome]]` entries.
    ///
    /// # Errors
    ///
    /// Returns a [`toml::de::Error`] if `input` is not valid biome registry TOML.
    ///
    /// # Panics
    ///
    /// Panics if any parsed biome fails [`Self::new`] validation.
    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct BiomeTable {
            biome: Vec<BiomeDef>,
        }

        let parsed: BiomeTable = toml::from_str(input)?;
        Ok(Self::new(parsed.biome))
    }

    /// Returns the biome definition for `id`, or `None` if out of bounds.
    #[must_use]
    pub fn get(&self, id: BiomeId) -> Option<&BiomeDef> {
        self.biomes.get(usize::from(id))
    }

    /// Looks up a biome definition by its unique `name`.
    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<&BiomeDef> {
        self.biomes.iter().find(|biome| biome.name == name)
    }

    /// Returns the number of registered biomes.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.biomes.len()
    }

    /// Returns `true` if the registry contains no biomes.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.biomes.is_empty()
    }

    /// Iterates `(BiomeId, &BiomeDef)` pairs in registry ID order.
    ///
    /// # Panics
    ///
    /// Panics when advancing the iterator if the registry contains more than `u16::MAX` biomes.
    pub fn iter(&self) -> impl Iterator<Item = (BiomeId, &BiomeDef)> {
        self.biomes.iter().enumerate().map(|(index, biome)| {
            (
                u16::try_from(index).expect("biome registry index overflowed BiomeId"),
                biome,
            )
        })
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
        assert_ne!(temperate.tree_species, Vec::<String>::new());
    }
}
