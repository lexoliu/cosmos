use serde::{Deserialize, Serialize};

/// Registry index identifying a crop species.
pub type CropId = u16;

/// Growth requirements and visual material for a single crop stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CropStageDef {
    /// Stage duration in simulation ticks.
    pub duration_ticks: u32,
    /// Voxel material displayed while the crop is in this stage.
    pub model_material: crate::voxel::MaterialId,
    /// Minimum normalized light required to progress (`0..=1`).
    pub min_light: f32,
    /// Minimum viable temperature in kelvin (`K`).
    pub min_temperature: u16,
    /// Maximum viable temperature in kelvin (`K`).
    pub max_temperature: u16,
    /// Water consumed per simulation tick.
    pub water_per_tick: f32,
    /// Soil nutrients consumed per simulation tick.
    pub nutrient_per_tick: f32,
}

/// Complete agricultural crop species definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CropDef {
    /// Unique crop identifier.
    pub name: String,
    /// Ordered developmental stages from planting to harvest.
    pub stages: Vec<CropStageDef>,
    /// Harvested crop product material.
    pub yield_material: crate::voxel::MaterialId,
    /// Number of units yielded on harvest.
    pub yield_count: u8,
    /// Seed material required for planting.
    pub seed_material: crate::voxel::MaterialId,
    /// Whether the crop regrows from an earlier stage after harvest.
    pub can_ratoon: bool,
}

/// Loaded registry of crop species indexed by [`CropId`].
#[derive(Debug, Default, Clone)]
pub struct CropRegistry {
    crops: Vec<CropDef>,
}

/// Compile-time static representation of a [`CropStageDef`].
#[derive(Debug, Clone, PartialEq)]
pub struct StaticCropStageDef {
    /// Stage duration in simulation ticks.
    pub duration_ticks: u32,
    /// Voxel material displayed while the crop is in this stage.
    pub model_material: crate::voxel::MaterialId,
    /// Minimum normalized light required to progress (`0..=1`).
    pub min_light: f32,
    /// Minimum viable temperature in kelvin (`K`).
    pub min_temperature: u16,
    /// Maximum viable temperature in kelvin (`K`).
    pub max_temperature: u16,
    /// Water consumed per simulation tick.
    pub water_per_tick: f32,
    /// Soil nutrients consumed per simulation tick.
    pub nutrient_per_tick: f32,
}

/// Compile-time static representation of a [`CropDef`].
#[derive(Debug, Clone, PartialEq)]
pub struct StaticCropDef {
    /// Unique static crop identifier.
    pub name: &'static str,
    /// Static slice of developmental stages.
    pub stages: &'static [StaticCropStageDef],
    /// Harvested crop product material.
    pub yield_material: crate::voxel::MaterialId,
    /// Number of units yielded on harvest.
    pub yield_count: u8,
    /// Seed material required for planting.
    pub seed_material: crate::voxel::MaterialId,
    /// Whether the crop regrows after harvest.
    pub can_ratoon: bool,
}

impl CropRegistry {
    /// Builds a [`CropRegistry`] from compile-time static crop definitions.
    ///
    /// # Panics
    ///
    /// Panics if any crop fails [`Self::new`] validation.
    #[must_use]
    pub fn from_static_crops(crops: &'static [StaticCropDef]) -> Self {
        Self::new(
            crops
                .iter()
                .map(|crop| CropDef {
                    name: crop.name.to_owned(),
                    stages: crop
                        .stages
                        .iter()
                        .map(|stage| CropStageDef {
                            duration_ticks: stage.duration_ticks,
                            model_material: stage.model_material,
                            min_light: stage.min_light,
                            min_temperature: stage.min_temperature,
                            max_temperature: stage.max_temperature,
                            water_per_tick: stage.water_per_tick,
                            nutrient_per_tick: stage.nutrient_per_tick,
                        })
                        .collect(),
                    yield_material: crop.yield_material,
                    yield_count: crop.yield_count,
                    seed_material: crop.seed_material,
                    can_ratoon: crop.can_ratoon,
                })
                .collect(),
        )
    }

    /// Validates and wraps a list of [`CropDef`] entries into a [`CropRegistry`].
    ///
    /// # Panics
    ///
    /// Panics if any crop has an empty stage list or a stage with `duration_ticks == 0`.
    #[must_use]
    pub fn new(crops: Vec<CropDef>) -> Self {
        for crop in &crops {
            assert!(
                !crop.stages.is_empty(),
                "crop {} must define at least one stage",
                crop.name
            );
            for stage in &crop.stages {
                assert!(
                    stage.duration_ticks > 0,
                    "crop {} contains a zero-duration stage",
                    crop.name
                );
            }
        }
        Self { crops }
    }

    /// Parses a crop registry from TOML text containing `[[crop]]` entries.
    ///
    /// # Errors
    ///
    /// Returns a [`toml::de::Error`] if `input` is not valid crop registry TOML.
    ///
    /// # Panics
    ///
    /// Panics if any parsed crop fails [`Self::new`] validation.
    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct CropTable {
            crop: Vec<CropDef>,
        }

        let parsed: CropTable = toml::from_str(input)?;
        Ok(Self::new(parsed.crop))
    }

    /// Returns the crop definition for `id`, or `None` if out of bounds.
    #[must_use]
    pub fn get(&self, id: CropId) -> Option<&CropDef> {
        self.crops.get(usize::from(id))
    }

    /// Returns the total number of registered crop species.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.crops.len()
    }

    /// Returns `true` if the registry contains no crop definitions.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.crops.is_empty()
    }

    /// Iterates `(CropId, &CropDef)` pairs in registry ID order.
    ///
    /// # Panics
    ///
    /// Panics when advancing the iterator if the registry contains more than `u16::MAX` crops.
    pub fn iter(&self) -> impl Iterator<Item = (CropId, &CropDef)> {
        self.crops.iter().enumerate().map(|(id, crop)| {
            (
                u16::try_from(id).expect("crop registry index overflowed CropId"),
                crop,
            )
        })
    }
}

impl CropDef {
    /// Returns the growth stage definition at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of bounds for `self.stages`.
    #[must_use]
    pub fn stage(&self, index: u8) -> &CropStageDef {
        self.stages
            .get(usize::from(index))
            .unwrap_or_else(|| panic!("crop {} missing stage {}", self.name, index))
    }
}

#[cfg(test)]
mod tests {
    use super::CropRegistry;

    #[test]
    fn loads_crop_registry_from_assets() {
        let crops = CropRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/crops.toml"
        )))
        .expect("parse crops.toml");
        assert!(crops.len() >= 15);
        assert_eq!(crops.get(0).expect("first crop").name, "wheat");
    }
}
