use serde::{Deserialize, Serialize};

pub type CropId = u16;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CropStageDef {
    pub duration_ticks: u32,
    pub model_material: crate::voxel::MaterialId,
    pub min_light: f32,
    pub min_temperature: u16,
    pub max_temperature: u16,
    pub water_per_tick: f32,
    pub nutrient_per_tick: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CropDef {
    pub name: String,
    pub stages: Vec<CropStageDef>,
    pub yield_material: crate::voxel::MaterialId,
    pub yield_count: u8,
    pub seed_material: crate::voxel::MaterialId,
    pub can_ratoon: bool,
}

#[derive(Debug, Default, Clone)]
pub struct CropRegistry {
    crops: Vec<CropDef>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StaticCropStageDef {
    pub duration_ticks: u32,
    pub model_material: crate::voxel::MaterialId,
    pub min_light: f32,
    pub min_temperature: u16,
    pub max_temperature: u16,
    pub water_per_tick: f32,
    pub nutrient_per_tick: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StaticCropDef {
    pub name: &'static str,
    pub stages: &'static [StaticCropStageDef],
    pub yield_material: crate::voxel::MaterialId,
    pub yield_count: u8,
    pub seed_material: crate::voxel::MaterialId,
    pub can_ratoon: bool,
}

impl CropRegistry {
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

    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct CropTable {
            crop: Vec<CropDef>,
        }

        let parsed: CropTable = toml::from_str(input)?;
        Ok(Self::new(parsed.crop))
    }

    #[must_use]
    pub fn get(&self, id: CropId) -> Option<&CropDef> {
        self.crops.get(usize::from(id))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.crops.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.crops.is_empty()
    }

    #[must_use]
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
        assert_eq!(crops.len(), 1);
        assert_eq!(crops.get(0).expect("first crop").name, "wheat");
    }
}
