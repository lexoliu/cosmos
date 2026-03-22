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

impl CropRegistry {
    #[must_use]
    pub fn new(crops: Vec<CropDef>) -> Self {
        Self { crops }
    }

    #[must_use]
    pub fn get(&self, id: CropId) -> Option<&CropDef> {
        self.crops.get(usize::from(id))
    }
}
