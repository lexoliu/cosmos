use serde::{Deserialize, Serialize};

use crate::voxel::MaterialId;

pub type RecipeId = u16;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeSlot {
    pub material: MaterialId,
    pub count: u16,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecipeDef {
    pub name: String,
    pub machine_material: MaterialId,
    pub inputs: Vec<RecipeSlot>,
    pub outputs: Vec<RecipeSlot>,
    pub duration_ticks: u32,
    pub energy_per_tick: f32,
    pub min_temperature: Option<u16>,
}

#[derive(Debug, Default, Clone)]
pub struct RecipeRegistry {
    recipes: Vec<RecipeDef>,
}

impl RecipeRegistry {
    #[must_use]
    pub fn new(recipes: Vec<RecipeDef>) -> Self {
        Self { recipes }
    }

    #[must_use]
    pub fn get(&self, id: RecipeId) -> Option<&RecipeDef> {
        self.recipes.get(usize::from(id))
    }

    #[must_use]
    pub fn iter(&self) -> impl Iterator<Item = &RecipeDef> {
        self.recipes.iter()
    }
}
