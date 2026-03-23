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
        for recipe in &recipes {
            assert!(!recipe.name.is_empty(), "recipe names must not be empty");
            assert!(
                recipe.duration_ticks > 0,
                "recipe {} must have positive duration",
                recipe.name
            );
            assert!(
                !recipe.outputs.is_empty(),
                "recipe {} must define at least one output",
                recipe.name
            );
        }
        Self { recipes }
    }

    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct RecipeTable {
            recipe: Vec<RecipeDef>,
        }

        let parsed: RecipeTable = toml::from_str(input)?;
        Ok(Self::new(parsed.recipe))
    }

    #[must_use]
    pub fn get(&self, id: RecipeId) -> Option<&RecipeDef> {
        self.recipes.get(usize::from(id))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.recipes.len()
    }

    #[must_use]
    pub fn first_for_machine_material(&self, machine_material: MaterialId) -> Option<RecipeId> {
        self.recipes
            .iter()
            .position(|recipe| recipe.machine_material == machine_material)
            .and_then(|index| u16::try_from(index).ok())
    }

    #[must_use]
    pub fn iter(&self) -> impl Iterator<Item = &RecipeDef> {
        self.recipes.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::RecipeRegistry;

    #[test]
    fn loads_recipe_registry_from_assets() {
        let recipes = RecipeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/recipes.toml"
        )))
        .expect("parse recipes.toml");
        assert_eq!(recipes.len(), 2);
        assert_eq!(recipes.get(0).expect("first recipe").name, "iron_ingot");
    }
}
