use serde::{Deserialize, Serialize};

use crate::text::GameStr;
use crate::voxel::MaterialId;

/// Registry index identifying a crafting or processing recipe.
pub type RecipeId = u16;

/// Material quantity required as input or produced as output in a recipe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeSlot {
    /// Material identifier for this slot.
    pub material: MaterialId,
    /// Unit count consumed or produced.
    pub count: u16,
}

/// Runtime crafting or machine-processing recipe definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecipeDef {
    /// Unique recipe identifier or localization key.
    pub name: GameStr,
    /// Machine block material required to execute this recipe.
    pub machine_material: MaterialId,
    /// Required input material slots.
    pub inputs: Vec<RecipeSlot>,
    /// Produced output material slots.
    pub outputs: Vec<RecipeSlot>,
    /// Processing duration in simulation ticks.
    pub duration_ticks: u32,
    /// Power draw per simulation tick in watts (`W`, i.e. `J/tick` scaled by tick rate).
    pub energy_per_tick: f32,
    /// Optional minimum operating temperature in kelvin (`K`).
    pub min_temperature: Option<u16>,
}

/// Loaded collection of crafting and machine recipes indexed by [`RecipeId`].
#[derive(Debug, Default, Clone)]
pub struct RecipeRegistry {
    recipes: Vec<RecipeDef>,
}

/// Compile-time static representation of a [`RecipeDef`] for generated asset tables.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticRecipeDef {
    /// Static recipe identifier.
    pub name: &'static str,
    /// Machine block material required to execute this recipe.
    pub machine_material: MaterialId,
    /// Static slice of required input slots.
    pub inputs: &'static [RecipeSlot],
    /// Static slice of produced output slots.
    pub outputs: &'static [RecipeSlot],
    /// Processing duration in simulation ticks.
    pub duration_ticks: u32,
    /// Energy consumed per tick.
    pub energy_per_tick: f32,
    /// Optional minimum operating temperature in kelvin (`K`).
    pub min_temperature: Option<u16>,
}

impl RecipeRegistry {
    /// Builds a [`RecipeRegistry`] from compile-time static recipe definitions.
    ///
    /// # Panics
    ///
    /// Panics if any recipe violates [`Self::new`] validation rules.
    #[must_use]
    pub fn from_static_recipes(recipes: &'static [StaticRecipeDef]) -> Self {
        Self::new(
            recipes
                .iter()
                .map(|recipe| RecipeDef {
                    name: GameStr::Borrowed(recipe.name),
                    machine_material: recipe.machine_material,
                    inputs: recipe.inputs.to_vec(),
                    outputs: recipe.outputs.to_vec(),
                    duration_ticks: recipe.duration_ticks,
                    energy_per_tick: recipe.energy_per_tick,
                    min_temperature: recipe.min_temperature,
                })
                .collect(),
        )
    }

    /// Validates and wraps a list of [`RecipeDef`] entries into a [`RecipeRegistry`].
    ///
    /// # Panics
    ///
    /// Panics if any recipe has an empty name, zero `duration_ticks`, or no outputs.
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

    /// Parses a recipe registry from TOML text containing `[[recipe]]` entries.
    ///
    /// # Errors
    ///
    /// Returns a [`toml::de::Error`] if `input` is not valid recipe registry TOML.
    ///
    /// # Panics
    ///
    /// Panics if any parsed recipe fails [`Self::new`] validation.
    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct RecipeTable {
            recipe: Vec<RecipeDef>,
        }

        let parsed: RecipeTable = toml::from_str(input)?;
        Ok(Self::new(parsed.recipe))
    }

    /// Returns the recipe definition for `id`, or `None` if out of bounds.
    #[must_use]
    pub fn get(&self, id: RecipeId) -> Option<&RecipeDef> {
        self.recipes.get(usize::from(id))
    }

    /// Returns the total number of registered recipes.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.recipes.len()
    }

    /// Whether the registry loaded no entries. A registry that parsed but came
    /// back empty means a truncated or misnamed asset, which callers check for
    /// rather than discovering later as a lookup failure.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.recipes.is_empty()
    }

    /// Returns the first [`RecipeId`] executable by `machine_material`, if any.
    #[must_use]
    pub fn first_for_machine_material(&self, machine_material: MaterialId) -> Option<RecipeId> {
        self.recipes
            .iter()
            .position(|recipe| recipe.machine_material == machine_material)
            .and_then(|index| u16::try_from(index).ok())
    }

    /// Iterates `(RecipeId, &RecipeDef)` pairs matching `machine_material`.
    ///
    /// # Panics
    ///
    /// Panics when advancing the iterator if the registry contains more than `u16::MAX` recipes.
    pub fn for_machine_material(
        &self,
        machine_material: MaterialId,
    ) -> impl Iterator<Item = (RecipeId, &RecipeDef)> {
        self.recipes
            .iter()
            .enumerate()
            .filter_map(move |(index, recipe)| {
                (recipe.machine_material == machine_material).then_some((
                    u16::try_from(index).expect("recipe registry index must fit within RecipeId"),
                    recipe,
                ))
            })
    }

    /// Iterates all registered [`RecipeDef`] entries in ID order.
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
        assert!(recipes.len() >= 11);
        assert_eq!(
            recipes.get(0).expect("first recipe").name.as_ref(),
            "iron_ingot"
        );
    }
}
