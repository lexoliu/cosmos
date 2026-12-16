use serde::{Deserialize, Serialize};

use crate::item::{Inventory, ItemId, ItemKind, ItemRegistry, ItemStack};
use crate::text::GameStr;
use crate::voxel::MaterialId;

/// Registry index identifying a crafting or processing recipe.
pub type RecipeId = u16;

/// `machine_material` value indicating a recipe can be hand-crafted directly in player inventory.
pub const HAND_CRAFT_MACHINE_MATERIAL: MaterialId = 0;

/// Material or item quantity required as input or produced as output in a recipe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeSlot {
    /// Material identifier for this slot (`0` when referencing a non-block item by [`Self::item`]).
    #[serde(default)]
    pub material: MaterialId,
    /// Optional item registry name for item-specific or non-block slots (e.g. `"stone_pickaxe"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item: Option<GameStr>,
    /// Unit count consumed or produced.
    pub count: u16,
}

impl RecipeSlot {
    /// Creates a material-backed recipe slot.
    #[must_use]
    pub const fn from_material(material: MaterialId, count: u16) -> Self {
        Self {
            material,
            item: None,
            count,
        }
    }

    /// Creates an item-name-backed recipe slot (for tools, chips, suits, or specific items).
    #[must_use]
    pub fn from_item(item: impl Into<GameStr>, count: u16) -> Self {
        Self {
            material: 0,
            item: Some(item.into()),
            count,
        }
    }

    /// Resolves this slot to a concrete [`ItemId`] in `items`.
    #[must_use]
    pub fn resolve_item_id(&self, items: &ItemRegistry) -> Option<ItemId> {
        self.item.as_deref().map_or_else(
            || (self.material != 0).then(|| items.item_for_material(self.material))?,
            |name| items.get_by_name(name).map(|(id, _)| id),
        )
    }

    /// Returns `true` if `item_id` satisfies this slot's material or item requirement.
    #[must_use]
    pub fn matches_item(&self, item_id: ItemId, items: &ItemRegistry) -> bool {
        self.item.as_deref().map_or_else(
            || self.material != 0 && items.material_of(item_id) == Some(self.material),
            |name| items.name_of(item_id) == Some(name),
        )
    }

    /// Counts how many matching units are present in `inventory`.
    #[must_use]
    pub fn count_in_inventory(&self, inventory: &Inventory, items: &ItemRegistry) -> u16 {
        self.item.as_deref().map_or_else(
            || {
                if self.material != 0 {
                    inventory.count_material(items, self.material)
                } else {
                    0
                }
            },
            |name| {
                items
                    .get_by_name(name)
                    .map_or(0, |(id, _)| inventory.count_item(id))
            },
        )
    }
}

/// Compile-time static representation of a [`RecipeSlot`] for generated asset tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticRecipeSlot {
    /// Material identifier for this slot (`0` when [`Self::item`] is set).
    pub material: MaterialId,
    /// Optional static item name.
    pub item: Option<&'static str>,
    /// Unit count consumed or produced.
    pub count: u16,
}

/// Runtime crafting or machine-processing recipe definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecipeDef {
    /// Unique recipe identifier or localization key.
    pub name: GameStr,
    /// Machine block material required to execute this recipe (`0` = hand-craftable in inventory).
    pub machine_material: MaterialId,
    /// Required input material or item slots.
    pub inputs: Vec<RecipeSlot>,
    /// Produced output material or item slots.
    pub outputs: Vec<RecipeSlot>,
    /// Processing duration in simulation ticks.
    pub duration_ticks: u32,
    /// Power draw per simulation tick in watts (`W`, i.e. `J/tick` scaled by tick rate).
    pub energy_per_tick: f32,
    /// Optional minimum operating temperature in kelvin (`K`).
    pub min_temperature: Option<u16>,
}

impl RecipeDef {
    /// Returns `true` if this recipe can be hand-crafted directly in player inventory.
    #[must_use]
    pub const fn is_hand_craftable(&self) -> bool {
        self.machine_material == HAND_CRAFT_MACHINE_MATERIAL
    }

    /// Returns `true` if `inventory` contains all inputs and can fit all produced outputs.
    #[must_use]
    pub fn can_craft_from_inventory(&self, inventory: &Inventory, items: &ItemRegistry) -> bool {
        let mut staged = inventory.clone();
        self.craft_in_inventory(&mut staged, items)
    }

    /// Atomically consumes all inputs from `inventory` and inserts all produced outputs.
    ///
    /// Returns `true` if the craft succeeded, or `false` (leaving `inventory` unchanged) if
    /// required inputs are missing or output slots cannot fit.
    pub fn craft_in_inventory(&self, inventory: &mut Inventory, items: &ItemRegistry) -> bool {
        let mut staged = inventory.clone();

        for input in &self.inputs {
            let extracted = if let Some(name) = input.item.as_deref() {
                let Some((item_id, _)) = items.get_by_name(name) else {
                    return false;
                };
                staged.extract_item(item_id, input.count)
            } else if input.material != 0 {
                staged.extract_material(items, input.material, input.count)
            } else {
                return false;
            };
            if extracted < input.count {
                return false;
            }
        }

        for output in &self.outputs {
            let Some(item_id) = output.resolve_item_id(items) else {
                return false;
            };
            let def = &items[item_id];
            let durability = def.default_durability();
            if matches!(def.kind, ItemKind::Tool { .. } | ItemKind::Equipment { .. }) {
                for _ in 0..output.count {
                    if staged
                        .insert_stack(
                            items,
                            ItemStack {
                                item: item_id,
                                count: 1,
                                durability,
                            },
                        )
                        .is_some()
                    {
                        return false;
                    }
                }
            } else if staged
                .insert_stack(
                    items,
                    ItemStack {
                        item: item_id,
                        count: output.count,
                        durability,
                    },
                )
                .is_some()
            {
                return false;
            }
        }

        *inventory = staged;
        true
    }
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
    /// Machine block material required to execute this recipe (`0` = hand-craftable).
    pub machine_material: MaterialId,
    /// Static slice of required input slots.
    pub inputs: &'static [StaticRecipeSlot],
    /// Static slice of produced output slots.
    pub outputs: &'static [StaticRecipeSlot],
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
                    inputs: recipe
                        .inputs
                        .iter()
                        .map(|slot| RecipeSlot {
                            material: slot.material,
                            item: slot.item.map(GameStr::Borrowed),
                            count: slot.count,
                        })
                        .collect(),
                    outputs: recipe
                        .outputs
                        .iter()
                        .map(|slot| RecipeSlot {
                            material: slot.material,
                            item: slot.item.map(GameStr::Borrowed),
                            count: slot.count,
                        })
                        .collect(),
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
    /// Panics if any recipe has an empty name, zero `duration_ticks`, no outputs, or
    /// any slot with zero count or missing material/item target.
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
            for slot in recipe.inputs.iter().chain(recipe.outputs.iter()) {
                assert!(
                    slot.count > 0,
                    "recipe {} slots must have positive count",
                    recipe.name
                );
                assert!(
                    slot.material != 0 || slot.item.as_deref().is_some_and(|name| !name.is_empty()),
                    "recipe {} slot must specify material or non-empty item",
                    recipe.name
                );
            }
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

    /// Looks up a recipe ID and definition by unique `name`.
    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<(RecipeId, &RecipeDef)> {
        self.recipes
            .iter()
            .enumerate()
            .find(|(_, recipe)| recipe.name.as_ref() == name)
            .and_then(|(index, recipe)| Some((u16::try_from(index).ok()?, recipe)))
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

    /// Iterates `(RecipeId, &RecipeDef)` pairs executable directly by hand (`machine_material == 0`).
    ///
    /// # Panics
    ///
    /// Panics when advancing the iterator if the registry contains more than `u16::MAX` recipes.
    pub fn hand_craftable(&self) -> impl Iterator<Item = (RecipeId, &RecipeDef)> {
        self.for_machine_material(HAND_CRAFT_MACHINE_MATERIAL)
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
    use crate::item::{Inventory, ItemRegistry, ItemStack};

    use super::{HAND_CRAFT_MACHINE_MATERIAL, RecipeDef, RecipeRegistry, RecipeSlot};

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

    #[test]
    fn inventory_crafting_supports_material_and_item_slots() {
        let items = ItemRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/items.toml"
        )))
        .expect("parse items.toml");
        let (wood_id, _) = items.get_by_name("wood_block").expect("wood_block");
        let (stone_id, _) = items.get_by_name("stone_block").expect("stone_block");
        let (pickaxe_id, pickaxe_def) = items.get_by_name("stone_pickaxe").expect("stone_pickaxe");

        let recipe = RecipeDef {
            name: "craft_stone_pickaxe".into(),
            machine_material: HAND_CRAFT_MACHINE_MATERIAL,
            inputs: vec![
                RecipeSlot::from_material(6, 2),
                RecipeSlot::from_material(2, 3),
            ],
            outputs: vec![RecipeSlot::from_item("stone_pickaxe", 1)],
            duration_ticks: 20,
            energy_per_tick: 0.0,
            min_temperature: None,
        };

        let mut inv = Inventory::default_player();
        assert!(!recipe.can_craft_from_inventory(&inv, &items));

        assert!(
            inv.insert_stack(
                &items,
                ItemStack {
                    item: wood_id,
                    count: 2,
                    durability: None,
                },
            )
            .is_none()
        );
        assert!(
            inv.insert_stack(
                &items,
                ItemStack {
                    item: stone_id,
                    count: 3,
                    durability: None,
                },
            )
            .is_none()
        );
        assert!(recipe.can_craft_from_inventory(&inv, &items));
        assert!(recipe.craft_in_inventory(&mut inv, &items));
        assert_eq!(inv.count_item(wood_id), 0);
        assert_eq!(inv.count_item(stone_id), 0);
        assert_eq!(inv.count_item(pickaxe_id), 1);
        let crafted = inv
            .slots()
            .iter()
            .filter_map(|s| s.stack)
            .find(|s| s.item == pickaxe_id)
            .expect("crafted pickaxe present");
        assert_eq!(crafted.durability, pickaxe_def.default_durability());
    }
}
