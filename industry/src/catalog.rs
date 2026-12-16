//! Machine, recipe, and crop asset catalog definitions and fail-fast cross-reference validators.

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use cosmos_core::crop::CropRegistry;
use cosmos_core::item::ItemRegistry;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::recipe::{HAND_CRAFT_MACHINE_MATERIAL, RecipeRegistry};
use cosmos_core::text::GameStr;
use cosmos_core::voxel::MaterialId;

/// Typed error returned when industry TOML definitions fail validation.
#[derive(Debug, Error)]
pub enum IndustryAssetError {
    /// Failed to deserialize TOML input.
    #[error("failed to parse industry TOML: {0}")]
    TomlParse(#[from] toml::de::Error),
    /// A machine definition has an empty name key.
    #[error("machine at index {index} has an empty name")]
    EmptyMachineName {
        /// Zero-based index of the offending machine entry.
        index: usize,
    },
    /// Two machines share the same localization key.
    #[error("duplicate machine name `{name}`")]
    DuplicateMachineName {
        /// Duplicated machine name key.
        name: String,
    },
    /// Two machines share the same backing voxel `MaterialId`.
    #[error("duplicate machine material {material} shared by `{first}` and `{second}`")]
    DuplicateMachineMaterial {
        /// Colliding material ID.
        material: MaterialId,
        /// First registered machine name.
        first: String,
        /// Second colliding machine name.
        second: String,
    },
    /// A machine defines zero input buffer slots.
    #[error("machine `{name}` must define at least one input slot")]
    ZeroInputSlots {
        /// Offending machine name key.
        name: String,
    },
    /// A machine defines zero output buffer slots.
    #[error("machine `{name}` must define at least one output slot")]
    ZeroOutputSlots {
        /// Offending machine name key.
        name: String,
    },
    /// A machine specifies negative or non-finite base power.
    #[error("machine `{name}` has invalid base_power_watts {watts}")]
    InvalidPowerWatts {
        /// Offending machine name key.
        name: String,
        /// Invalid power value in watts.
        watts: f32,
    },
    /// An entry references a material ID absent from `MaterialRegistry`.
    #[error("{registry} entry `{entry}` references unknown material {material}")]
    UnknownMaterial {
        /// Registry kind (`machine`, `recipe`, or `crop`).
        registry: &'static str,
        /// Offending entry name key.
        entry: String,
        /// Unknown `MaterialId`.
        material: MaterialId,
    },
    /// A recipe references a `machine_material` with no matching machine or material.
    #[error("recipe `{recipe}` references unknown machine material {material}")]
    UnknownMachineMaterial {
        /// Offending recipe name key.
        recipe: String,
        /// Unknown machine `MaterialId`.
        material: MaterialId,
    },
    /// A recipe definition has an empty name key.
    #[error("recipe at index {index} has an empty name")]
    EmptyRecipeName {
        /// Zero-based index of the offending recipe entry.
        index: usize,
    },
    /// A recipe or crop stage specifies zero duration ticks.
    #[error("{registry} entry `{entry}` must have positive duration_ticks")]
    ZeroDuration {
        /// Registry kind (`recipe` or `crop`).
        registry: &'static str,
        /// Offending entry name key.
        entry: String,
    },
    /// A recipe specifies no output slots.
    #[error("recipe `{recipe}` must define at least one output")]
    EmptyRecipeOutputs {
        /// Offending recipe name key.
        recipe: String,
    },
    /// A recipe specifies negative or non-finite energy per tick.
    #[error("recipe `{recipe}` has invalid energy_per_tick {energy}")]
    InvalidRecipeEnergy {
        /// Offending recipe name key.
        recipe: String,
        /// Invalid energy rate.
        energy: f32,
    },
    /// A crop definition has an empty name key.
    #[error("crop at index {index} has an empty name")]
    EmptyCropName {
        /// Zero-based index of the offending crop entry.
        index: usize,
    },
    /// A crop defines zero growth stages.
    #[error("crop `{crop}` must define at least one stage")]
    EmptyCropStages {
        /// Offending crop name key.
        crop: String,
    },
    /// A crop defines zero harvest yield count.
    #[error("crop `{crop}` must produce a positive yield_count")]
    ZeroCropYield {
        /// Offending crop name key.
        crop: String,
    },
    /// A crop stage specifies an out-of-range `min_light` outside `[0, 1]`.
    #[error("crop `{crop}` stage {stage} has invalid min_light {min_light}")]
    InvalidCropLight {
        /// Offending crop name key.
        crop: String,
        /// Zero-based stage index.
        stage: usize,
        /// Invalid light value.
        min_light: f32,
    },
    /// A crop stage defines `min_temperature > max_temperature`.
    #[error(
        "crop `{crop}` stage {stage} has invalid temperature range [{min_temperature}, {max_temperature}]"
    )]
    InvalidCropTemperatureRange {
        /// Offending crop name key.
        crop: String,
        /// Zero-based stage index.
        stage: usize,
        /// Lower temperature bound in Kelvin.
        min_temperature: u16,
        /// Upper temperature bound in Kelvin.
        max_temperature: u16,
    },
    /// A crop stage specifies negative or non-finite water/nutrient consumption.
    #[error("crop `{crop}` stage {stage} has invalid {field} {value}")]
    InvalidCropConsumption {
        /// Offending crop name key.
        crop: String,
        /// Zero-based stage index.
        stage: usize,
        /// Field name.
        field: &'static str,
        /// Invalid consumption value.
        value: f32,
    },
    /// Two crops share the same localization key.
    #[error("duplicate crop name `{name}`")]
    DuplicateCropName {
        /// Duplicated crop name key.
        name: String,
    },
    /// Two recipes share the same localization key.
    #[error("duplicate recipe name `{name}`")]
    DuplicateRecipeName {
        /// Duplicated recipe name key.
        name: String,
    },
    /// A recipe slot references an item name absent from `ItemRegistry`.
    #[error("{registry} entry `{entry}` references unknown item `{item}`")]
    UnknownItem {
        /// Registry kind (`recipe`).
        registry: &'static str,
        /// Offending entry name key.
        entry: String,
        /// Unknown item name.
        item: String,
    },
    /// A recipe slot specifies a material with no matching item definition in `ItemRegistry`.
    #[error("recipe `{recipe}` slot material {material} has no matching item in ItemRegistry")]
    MissingItemForMaterial {
        /// Offending recipe name key.
        recipe: String,
        /// Material ID missing an item entry.
        material: MaterialId,
    },
    /// A recipe slot specifies both a material and an item that disagree.
    #[error(
        "recipe `{recipe}` slot specifies both material {material} and item `{item}` which do not match"
    )]
    SlotMaterialItemMismatch {
        /// Offending recipe name key.
        recipe: String,
        /// Specified material ID.
        material: MaterialId,
        /// Specified item name.
        item: String,
    },
    /// A recipe slot specifies neither a material nor an item name, or has zero count.
    #[error("recipe `{recipe}` contains an empty or zero-count slot")]
    InvalidRecipeSlot {
        /// Offending recipe name key.
        recipe: String,
    },
}

/// Static definition of a crafting/processing machine loaded from `machines.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MachineDef {
    /// Localization key / identifier for this machine.
    pub name: GameStr,
    /// Backing voxel `MaterialId`.
    pub material: MaterialId,
    /// Maximum input buffer slots.
    pub max_input_slots: u8,
    /// Maximum output buffer slots.
    pub max_output_slots: u8,
    /// Base electrical demand in watts (`0.0` for non-electric machines).
    pub base_power_watts: f32,
}

/// Registry of all configured machine definitions.
#[derive(Debug, Default, Clone)]
pub struct MachineRegistry {
    machines: Vec<MachineDef>,
}

/// Compile-time static machine definition emitted by `cosmos-asset-macros`.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticMachineDef {
    /// Localization key / identifier for this machine.
    pub name: &'static str,
    /// Backing voxel `MaterialId`.
    pub material: MaterialId,
    /// Maximum input buffer slots.
    pub max_input_slots: u8,
    /// Maximum output buffer slots.
    pub max_output_slots: u8,
    /// Base electrical demand in watts.
    pub base_power_watts: f32,
}

impl MachineRegistry {
    /// Builds a [`MachineRegistry`] from compile-time static machine entries.
    #[must_use]
    pub fn from_static_machines(machines: &'static [StaticMachineDef]) -> Self {
        Self::new(
            machines
                .iter()
                .map(|machine| MachineDef {
                    name: GameStr::Borrowed(machine.name),
                    material: machine.material,
                    max_input_slots: machine.max_input_slots,
                    max_output_slots: machine.max_output_slots,
                    base_power_watts: machine.base_power_watts,
                })
                .collect(),
        )
    }

    /// Constructs a validated [`MachineRegistry`].
    ///
    /// # Panics
    ///
    /// Panics if any machine definition violates [`Self::try_new`] invariants.
    #[must_use]
    pub fn new(machines: Vec<MachineDef>) -> Self {
        Self::try_new(machines).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Fallibly constructs a [`MachineRegistry`], checking names, slot counts, and power bounds.
    ///
    /// # Errors
    ///
    /// Returns [`IndustryAssetError`] if any machine name is empty/duplicated, slots are zero, or
    /// `base_power_watts` is negative/non-finite.
    pub fn try_new(machines: Vec<MachineDef>) -> Result<Self, IndustryAssetError> {
        let mut seen = FxHashSet::default();
        let mut seen_materials = FxHashMap::<MaterialId, String>::default();
        for (index, machine) in machines.iter().enumerate() {
            if machine.name.is_empty() {
                return Err(IndustryAssetError::EmptyMachineName { index });
            }
            if !seen.insert(machine.name.as_ref().to_owned()) {
                return Err(IndustryAssetError::DuplicateMachineName {
                    name: machine.name.to_string(),
                });
            }
            if let Some(first) = seen_materials.insert(machine.material, machine.name.to_string()) {
                return Err(IndustryAssetError::DuplicateMachineMaterial {
                    material: machine.material,
                    first,
                    second: machine.name.to_string(),
                });
            }
            if machine.max_input_slots == 0 {
                return Err(IndustryAssetError::ZeroInputSlots {
                    name: machine.name.to_string(),
                });
            }
            if machine.max_output_slots == 0 {
                return Err(IndustryAssetError::ZeroOutputSlots {
                    name: machine.name.to_string(),
                });
            }
            if !machine.base_power_watts.is_finite() || machine.base_power_watts < 0.0 {
                return Err(IndustryAssetError::InvalidPowerWatts {
                    name: machine.name.to_string(),
                    watts: machine.base_power_watts,
                });
            }
        }
        Ok(Self { machines })
    }

    /// Parses a [`MachineRegistry`] from a TOML string.
    ///
    /// # Errors
    ///
    /// Returns [`toml::de::Error`] if TOML parsing fails.
    ///
    /// # Panics
    ///
    /// Panics if any parsed machine violates [`Self::try_new`] invariants.
    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct MachineTable {
            machine: Vec<MachineDef>,
        }

        let parsed: MachineTable = toml::from_str(input)?;
        Ok(Self::new(parsed.machine))
    }

    /// Parses and cross-validates a [`MachineRegistry`] against `materials`.
    ///
    /// # Errors
    ///
    /// Returns [`IndustryAssetError`] on parse failure, invalid bounds, or unknown material IDs.
    pub fn from_toml_validated(
        input: &str,
        materials: &MaterialRegistry,
    ) -> Result<Self, IndustryAssetError> {
        #[derive(Deserialize)]
        struct MachineTable {
            machine: Vec<MachineDef>,
        }

        let parsed: MachineTable = toml::from_str(input)?;
        let registry = Self::try_new(parsed.machine)?;
        registry.validate(materials)?;
        Ok(registry)
    }

    /// Validates all machine material cross-references against `materials`.
    ///
    /// # Errors
    ///
    /// Returns [`IndustryAssetError::UnknownMaterial`] if any machine references vacuum or an
    /// undefined `MaterialId`.
    pub fn validate(&self, materials: &MaterialRegistry) -> Result<(), IndustryAssetError> {
        for machine in &self.machines {
            if machine.material == 0 || materials.get(machine.material).is_none() {
                return Err(IndustryAssetError::UnknownMaterial {
                    registry: "machine",
                    entry: machine.name.to_string(),
                    material: machine.material,
                });
            }
        }
        Ok(())
    }

    /// Returns the machine definition at `index`.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&MachineDef> {
        self.machines.get(index)
    }

    /// Returns the number of registered machines.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.machines.len()
    }

    /// Whether the registry is empty. An empty registry means nothing was
    /// loaded, which callers check for rather than meeting it later as a
    /// lookup failure.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.machines.is_empty()
    }

    /// Returns the first machine definition matching `material`.
    #[must_use]
    pub fn get_by_material(&self, material: MaterialId) -> Option<&MachineDef> {
        self.machines
            .iter()
            .find(|machine| machine.material == material)
    }

    /// Returns the machine definition matching localization key `name`.
    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<&MachineDef> {
        self.machines
            .iter()
            .find(|machine| machine.name.as_ref() == name)
    }

    /// Iterates over all machine definitions in registration order.
    pub fn iter(&self) -> impl Iterator<Item = &MachineDef> {
        self.machines.iter()
    }
}

/// Validates recipe names, bounds, machine materials, and slot material cross-references.
///
/// `machine_material == 0` ([`HAND_CRAFT_MACHINE_MATERIAL`]) is permitted for hand-craftable recipes.
///
/// # Errors
///
/// Returns [`IndustryAssetError`] on any invalid field or missing cross-reference.
pub fn validate_recipes(
    recipes: &RecipeRegistry,
    materials: &MaterialRegistry,
    machines: &MachineRegistry,
) -> Result<(), IndustryAssetError> {
    validate_recipes_inner(recipes, materials, machines, None)
}

/// Validates recipes against materials, machines, AND item definitions (checking both
/// material-backed and item-name-backed slots fail-fast).
///
/// # Errors
///
/// Returns [`IndustryAssetError`] on any invalid field, unknown material, unknown item, or mismatch.
pub fn validate_recipes_with_items(
    recipes: &RecipeRegistry,
    materials: &MaterialRegistry,
    machines: &MachineRegistry,
    items: &ItemRegistry,
) -> Result<(), IndustryAssetError> {
    validate_recipes_inner(recipes, materials, machines, Some(items))
}

fn validate_recipes_inner(
    recipes: &RecipeRegistry,
    materials: &MaterialRegistry,
    machines: &MachineRegistry,
    items: Option<&ItemRegistry>,
) -> Result<(), IndustryAssetError> {
    let mut seen = FxHashSet::default();
    for (index, recipe) in recipes.iter().enumerate() {
        if recipe.name.is_empty() {
            return Err(IndustryAssetError::EmptyRecipeName { index });
        }
        if !seen.insert(recipe.name.as_ref().to_owned()) {
            return Err(IndustryAssetError::DuplicateRecipeName {
                name: recipe.name.to_string(),
            });
        }
        if recipe.duration_ticks == 0 {
            return Err(IndustryAssetError::ZeroDuration {
                registry: "recipe",
                entry: recipe.name.to_string(),
            });
        }
        if recipe.outputs.is_empty() {
            return Err(IndustryAssetError::EmptyRecipeOutputs {
                recipe: recipe.name.to_string(),
            });
        }
        if !recipe.energy_per_tick.is_finite() || recipe.energy_per_tick < 0.0 {
            return Err(IndustryAssetError::InvalidRecipeEnergy {
                recipe: recipe.name.to_string(),
                energy: recipe.energy_per_tick,
            });
        }
        if recipe.machine_material != HAND_CRAFT_MACHINE_MATERIAL
            && (materials.get(recipe.machine_material).is_none()
                || machines.get_by_material(recipe.machine_material).is_none())
        {
            return Err(IndustryAssetError::UnknownMachineMaterial {
                recipe: recipe.name.to_string(),
                material: recipe.machine_material,
            });
        }
        for slot in recipe.inputs.iter().chain(recipe.outputs.iter()) {
            if slot.count == 0
                || (slot.material == 0 && slot.item.as_deref().is_none_or(str::is_empty))
            {
                return Err(IndustryAssetError::InvalidRecipeSlot {
                    recipe: recipe.name.to_string(),
                });
            }
            if slot.material != 0 && materials.get(slot.material).is_none() {
                return Err(IndustryAssetError::UnknownMaterial {
                    registry: "recipe",
                    entry: recipe.name.to_string(),
                    material: slot.material,
                });
            }
            if let Some(items) = items {
                if let Some(item_name) = slot.item.as_deref() {
                    let Some((_, def)) = items.get_by_name(item_name) else {
                        return Err(IndustryAssetError::UnknownItem {
                            registry: "recipe",
                            entry: recipe.name.to_string(),
                            item: item_name.to_owned(),
                        });
                    };
                    if slot.material != 0 && def.material != Some(slot.material) {
                        return Err(IndustryAssetError::SlotMaterialItemMismatch {
                            recipe: recipe.name.to_string(),
                            material: slot.material,
                            item: item_name.to_owned(),
                        });
                    }
                } else if items.item_for_material(slot.material).is_none() {
                    return Err(IndustryAssetError::MissingItemForMaterial {
                        recipe: recipe.name.to_string(),
                        material: slot.material,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Validates crop names, growth stage physical bounds, and material cross-references.
///
/// # Errors
///
/// Returns [`IndustryAssetError`] on any invalid field or missing cross-reference.
pub fn validate_crops(
    crops: &CropRegistry,
    materials: &MaterialRegistry,
) -> Result<(), IndustryAssetError> {
    let mut seen = FxHashSet::default();
    for (index, (_, crop)) in crops.iter().enumerate() {
        if crop.name.is_empty() {
            return Err(IndustryAssetError::EmptyCropName { index });
        }
        if !seen.insert(crop.name.clone()) {
            return Err(IndustryAssetError::DuplicateCropName {
                name: crop.name.clone(),
            });
        }
        if crop.stages.is_empty() {
            return Err(IndustryAssetError::EmptyCropStages {
                crop: crop.name.clone(),
            });
        }
        if crop.yield_count == 0 {
            return Err(IndustryAssetError::ZeroCropYield {
                crop: crop.name.clone(),
            });
        }
        for (material, ok) in [
            (
                crop.yield_material,
                crop.yield_material != 0 && materials.get(crop.yield_material).is_some(),
            ),
            (
                crop.seed_material,
                crop.seed_material != 0 && materials.get(crop.seed_material).is_some(),
            ),
        ] {
            if !ok {
                return Err(IndustryAssetError::UnknownMaterial {
                    registry: "crop",
                    entry: crop.name.clone(),
                    material,
                });
            }
        }
        for (stage_index, stage) in crop.stages.iter().enumerate() {
            validate_crop_stage(crop, stage_index, stage, materials)?;
        }
    }
    Ok(())
}

fn validate_crop_stage(
    crop: &cosmos_core::crop::CropDef,
    stage_index: usize,
    stage: &cosmos_core::crop::CropStageDef,
    materials: &MaterialRegistry,
) -> Result<(), IndustryAssetError> {
    if stage.duration_ticks == 0 {
        return Err(IndustryAssetError::ZeroDuration {
            registry: "crop",
            entry: crop.name.clone(),
        });
    }
    if stage.model_material == 0 || materials.get(stage.model_material).is_none() {
        return Err(IndustryAssetError::UnknownMaterial {
            registry: "crop",
            entry: crop.name.clone(),
            material: stage.model_material,
        });
    }
    if !stage.min_light.is_finite() || !(0.0..=1.0).contains(&stage.min_light) {
        return Err(IndustryAssetError::InvalidCropLight {
            crop: crop.name.clone(),
            stage: stage_index,
            min_light: stage.min_light,
        });
    }
    if stage.min_temperature > stage.max_temperature {
        return Err(IndustryAssetError::InvalidCropTemperatureRange {
            crop: crop.name.clone(),
            stage: stage_index,
            min_temperature: stage.min_temperature,
            max_temperature: stage.max_temperature,
        });
    }
    if !stage.water_per_tick.is_finite() || stage.water_per_tick < 0.0 {
        return Err(IndustryAssetError::InvalidCropConsumption {
            crop: crop.name.clone(),
            stage: stage_index,
            field: "water_per_tick",
            value: stage.water_per_tick,
        });
    }
    if !stage.nutrient_per_tick.is_finite() || stage.nutrient_per_tick < 0.0 {
        return Err(IndustryAssetError::InvalidCropConsumption {
            crop: crop.name.clone(),
            stage: stage_index,
            field: "nutrient_per_tick",
            value: stage.nutrient_per_tick,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashSet;

    use cosmos_core::crop::CropRegistry;
    use cosmos_core::item::{ItemId, ItemRegistry};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::recipe::{HAND_CRAFT_MACHINE_MATERIAL, RecipeRegistry};
    use cosmos_core::voxel::MaterialId;

    use super::{
        IndustryAssetError, MachineRegistry, validate_crops, validate_recipes,
        validate_recipes_with_items,
    };

    fn materials() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials.toml")
    }

    fn items() -> ItemRegistry {
        ItemRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/items.toml"
        )))
        .expect("parse items.toml")
    }

    #[test]
    fn loads_machine_ladder_and_validates_all_industry_assets() {
        let materials = materials();
        let items = items();
        let machines = MachineRegistry::from_toml_validated(
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/machines.toml"
            )),
            &materials,
        )
        .expect("validate machines.toml");
        assert!(machines.len() >= 12);
        assert_eq!(
            machines.get(0).expect("first machine").name.as_ref(),
            "furnace"
        );
        let mut unique_materials = FxHashSet::default();
        for machine in machines.iter() {
            assert!(
                unique_materials.insert(machine.material),
                "machine {} collides on material {}",
                machine.name,
                machine.material
            );
        }
        for expected in [
            "workbench",
            "stone_mill",
            "furnace",
            "casting_table",
            "steam_engine",
            "crusher",
            "press",
            "chemical_reactor",
            "assembler",
            "printer_3d",
        ] {
            assert!(
                machines.get_by_name(expected).is_some(),
                "missing ladder machine {expected}"
            );
        }

        let recipes = RecipeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/recipes.toml"
        )))
        .expect("parse recipes.toml");
        validate_recipes(&recipes, &materials, &machines).expect("validate recipes.toml");
        validate_recipes_with_items(&recipes, &materials, &machines, &items)
            .expect("validate recipes.toml against items.toml");
        assert!(recipes.len() >= 40);

        let crops = CropRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/crops.toml"
        )))
        .expect("parse crops.toml");
        validate_crops(&crops, &materials).expect("validate crops.toml");
        assert!(crops.len() >= 15);
    }

    #[test]
    fn fails_fast_on_unknown_machine_material() {
        let materials = materials();
        let bad_toml = r#"
[[machine]]
name = "mystery_machine"
material = 9999
max_input_slots = 1
max_output_slots = 1
base_power_watts = 10.0
"#;
        let err = MachineRegistry::from_toml_validated(bad_toml, &materials)
            .expect_err("unknown material must fail validation");
        assert!(matches!(
            err,
            IndustryAssetError::UnknownMaterial {
                registry: "machine",
                material: 9999,
                ..
            }
        ));
    }

    #[test]
    fn fails_fast_on_duplicate_machine_material() {
        let materials = materials();
        let bad_toml = r#"
[[machine]]
name = "machine_a"
material = 7
max_input_slots = 1
max_output_slots = 1
base_power_watts = 0.0

[[machine]]
name = "machine_b"
material = 7
max_input_slots = 1
max_output_slots = 1
base_power_watts = 0.0
"#;
        let err = MachineRegistry::from_toml_validated(bad_toml, &materials)
            .expect_err("colliding machine materials must fail validation");
        assert!(matches!(
            err,
            IndustryAssetError::DuplicateMachineMaterial { material: 7, .. }
        ));
    }

    #[test]
    fn fails_fast_on_unknown_recipe_item() {
        let materials = materials();
        let items = items();
        let machines = MachineRegistry::from_toml_validated(
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/machines.toml"
            )),
            &materials,
        )
        .expect("validate machines.toml");
        let bad_recipes = RecipeRegistry::from_toml_str(
            r#"
[[recipe]]
name = "bad_item_recipe"
machine_material = 0
inputs = [{ material = 6, count = 1 }]
outputs = [{ item = "nonexistent_hyperdrive", count = 1 }]
duration_ticks = 20
energy_per_tick = 0.0
"#,
        )
        .expect("parse recipe");
        let err = validate_recipes_with_items(&bad_recipes, &materials, &machines, &items)
            .expect_err("unknown item must fail validation");
        assert!(matches!(
            err,
            IndustryAssetError::UnknownItem {
                registry: "recipe",
                ..
            }
        ));
    }

    fn compute_reachable_items(
        recipes: &RecipeRegistry,
        machines: &MachineRegistry,
        items: &ItemRegistry,
        starters: &[&str],
    ) -> FxHashSet<ItemId> {
        let mut reachable_items: FxHashSet<ItemId> = starters
            .iter()
            .map(|name| {
                items
                    .get_by_name(name)
                    .unwrap_or_else(|| panic!("missing starter item {name}"))
                    .0
            })
            .collect();
        let mut reachable_stations: FxHashSet<MaterialId> = FxHashSet::default();
        reachable_stations.insert(HAND_CRAFT_MACHINE_MATERIAL);

        loop {
            let mut progressed = false;
            for recipe in recipes.iter() {
                if !reachable_stations.contains(&recipe.machine_material) {
                    continue;
                }
                let inputs_ready = recipe.inputs.iter().all(|slot| {
                    slot.resolve_item_id(items)
                        .is_some_and(|id| reachable_items.contains(&id))
                });
                if !inputs_ready {
                    continue;
                }
                for output in &recipe.outputs {
                    let out_id = output
                        .resolve_item_id(items)
                        .expect("validated output resolves to an item");
                    if reachable_items.insert(out_id) {
                        progressed = true;
                    }
                    if let Some(mat) = items.material_of(out_id)
                        && machines.get_by_material(mat).is_some()
                        && reachable_stations.insert(mat)
                    {
                        progressed = true;
                    }
                }
            }
            if !progressed {
                break;
            }
        }
        reachable_items
    }

    #[test]
    fn progression_dag_reaches_space_ship_and_suit_from_starter_resources() {
        let materials = materials();
        let items = items();
        let machines = MachineRegistry::from_toml_validated(
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/machines.toml"
            )),
            &materials,
        )
        .expect("validate machines.toml");
        let recipes = RecipeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/recipes.toml"
        )))
        .expect("parse recipes.toml");
        validate_recipes_with_items(&recipes, &materials, &machines, &items)
            .expect("bundled recipes must validate cleanly");

        let reachable_items = compute_reachable_items(
            &recipes,
            &machines,
            &items,
            &[
                "wood_block",
                "stone_block",
                "leaves_block",
                "sand_block",
                "iron_ore_block",
                "copper_ore_block",
                "coal_chunk",
            ],
        );

        for target in [
            "workbench_block",
            "stone_pickaxe",
            "campfire_block",
            "furnace_block",
            "bed_block",
            "iron_block",
            "copper_block",
            "glass_block",
            "steel_block",
            "iron_pickaxe",
            "stone_logic_chip",
            "generator_block",
            "wire_block",
            "solar_panel_block",
            "assembler_block",
            "silicon_control_chip",
            "printer_3d_block",
            "processor_block",
            "service_robot_unit",
            "control_seat_block",
            "thruster_block",
            "fuel_tank_block",
            "wing_block",
            "hull_block",
            "space_suit",
            "rocket_fuel_cell",
        ] {
            let (id, _) = items
                .get_by_name(target)
                .unwrap_or_else(|| panic!("missing target item {target}"));
            assert!(
                reachable_items.contains(&id),
                "progression target `{target}` is NOT craftable from starter raw resources"
            );
        }
    }
}
