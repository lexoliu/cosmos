//! Recipe machine runtime, status reporting, and proportional brownout throttling.

use std::collections::HashMap;
use std::hash::BuildHasher;

use smallvec::SmallVec;

use cosmos_core::coord::WorldPos;
use cosmos_core::item::{ItemRegistry, ItemStack};
use cosmos_core::recipe::{RecipeDef, RecipeId, RecipeRegistry};

use crate::catalog::MachineRegistry;
use crate::power::PowerGridState;

const MAX_OUTPUT_SLOTS: usize = 4;

/// Operational status reported for a machine block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MachineStatus {
    /// Machine has no active work (no recipe, missing inputs, or below temperature).
    Idle,
    /// Machine is actively processing inputs toward recipe completion.
    Working,
    /// Output buffer cannot accept the active recipe's outputs.
    Blocked,
    /// Machine has zero electrical power satisfaction.
    Unpowered,
}

/// Per-block runtime state for a recipe machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineState {
    /// Selected recipe ID, if any.
    pub recipe: Option<RecipeId>,
    /// Accumulated whole-tick progress toward `recipe.duration_ticks`.
    pub progress: u32,
    /// Pending input item stacks.
    pub input_buffer: SmallVec<[ItemStack; 4]>,
    /// Produced output item stacks awaiting extraction.
    pub output_buffer: SmallVec<[ItemStack; 4]>,
    /// Whether the machine currently receives non-zero power satisfaction.
    pub powered: bool,
    /// Current machine temperature in Kelvin.
    pub temperature: u16,
}

/// Outcome flags emitted by a single machine simulation step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MachineTickResult {
    /// Whether recipe inputs were consumed this tick.
    pub consumed_inputs: bool,
    /// Whether recipe outputs were pushed into `output_buffer` this tick.
    pub produced_outputs: bool,
    /// Whether progress was halted by a full output buffer.
    pub blocked: bool,
}

impl MachineState {
    /// Returns the machine's current status without inspecting recipe definitions.
    ///
    /// Empty input buffers with zero progress report [`MachineStatus::Idle`], never `Working`.
    #[must_use]
    pub fn status(&self) -> MachineStatus {
        if !self.powered {
            return MachineStatus::Unpowered;
        }
        if self.output_buffer.len() >= MAX_OUTPUT_SLOTS {
            return MachineStatus::Blocked;
        }
        if self.recipe.is_some() && (!self.input_buffer.is_empty() || self.progress > 0) {
            return MachineStatus::Working;
        }
        MachineStatus::Idle
    }

    /// Returns the exact recipe-aware status using `recipes` and `items`.
    #[must_use]
    pub fn status_for_recipe(
        &self,
        recipes: &RecipeRegistry,
        items: &ItemRegistry,
    ) -> MachineStatus {
        if !self.powered {
            return MachineStatus::Unpowered;
        }
        let Some(recipe_id) = self.recipe else {
            return MachineStatus::Idle;
        };
        let Some(recipe) = recipes.get(recipe_id) else {
            return MachineStatus::Idle;
        };
        if !self.can_fit_outputs(recipe, items) {
            return MachineStatus::Blocked;
        }
        if let Some(min_temperature) = recipe.min_temperature
            && self.temperature < min_temperature
        {
            return MachineStatus::Idle;
        }
        if !self.has_inputs(recipe, items) && self.progress == 0 {
            return MachineStatus::Idle;
        }
        MachineStatus::Working
    }

    /// Returns the localization key of the currently assigned recipe.
    #[must_use]
    pub fn recipe_name<'a>(&self, recipes: &'a RecipeRegistry) -> Option<&'a str> {
        self.recipe
            .and_then(|recipe_id| recipes.get(recipe_id))
            .map(|recipe| recipe.name.as_ref())
    }

    /// Returns normalized recipe progress in `[0.0, 1.0]`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn progress_fraction(&self, recipes: &RecipeRegistry) -> f32 {
        let Some(recipe) = self.recipe.and_then(|recipe_id| recipes.get(recipe_id)) else {
            return 0.0;
        };
        (f64::from(self.progress.min(recipe.duration_ticks)) / f64::from(recipe.duration_ticks))
            as f32
    }

    /// Assigns a new recipe, resetting `progress` when the recipe changes.
    pub fn set_recipe(&mut self, recipe: Option<RecipeId>) {
        if self.recipe != recipe {
            self.recipe = recipe;
            self.progress = 0;
        }
    }

    /// Advances the machine by one full unthrottled tick when powered.
    ///
    /// # Panics
    ///
    /// Panics if `self.recipe` or a recipe output material does not exist in `recipes`/`items`.
    #[must_use]
    pub fn tick(&mut self, recipes: &RecipeRegistry, items: &ItemRegistry) -> MachineTickResult {
        let satisfaction = if self.powered { 1.0 } else { 0.0 };
        let mut accum = 0.0;
        self.tick_throttled(recipes, items, satisfaction, &mut accum)
    }

    /// Advances the machine proportionally to `satisfaction` (`0.0..=1.0`) using `work_accum`.
    ///
    /// # Panics
    ///
    /// Panics if `self.recipe` or a recipe output material does not exist in `recipes`/`items`.
    #[must_use]
    pub fn tick_throttled(
        &mut self,
        recipes: &RecipeRegistry,
        items: &ItemRegistry,
        satisfaction: f32,
        work_accum: &mut f32,
    ) -> MachineTickResult {
        let Some(recipe_id) = self.recipe else {
            *work_accum = 0.0;
            return MachineTickResult::default();
        };
        let Some(recipe) = recipes.get(recipe_id) else {
            panic!("machine references missing recipe {recipe_id}");
        };
        let effective_satisfaction = if recipe.energy_per_tick <= 0.0 {
            if self.powered { 1.0 } else { 0.0 }
        } else {
            satisfaction.clamp(0.0, 1.0)
        };
        self.powered = effective_satisfaction > 0.0;
        if !self.powered {
            return MachineTickResult::default();
        }
        if !self.can_fit_outputs(recipe, items) {
            return MachineTickResult {
                blocked: true,
                ..MachineTickResult::default()
            };
        }
        if let Some(min_temperature) = recipe.min_temperature
            && self.temperature < min_temperature
        {
            return MachineTickResult::default();
        }
        if !self.has_inputs(recipe, items) {
            self.progress = 0;
            *work_accum = 0.0;
            return MachineTickResult::default();
        }

        *work_accum += effective_satisfaction;
        let mut result = MachineTickResult::default();

        #[allow(clippy::while_float)]
        while *work_accum + 1e-6 >= 1.0 {
            *work_accum = (*work_accum - 1.0).max(0.0);
            if !self.has_inputs(recipe, items) {
                self.progress = 0;
                *work_accum = 0.0;
                break;
            }
            if !self.can_fit_outputs(recipe, items) {
                result.blocked = true;
                break;
            }
            self.progress += 1;
            if self.progress >= recipe.duration_ticks {
                self.progress = 0;
                self.consume_inputs(recipe, items);
                for output in &recipe.outputs {
                    let item = output.resolve_item_id(items).unwrap_or_else(|| {
                        panic!(
                            "missing item for recipe {} output (material={}, item={:?})",
                            recipe.name, output.material, output.item
                        )
                    });
                    let max_stack = items[item].max_stack;
                    let durability = items[item].default_durability();
                    let mut remaining = output.count;
                    while remaining > 0 {
                        let chunk = remaining.min(max_stack);
                        self.push_output(
                            ItemStack {
                                item,
                                count: chunk,
                                durability,
                            },
                            max_stack,
                        );
                        remaining -= chunk;
                    }
                }
                result.consumed_inputs = true;
                result.produced_outputs = true;
            }
        }

        result
    }

    /// Inserts `stack` into `input_buffer` up to `max_slots` stacks, merging matching items.
    pub fn push_input_stack(
        &mut self,
        stack: ItemStack,
        items: &ItemRegistry,
        max_slots: u8,
    ) -> bool {
        if stack.count == 0 {
            return true;
        }
        let max_stack = items.get(stack.item).map_or(64, |def| def.max_stack);
        if let Some(existing) = self.input_buffer.iter_mut().find(|entry| {
            entry.item == stack.item
                && entry.durability == stack.durability
                && entry.count.saturating_add(stack.count) <= max_stack
        }) {
            existing.count += stack.count;
            return true;
        }
        if self.input_buffer.len() >= usize::from(max_slots.max(1)) {
            return false;
        }
        self.input_buffer.push(stack);
        true
    }

    /// Returns `true` when `input_buffer` contains all required counts for `recipe`.
    #[must_use]
    pub fn has_inputs(&self, recipe: &RecipeDef, items: &ItemRegistry) -> bool {
        recipe.inputs.iter().all(|slot| {
            let total = self
                .input_buffer
                .iter()
                .filter(|stack| slot.matches_item(stack.item, items))
                .map(|stack| u32::from(stack.count))
                .sum::<u32>();
            total >= u32::from(slot.count)
        })
    }

    /// Returns `true` when `output_buffer` can fit all outputs produced by `recipe`.
    #[must_use]
    pub fn can_fit_outputs(&self, recipe: &RecipeDef, items: &ItemRegistry) -> bool {
        let mut simulated = self.output_buffer.clone();
        for output in &recipe.outputs {
            let Some(item) = output.resolve_item_id(items) else {
                return false;
            };
            let max_stack = items[item].max_stack;
            let durability = items[item].default_durability();
            let mut remaining = output.count;
            while remaining > 0 {
                let chunk = remaining.min(max_stack);
                if let Some(existing) = simulated.iter_mut().find(|stack| {
                    stack.item == item
                        && stack.durability == durability
                        && stack.count.saturating_add(chunk) <= max_stack
                }) {
                    existing.count += chunk;
                } else {
                    if simulated.len() >= MAX_OUTPUT_SLOTS {
                        return false;
                    }
                    simulated.push(ItemStack {
                        item,
                        count: chunk,
                        durability,
                    });
                }
                remaining -= chunk;
            }
        }
        true
    }

    fn consume_inputs(&mut self, recipe: &RecipeDef, items: &ItemRegistry) {
        for slot in &recipe.inputs {
            let mut remaining = slot.count;
            let mut idx = 0;
            while idx < self.input_buffer.len() && remaining > 0 {
                if slot.matches_item(self.input_buffer[idx].item, items) {
                    let take = self.input_buffer[idx].count.min(remaining);
                    self.input_buffer[idx].count -= take;
                    remaining -= take;
                    if self.input_buffer[idx].count == 0 {
                        self.input_buffer.remove(idx);
                        continue;
                    }
                }
                idx += 1;
            }
            assert_eq!(remaining, 0, "recipe input must exist before consumption");
        }
    }

    fn push_output(&mut self, output: ItemStack, max_stack: u16) {
        if let Some(stack) = self.output_buffer.iter_mut().find(|stack| {
            stack.item == output.item
                && stack.durability == output.durability
                && stack.count.saturating_add(output.count) <= max_stack
        }) {
            stack.count += output.count;
            return;
        }
        self.output_buffer.push(output);
    }
}

/// Steps all registered machines in deterministic coordinate order using `power_grid`
/// brownout satisfaction ratios.
///
/// # Panics
///
/// Panics if a machine references an unknown recipe or missing output item mapping.
pub fn step_machines_with_power<S1: BuildHasher, S2: BuildHasher, S3: BuildHasher>(
    machines: &mut HashMap<WorldPos, MachineState, S1>,
    work_accums: &mut HashMap<WorldPos, f32, S2>,
    machine_materials: &HashMap<WorldPos, u16, S3>,
    power_grid: &PowerGridState,
    machine_registry: &MachineRegistry,
    recipes: &RecipeRegistry,
    items: &ItemRegistry,
) {
    let mut positions = machines.keys().copied().collect::<Vec<_>>();
    positions.sort_by_key(|p| (p.x, p.y, p.z));

    for pos in positions {
        let machine = machines.get_mut(&pos).expect("machine exists");
        let mat = machine_materials.get(&pos).copied().unwrap_or(0);
        let base_watts = machine_registry
            .get_by_material(mat)
            .map_or(0.0, |def| def.base_power_watts);
        let recipe_watts = machine
            .recipe
            .and_then(|id| recipes.get(id))
            .map_or(0.0, |r| r.energy_per_tick * 20.0);
        let needs_power = base_watts > 0.0 || recipe_watts > 0.0;
        let satisfaction = if needs_power {
            power_grid.satisfaction_at(pos)
        } else {
            1.0
        };
        let accum = work_accums.entry(pos).or_insert(0.0);
        let _ = machine.tick_throttled(recipes, items, satisfaction, accum);
    }
}

impl MachineStatus {
    /// Returns the numeric status code exported to the script capability API.
    #[must_use]
    pub const fn code(self) -> i32 {
        match self {
            Self::Idle => 0,
            Self::Working => 1,
            Self::Blocked => 2,
            Self::Unpowered => 3,
        }
    }
}

#[cfg(test)]
mod tests {
    use smallvec::smallvec;

    use cosmos_core::item::ItemRegistry;
    use cosmos_core::recipe::{RecipeDef, RecipeRegistry, RecipeSlot};

    use super::{ItemStack, MachineState, MachineStatus};

    fn recipes() -> RecipeRegistry {
        RecipeRegistry::new(vec![
            RecipeDef {
                name: "smelt_iron".into(),
                machine_material: 1,
                inputs: vec![RecipeSlot::from_material(2, 1)],
                outputs: vec![RecipeSlot::from_material(3, 1)],
                duration_ticks: 2,
                energy_per_tick: 0.0,
                min_temperature: Some(500),
            },
            RecipeDef {
                name: "crush_ore".into(),
                machine_material: 3,
                inputs: vec![RecipeSlot::from_material(2, 1)],
                outputs: vec![RecipeSlot::from_material(3, 1)],
                duration_ticks: 4,
                energy_per_tick: 5.0,
                min_temperature: None,
            },
            RecipeDef {
                name: "assemble_chip".into(),
                machine_material: 44,
                inputs: vec![
                    RecipeSlot::from_material(2, 2),
                    RecipeSlot::from_item("stone_logic_chip", 1),
                ],
                outputs: vec![RecipeSlot::from_item("silicon_control_chip", 1)],
                duration_ticks: 2,
                energy_per_tick: 4.0,
                min_temperature: None,
            },
        ])
    }

    fn items() -> ItemRegistry {
        ItemRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/items.toml"
        )))
        .expect("parse items.toml")
    }

    #[test]
    fn machine_does_not_report_working_on_empty_buffers() {
        let recipes = recipes();
        let items = items();
        let machine = MachineState {
            recipe: Some(0),
            progress: 0,
            input_buffer: smallvec![],
            output_buffer: smallvec![],
            powered: true,
            temperature: 700,
        };
        assert_eq!(machine.status(), MachineStatus::Idle);
        assert_eq!(
            machine.status_for_recipe(&recipes, &items),
            MachineStatus::Idle
        );
    }

    #[test]
    fn machine_ticks_recipe_to_completion() {
        let recipes = recipes();
        let items = items();
        let mut machine = MachineState {
            recipe: Some(0),
            progress: 1,
            input_buffer: smallvec![ItemStack {
                item: items.item_for_material(2).expect("dirt item"),
                count: 1,
                durability: None,
            }],
            output_buffer: smallvec![],
            powered: true,
            temperature: 700,
        };
        let result = machine.tick(&recipes, &items);
        assert!(result.consumed_inputs);
        assert!(result.produced_outputs);
        assert_eq!(items.material_of(machine.output_buffer[0].item), Some(3));
        assert_eq!(machine.status(), MachineStatus::Idle);
    }

    #[test]
    fn machine_throttles_proportionally_under_brownout() {
        let recipes = recipes();
        let items = items();
        let mut machine = MachineState {
            recipe: Some(1),
            progress: 0,
            input_buffer: smallvec![ItemStack {
                item: items.item_for_material(2).expect("dirt item"),
                count: 2,
                durability: None,
            }],
            output_buffer: smallvec![],
            powered: true,
            temperature: 293,
        };
        let mut accum = 0.0;
        for tick in 0..7 {
            let res = machine.tick_throttled(&recipes, &items, 0.5, &mut accum);
            assert!(!res.produced_outputs, "completed too early at tick {tick}");
        }
        let res = machine.tick_throttled(&recipes, &items, 0.5, &mut accum);
        assert!(res.produced_outputs);
        assert_eq!(machine.output_buffer[0].count, 1);
    }

    #[test]
    fn machine_blocks_when_output_capacity_is_full() {
        let recipes = recipes();
        let items = items();
        let mut machine = MachineState {
            recipe: Some(0),
            progress: 1,
            input_buffer: smallvec![ItemStack {
                item: items.item_for_material(2).expect("dirt item"),
                count: 1,
                durability: None,
            }],
            output_buffer: smallvec![
                ItemStack {
                    item: 8,
                    count: 1,
                    durability: None,
                },
                ItemStack {
                    item: 9,
                    count: 1,
                    durability: None,
                },
                ItemStack {
                    item: 10,
                    count: 1,
                    durability: None,
                },
                ItemStack {
                    item: 11,
                    count: 1,
                    durability: None,
                },
            ],
            powered: true,
            temperature: 700,
        };
        let result = machine.tick(&recipes, &items);
        assert!(result.blocked);
        assert_eq!(machine.progress, 1);
    }

    #[test]
    fn machine_crafts_non_block_item_slots() {
        let recipes = recipes();
        let items = items();
        let (stone_chip_id, _) = items
            .get_by_name("stone_logic_chip")
            .expect("stone_logic_chip");
        let (silicon_chip_id, _) = items
            .get_by_name("silicon_control_chip")
            .expect("silicon_control_chip");
        let mut machine = MachineState {
            recipe: Some(2),
            progress: 1,
            input_buffer: smallvec![
                ItemStack {
                    item: items.item_for_material(2).expect("stone item"),
                    count: 2,
                    durability: None,
                },
                ItemStack {
                    item: stone_chip_id,
                    count: 1,
                    durability: None,
                },
            ],
            output_buffer: smallvec![],
            powered: true,
            temperature: 293,
        };
        let result = machine.tick(&recipes, &items);
        assert!(result.consumed_inputs);
        assert!(result.produced_outputs);
        assert!(machine.input_buffer.is_empty());
        assert_eq!(machine.output_buffer.len(), 1);
        assert_eq!(machine.output_buffer[0].item, silicon_chip_id);
        assert_eq!(machine.output_buffer[0].count, 1);
    }
}
