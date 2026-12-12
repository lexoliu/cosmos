use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use cosmos_core::coord::WorldPos;
use cosmos_core::item::{ItemRegistry, ItemStack};
use cosmos_core::recipe::{RecipeDef, RecipeId, RecipeRegistry};

use crate::catalog::MachineRegistry;
use crate::power::PowerGridState;

const MAX_OUTPUT_SLOTS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MachineStatus {
    Idle,
    Working,
    Blocked,
    Unpowered,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MachineState {
    pub recipe: Option<RecipeId>,
    pub progress: u32,
    pub input_buffer: SmallVec<[ItemStack; 4]>,
    pub output_buffer: SmallVec<[ItemStack; 4]>,
    pub powered: bool,
    pub temperature: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MachineTickResult {
    pub consumed_inputs: bool,
    pub produced_outputs: bool,
    pub blocked: bool,
}

impl MachineState {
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

    #[must_use]
    pub fn recipe_name<'a>(&self, recipes: &'a RecipeRegistry) -> Option<&'a str> {
        self.recipe
            .and_then(|recipe_id| recipes.get(recipe_id))
            .map(|recipe| recipe.name.as_ref())
    }

    #[must_use]
    pub fn progress_fraction(&self, recipes: &RecipeRegistry) -> f32 {
        let Some(recipe) = self.recipe.and_then(|recipe_id| recipes.get(recipe_id)) else {
            return 0.0;
        };
        self.progress.min(recipe.duration_ticks) as f32 / recipe.duration_ticks as f32
    }

    pub fn set_recipe(&mut self, recipe: Option<RecipeId>) {
        if self.recipe != recipe {
            self.recipe = recipe;
            self.progress = 0;
        }
    }

    #[must_use]
    pub fn tick(&mut self, recipes: &RecipeRegistry, items: &ItemRegistry) -> MachineTickResult {
        let satisfaction = if self.powered { 1.0 } else { 0.0 };
        let mut accum = 0.0;
        self.tick_throttled(recipes, items, satisfaction, &mut accum)
    }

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
            panic!("machine references missing recipe {}", recipe_id);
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
                    let item = items
                        .item_for_material(output.material)
                        .unwrap_or_else(|| panic!("missing item for material {}", output.material));
                    self.push_output(
                        ItemStack {
                            item,
                            count: output.count,
                            durability: items[item].default_durability(),
                        },
                        items[item].max_stack,
                    );
                }
                result.consumed_inputs = true;
                result.produced_outputs = true;
            }
        }

        result
    }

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

    #[must_use]
    pub fn has_inputs(&self, recipe: &RecipeDef, items: &ItemRegistry) -> bool {
        recipe.inputs.iter().all(|slot| {
            let total = self
                .input_buffer
                .iter()
                .filter(|stack| items.material_of(stack.item) == Some(slot.material))
                .map(|stack| u32::from(stack.count))
                .sum::<u32>();
            total >= u32::from(slot.count)
        })
    }

    #[must_use]
    pub fn can_fit_outputs(&self, recipe: &RecipeDef, items: &ItemRegistry) -> bool {
        let mut simulated = self.output_buffer.clone();
        for output in &recipe.outputs {
            let Some(item) = items.item_for_material(output.material) else {
                return false;
            };
            let max_stack = items[item].max_stack;
            let durability = items[item].default_durability();
            if let Some(existing) = simulated.iter_mut().find(|stack| {
                stack.item == item
                    && stack.durability == durability
                    && stack.count.saturating_add(output.count) <= max_stack
            }) {
                existing.count += output.count;
            } else {
                if simulated.len() >= MAX_OUTPUT_SLOTS {
                    return false;
                }
                simulated.push(ItemStack {
                    item,
                    count: output.count,
                    durability,
                });
            }
        }
        true
    }

    fn consume_inputs(&mut self, recipe: &RecipeDef, items: &ItemRegistry) {
        for slot in &recipe.inputs {
            let mut remaining = slot.count;
            let mut idx = 0;
            while idx < self.input_buffer.len() && remaining > 0 {
                if items.material_of(self.input_buffer[idx].item) == Some(slot.material) {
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

pub fn step_machines_with_power(
    machines: &mut FxHashMap<WorldPos, MachineState>,
    work_accums: &mut FxHashMap<WorldPos, f32>,
    machine_materials: &FxHashMap<WorldPos, u16>,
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
                inputs: vec![RecipeSlot {
                    material: 2,
                    count: 1,
                }],
                outputs: vec![RecipeSlot {
                    material: 3,
                    count: 1,
                }],
                duration_ticks: 2,
                energy_per_tick: 0.0,
                min_temperature: Some(500),
            },
            RecipeDef {
                name: "crush_ore".into(),
                machine_material: 3,
                inputs: vec![RecipeSlot {
                    material: 2,
                    count: 1,
                }],
                outputs: vec![RecipeSlot {
                    material: 3,
                    count: 1,
                }],
                duration_ticks: 4,
                energy_per_tick: 5.0,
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
        // At 0.5 satisfaction, a 4-tick recipe completes in 8 ticks.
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
}
