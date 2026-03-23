use smallvec::SmallVec;

use cosmos_core::recipe::{RecipeDef, RecipeId, RecipeRegistry};

use cosmos_core::item::ItemStack;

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
        if self.output_buffer.len() >= 4 {
            return MachineStatus::Blocked;
        }
        if self.recipe.is_some() {
            return MachineStatus::Working;
        }
        MachineStatus::Idle
    }

    #[must_use]
    pub fn recipe_name<'a>(&self, recipes: &'a RecipeRegistry) -> Option<&'a str> {
        self.recipe
            .and_then(|recipe_id| recipes.get(recipe_id))
            .map(|recipe| recipe.name.as_str())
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
    pub fn tick(&mut self, recipes: &RecipeRegistry) -> MachineTickResult {
        let Some(recipe_id) = self.recipe else {
            return MachineTickResult::default();
        };
        let Some(recipe) = recipes.get(recipe_id) else {
            panic!("machine references missing recipe {}", recipe_id);
        };
        if !self.powered {
            return MachineTickResult::default();
        }
        if self.output_buffer.len() + recipe.outputs.len() > 4 {
            return MachineTickResult {
                blocked: true,
                ..MachineTickResult::default()
            };
        }
        if let Some(min_temperature) = recipe.min_temperature {
            if self.temperature < min_temperature {
                return MachineTickResult::default();
            }
        }
        if !self.has_inputs(recipe) {
            self.progress = 0;
            return MachineTickResult::default();
        }
        self.progress += 1;
        if self.progress < recipe.duration_ticks {
            return MachineTickResult::default();
        }
        self.progress = 0;
        self.consume_inputs(recipe);
        for output in &recipe.outputs {
            self.push_output(ItemStack {
                material: output.material,
                count: output.count,
            });
        }
        MachineTickResult {
            consumed_inputs: true,
            produced_outputs: true,
            blocked: false,
        }
    }

    fn has_inputs(&self, recipe: &RecipeDef) -> bool {
        recipe.inputs.iter().all(|slot| {
            self.input_buffer
                .iter()
                .find(|stack| stack.material == slot.material)
                .map(|stack| stack.count >= slot.count)
                .unwrap_or(false)
        })
    }

    fn consume_inputs(&mut self, recipe: &RecipeDef) {
        for slot in &recipe.inputs {
            let index = self
                .input_buffer
                .iter()
                .position(|stack| stack.material == slot.material)
                .expect("recipe input must exist before consumption");
            let stack = &mut self.input_buffer[index];
            stack.count -= slot.count;
            if stack.count == 0 {
                self.input_buffer.remove(index);
            }
        }
    }

    fn push_output(&mut self, output: ItemStack) {
        if let Some(stack) = self
            .output_buffer
            .iter_mut()
            .find(|stack| stack.material == output.material)
        {
            stack.count = stack.count.saturating_add(output.count);
            return;
        }
        self.output_buffer.push(output);
    }
}

#[cfg(test)]
mod tests {
    use smallvec::smallvec;

    use cosmos_core::recipe::{RecipeDef, RecipeRegistry, RecipeSlot};

    use super::{ItemStack, MachineState, MachineStatus};

    fn recipes() -> RecipeRegistry {
        RecipeRegistry::new(vec![RecipeDef {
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
        }])
    }

    #[test]
    fn machine_ticks_recipe_to_completion() {
        let recipes = recipes();
        let mut machine = MachineState {
            recipe: Some(0),
            progress: 1,
            input_buffer: smallvec![ItemStack {
                material: 2,
                count: 1,
            }],
            output_buffer: smallvec![],
            powered: true,
            temperature: 700,
        };
        let result = machine.tick(&recipes);
        assert!(result.consumed_inputs);
        assert!(result.produced_outputs);
        assert_eq!(machine.output_buffer[0].material, 3);
        assert_eq!(machine.status(), MachineStatus::Working);
    }

    #[test]
    fn machine_blocks_when_output_capacity_is_full() {
        let recipes = recipes();
        let mut machine = MachineState {
            recipe: Some(0),
            progress: 1,
            input_buffer: smallvec![ItemStack {
                material: 2,
                count: 1,
            }],
            output_buffer: smallvec![
                ItemStack { material: 10, count: 1 },
                ItemStack { material: 11, count: 1 },
                ItemStack { material: 12, count: 1 },
                ItemStack { material: 13, count: 1 },
            ],
            powered: true,
            temperature: 700,
        };
        let result = machine.tick(&recipes);
        assert!(result.blocked);
        assert_eq!(machine.progress, 1);
    }
}
