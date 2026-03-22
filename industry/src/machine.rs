use smallvec::SmallVec;

use cosmos_core::recipe::RecipeId;

use crate::logistics::ItemStack;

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
}
