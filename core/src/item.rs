use serde::{Deserialize, Serialize};

use crate::voxel::MaterialId;

pub type ItemId = u16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemStack {
    pub material: MaterialId,
    pub count: u16,
}
