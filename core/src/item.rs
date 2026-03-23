use serde::{Deserialize, Serialize};

use crate::voxel::MaterialId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemStack {
    pub material: MaterialId,
    pub count: u16,
}
