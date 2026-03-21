use serde::{Deserialize, Serialize};

pub type MaterialId = u16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Voxel {
    pub material: MaterialId,
    pub fluid_type: u8,
    pub fluid_level: u8,
    pub temperature: u16,
    pub pressure: u16,
}

impl Voxel {
    pub const VACUUM: Self = Self {
        material: 0,
        fluid_type: 0,
        fluid_level: 0,
        temperature: 293,
        pressure: 0,
    };
}
