use smallvec::SmallVec;

use cosmos_core::direction::Direction;
use cosmos_core::voxel::MaterialId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ItemStack {
    pub material: MaterialId,
    pub count: u16,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LogisticsKind {
    Belt { direction: Direction, speed: f32 },
    Sorter { filter: Option<MaterialId> },
    Container { capacity: u16 },
    Pipe { fluid_only: bool },
    Pump { rate: f32 },
    Hopper,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LogisticsState {
    pub kind: LogisticsKind,
    pub items: SmallVec<[ItemStack; 4]>,
    pub powered: bool,
}
