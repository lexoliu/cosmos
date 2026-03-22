use smallvec::SmallVec;

use cosmos_core::coord::WorldPos;

#[derive(Debug, Clone, PartialEq)]
pub struct PowerNetwork {
    pub id: u64,
    pub generators: SmallVec<[WorldPos; 8]>,
    pub consumers: SmallVec<[WorldPos; 32]>,
    pub total_supply: f32,
    pub total_demand: f32,
    pub satisfaction: f32,
}
