use rustc_hash::FxHashMap;

use cosmos_core::coord::LocalPos;
use cosmos_core::crop::CropId;

#[derive(Debug, Clone, PartialEq)]
pub struct CropState {
    pub crop_id: CropId,
    pub stage: u8,
    pub progress: u32,
    pub water_deficit: f32,
    pub nutrient_deficit: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SoilState {
    pub moisture: f32,
    pub nutrient: f32,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct ChunkAgriData {
    pub crops: FxHashMap<LocalPos, CropState>,
    pub soils: FxHashMap<LocalPos, SoilState>,
}
