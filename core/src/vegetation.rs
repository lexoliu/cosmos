use serde::{Deserialize, Serialize};

use crate::voxel::MaterialId;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VegetationSpeciesDef {
    pub name: String,
    pub trunk_material: MaterialId,
    pub leaf_material: MaterialId,
    pub lsystem: LSystemDef,
    pub canopy_algorithm: CanopyAlgorithm,
    pub growth_stages: Vec<TreeGrowthStage>,
    pub biomes: Vec<String>,
    pub min_spacing: u8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LSystemDef {
    pub axiom: String,
    pub rules: Vec<LSystemRule>,
    pub iterations: u8,
    pub segment_length: u8,
    pub branch_angle: f32,
    pub trunk_radius: u8,
    pub randomness: f32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LSystemRule {
    pub symbol: char,
    pub expansion: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanopyAlgorithm {
    pub attraction_points: u16,
    pub influence_radius: f32,
    pub kill_distance: f32,
    pub leaf_radius: u8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TreeGrowthStage {
    pub duration_ticks: u32,
    pub trunk_height: u8,
    pub canopy_radius: u8,
    pub lsystem_iterations: u8,
    pub min_light: f32,
    pub min_temperature: u16,
    pub water_per_tick: f32,
}
