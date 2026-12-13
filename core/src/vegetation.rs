use serde::{Deserialize, Serialize};

use crate::voxel::MaterialId;

/// Procedural vegetation species definition for trees and large flora.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VegetationSpeciesDef {
    /// Unique species identifier.
    pub name: String,
    /// Material used for woody trunk and branch voxels.
    pub trunk_material: MaterialId,
    /// Material used for foliage canopy voxels.
    pub leaf_material: MaterialId,
    /// L-system grammar driving trunk and branch structure.
    pub lsystem: LSystemDef,
    /// Space-colonization canopy leaf placement parameters.
    pub canopy_algorithm: CanopyAlgorithm,
    /// Ordered developmental growth stages.
    pub growth_stages: Vec<TreeGrowthStage>,
    /// Biome identifiers in which this species can spawn.
    pub biomes: Vec<String>,
    /// Minimum spacing between individual plants in metres.
    pub min_spacing: u8,
}

/// Parametric L-system branching definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LSystemDef {
    /// Initial L-system axiom string.
    pub axiom: String,
    /// Symbol rewrite rules.
    pub rules: Vec<LSystemRule>,
    /// Maximum rewrite iteration depth.
    pub iterations: u8,
    /// Base segment length in voxels (metres).
    pub segment_length: u8,
    /// Branching deflection angle in radians or degrees per generator config.
    pub branch_angle: f32,
    /// Base trunk radius in voxels (metres).
    pub trunk_radius: u8,
    /// Stochastic perturbation factor in `0..=1`.
    pub randomness: f32,
}

/// Single deterministic symbol rewrite rule in an [`LSystemDef`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LSystemRule {
    /// Non-terminal symbol to match.
    pub symbol: char,
    /// Replacement string emitted when `symbol` expands.
    pub expansion: String,
}

/// Space-colonization canopy leaf distribution parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanopyAlgorithm {
    /// Number of attractor points seeded in the crown envelope.
    pub attraction_points: u16,
    /// Maximum attraction radius in metres.
    pub influence_radius: f32,
    /// Distance in metres within which an attractor is consumed.
    pub kill_distance: f32,
    /// Leaf cluster radius in voxels (metres).
    pub leaf_radius: u8,
}

/// Environmental requirements and dimensions for one tree growth stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TreeGrowthStage {
    /// Stage duration in simulation ticks.
    pub duration_ticks: u32,
    /// Target trunk height in voxels (metres).
    pub trunk_height: u8,
    /// Target canopy radius in voxels (metres).
    pub canopy_radius: u8,
    /// L-system iterations active at this stage.
    pub lsystem_iterations: u8,
    /// Minimum normalized ambient light required to advance (`0..=1`).
    pub min_light: f32,
    /// Minimum ambient temperature in kelvin (`K`).
    pub min_temperature: u16,
    /// Water consumed per simulation tick (`kg/tick`).
    pub water_per_tick: f32,
}
