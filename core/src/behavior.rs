use serde::{Deserialize, Serialize};

use crate::coord::WorldPos;
use crate::direction::Direction;
use crate::voxel::MaterialId;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BehaviorNode {
    CanSeeTarget,
    CanHearTarget,
    CanSmellTrail,
    HealthBelow(f32),
    HungerAbove(f32),
    IsNighttime,
    LightLevelBelow(f32),
    TemperatureInRange,
    NearNest,
    AlliesNearby(u8),
    Wander { radius: f32 },
    Patrol { waypoints: Vec<WorldPos> },
    ChaseTarget,
    FleeFromTarget,
    AttackMelee { damage: f32, range: f32 },
    AttackRanged { projectile: MaterialId, range: f32 },
    ReturnToNest { pos: WorldPos },
    Eat { target_material: MaterialId },
    Drink,
    Dig { direction: Direction },
    Sleep,
    CallAllies { radius: f32 },
    Hide,
    Sequence(Vec<BehaviorNode>),
    Selector(Vec<BehaviorNode>),
    Parallel(Vec<BehaviorNode>),
    RepeatUntilFail(Box<BehaviorNode>),
    Inverter(Box<BehaviorNode>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BehaviorTreeDef {
    pub name: String,
    pub root: BehaviorNode,
}

#[derive(Debug, Default, Clone)]
pub struct BehaviorTreeRegistry {
    trees: Vec<BehaviorTreeDef>,
}

impl BehaviorTreeRegistry {
    #[must_use]
    pub fn new(trees: Vec<BehaviorTreeDef>) -> Self {
        for tree in &trees {
            assert!(
                !tree.name.is_empty(),
                "behavior tree name must not be empty"
            );
        }
        Self { trees }
    }

    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct BehaviorTable {
            behavior_tree: Vec<BehaviorTreeDef>,
        }

        let parsed: BehaviorTable = toml::from_str(input)?;
        Ok(Self::new(parsed.behavior_tree))
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&BehaviorTreeDef> {
        self.trees.iter().find(|tree| tree.name == name)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.trees.len()
    }

    #[must_use]
    pub fn iter(&self) -> impl Iterator<Item = &BehaviorTreeDef> {
        self.trees.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::BehaviorTreeRegistry;

    #[test]
    fn behavior_tree_asset_loads() {
        let registry = BehaviorTreeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/behavior_trees.toml"
        )))
        .expect("parse behavior_trees.toml");
        assert!(registry.len() >= 4);
        assert!(registry.get("pack_hunter").is_some());
    }
}
