use rustc_hash::FxHashSet;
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StaticBehaviorNode {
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
    Patrol { waypoints: &'static [WorldPos] },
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
    Sequence(&'static [StaticBehaviorNode]),
    Selector(&'static [StaticBehaviorNode]),
    Parallel(&'static [StaticBehaviorNode]),
    RepeatUntilFail(&'static StaticBehaviorNode),
    Inverter(&'static StaticBehaviorNode),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BehaviorTreeDef {
    pub name: String,
    pub root: BehaviorNode,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticBehaviorTreeDef {
    pub name: &'static str,
    pub root: StaticBehaviorNode,
}

#[derive(Debug, Default, Clone)]
pub struct BehaviorTreeRegistry {
    trees: Vec<BehaviorTreeDef>,
}

impl BehaviorTreeRegistry {
    #[must_use]
    pub fn from_static_trees(trees: &'static [StaticBehaviorTreeDef]) -> Self {
        Self::new(
            trees
                .iter()
                .map(|tree| BehaviorTreeDef {
                    name: tree.name.to_owned(),
                    root: BehaviorNode::from_static(&tree.root),
                })
                .collect(),
        )
    }

    #[must_use]
    pub fn new(trees: Vec<BehaviorTreeDef>) -> Self {
        let mut names = FxHashSet::default();
        for tree in &trees {
            assert!(
                !tree.name.is_empty(),
                "behavior tree name must not be empty"
            );
            assert!(
                names.insert(tree.name.clone()),
                "duplicate behavior tree name {}",
                tree.name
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

    /// Whether the registry loaded no entries. A registry that parsed but came
    /// back empty means a truncated or misnamed asset, which callers check for
    /// rather than discovering later as a lookup failure.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.trees.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &BehaviorTreeDef> {
        self.trees.iter()
    }
}

impl BehaviorNode {
    #[must_use]
    pub fn from_static(node: &StaticBehaviorNode) -> Self {
        match node {
            StaticBehaviorNode::CanSeeTarget => Self::CanSeeTarget,
            StaticBehaviorNode::CanHearTarget => Self::CanHearTarget,
            StaticBehaviorNode::CanSmellTrail => Self::CanSmellTrail,
            StaticBehaviorNode::HealthBelow(value) => Self::HealthBelow(*value),
            StaticBehaviorNode::HungerAbove(value) => Self::HungerAbove(*value),
            StaticBehaviorNode::IsNighttime => Self::IsNighttime,
            StaticBehaviorNode::LightLevelBelow(value) => Self::LightLevelBelow(*value),
            StaticBehaviorNode::TemperatureInRange => Self::TemperatureInRange,
            StaticBehaviorNode::NearNest => Self::NearNest,
            StaticBehaviorNode::AlliesNearby(value) => Self::AlliesNearby(*value),
            StaticBehaviorNode::Wander { radius } => Self::Wander { radius: *radius },
            StaticBehaviorNode::Patrol { waypoints } => Self::Patrol {
                waypoints: waypoints.to_vec(),
            },
            StaticBehaviorNode::ChaseTarget => Self::ChaseTarget,
            StaticBehaviorNode::FleeFromTarget => Self::FleeFromTarget,
            StaticBehaviorNode::AttackMelee { damage, range } => Self::AttackMelee {
                damage: *damage,
                range: *range,
            },
            StaticBehaviorNode::AttackRanged { projectile, range } => Self::AttackRanged {
                projectile: *projectile,
                range: *range,
            },
            StaticBehaviorNode::ReturnToNest { pos } => Self::ReturnToNest { pos: *pos },
            StaticBehaviorNode::Eat { target_material } => Self::Eat {
                target_material: *target_material,
            },
            StaticBehaviorNode::Drink => Self::Drink,
            StaticBehaviorNode::Dig { direction } => Self::Dig {
                direction: *direction,
            },
            StaticBehaviorNode::Sleep => Self::Sleep,
            StaticBehaviorNode::CallAllies { radius } => Self::CallAllies { radius: *radius },
            StaticBehaviorNode::Hide => Self::Hide,
            StaticBehaviorNode::Sequence(children) => {
                Self::Sequence(children.iter().map(Self::from_static).collect())
            }
            StaticBehaviorNode::Selector(children) => {
                Self::Selector(children.iter().map(Self::from_static).collect())
            }
            StaticBehaviorNode::Parallel(children) => {
                Self::Parallel(children.iter().map(Self::from_static).collect())
            }
            StaticBehaviorNode::RepeatUntilFail(child) => {
                Self::RepeatUntilFail(Box::new(Self::from_static(child)))
            }
            StaticBehaviorNode::Inverter(child) => {
                Self::Inverter(Box::new(Self::from_static(child)))
            }
        }
    }
}

#[must_use]
pub fn behavior_tree_can_attack(tree: &BehaviorTreeDef) -> bool {
    behavior_node_can_attack(&tree.root)
}

#[must_use]
pub fn behavior_node_can_attack(node: &BehaviorNode) -> bool {
    match node {
        BehaviorNode::AttackMelee { .. } | BehaviorNode::AttackRanged { .. } => true,
        BehaviorNode::Sequence(children)
        | BehaviorNode::Selector(children)
        | BehaviorNode::Parallel(children) => children.iter().any(behavior_node_can_attack),
        BehaviorNode::RepeatUntilFail(child) | BehaviorNode::Inverter(child) => {
            behavior_node_can_attack(child)
        }
        BehaviorNode::CanSeeTarget
        | BehaviorNode::CanHearTarget
        | BehaviorNode::CanSmellTrail
        | BehaviorNode::HealthBelow(_)
        | BehaviorNode::HungerAbove(_)
        | BehaviorNode::IsNighttime
        | BehaviorNode::LightLevelBelow(_)
        | BehaviorNode::TemperatureInRange
        | BehaviorNode::NearNest
        | BehaviorNode::AlliesNearby(_)
        | BehaviorNode::Wander { .. }
        | BehaviorNode::Patrol { .. }
        | BehaviorNode::ChaseTarget
        | BehaviorNode::FleeFromTarget
        | BehaviorNode::ReturnToNest { .. }
        | BehaviorNode::Eat { .. }
        | BehaviorNode::Drink
        | BehaviorNode::Dig { .. }
        | BehaviorNode::Sleep
        | BehaviorNode::CallAllies { .. }
        | BehaviorNode::Hide => false,
    }
}

#[cfg(test)]
mod tests {
    use super::{BehaviorTreeRegistry, behavior_tree_can_attack};

    #[test]
    fn behavior_tree_asset_loads() {
        let registry = BehaviorTreeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/behavior_trees.toml"
        )))
        .expect("parse behavior_trees.toml");
        assert!(registry.len() >= 6);
        assert!(registry.get("pack_hunter").is_some());
        assert!(registry.get("territorial_guardian").is_some());
        assert!(behavior_tree_can_attack(
            registry.get("pack_hunter").expect("pack_hunter behavior")
        ));
    }
}
