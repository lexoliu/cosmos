use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};

use crate::coord::WorldPos;
use crate::direction::Direction;
use crate::voxel::MaterialId;

/// Decision-tree node describing creature AI perception, control flow, and actions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BehaviorNode {
    /// Condition: actor has line-of-sight to its current target.
    CanSeeTarget,
    /// Condition: actor detects an audible stimulus from its target.
    CanHearTarget,
    /// Condition: actor detects an olfactory trail.
    CanSmellTrail,
    /// Condition: actor health fraction is below threshold (`0..=1`).
    HealthBelow(f32),
    /// Condition: actor hunger fraction is above threshold (`0..=1`).
    HungerAbove(f32),
    /// Condition: local planetary sky state is nighttime.
    IsNighttime,
    /// Condition: ambient light level is below threshold (`0..=1`).
    LightLevelBelow(f32),
    /// Condition: local temperature lies within the creature's comfort bounds.
    TemperatureInRange,
    /// Condition: actor is within range of its home nest.
    NearNest,
    /// Condition: at least the given number of allied creatures are nearby.
    AlliesNearby(u8),
    /// Action: wander randomly within `radius` metres.
    Wander {
        /// Maximum wander radius in metres.
        radius: f32,
    },
    /// Action: patrol through ordered `waypoints`.
    Patrol {
        /// Ordered world coordinates along the patrol route.
        waypoints: Vec<WorldPos>,
    },
    /// Action: pursue the active target.
    ChaseTarget,
    /// Action: retreat away from the active target.
    FleeFromTarget,
    /// Action: perform a melee strike within `range` metres.
    AttackMelee {
        /// Base damage dealt per hit.
        damage: f32,
        /// Maximum strike reach in metres.
        range: f32,
    },
    /// Action: launch a `projectile` material within `range` metres.
    AttackRanged {
        /// Projectile material identifier.
        projectile: MaterialId,
        /// Maximum firing range in metres.
        range: f32,
    },
    /// Action: navigate back toward nest coordinate `pos`.
    ReturnToNest {
        /// Home nest voxel position.
        pos: WorldPos,
    },
    /// Action: consume a voxel or item of `target_material`.
    Eat {
        /// Edible material identifier.
        target_material: MaterialId,
    },
    /// Action: drink from a nearby liquid source.
    Drink,
    /// Action: excavate one voxel in `direction`.
    Dig {
        /// Excavation direction.
        direction: Direction,
    },
    /// Action: enter rest/sleep state.
    Sleep,
    /// Action: alert allied creatures within `radius` metres.
    CallAllies {
        /// Alert broadcast radius in metres.
        radius: f32,
    },
    /// Action: seek cover or reduce visibility.
    Hide,
    /// Composite: execute children sequentially until one fails.
    Sequence(Vec<Self>),
    /// Composite: execute children sequentially until one succeeds.
    Selector(Vec<Self>),
    /// Composite: evaluate all child branches concurrently.
    Parallel(Vec<Self>),
    /// Decorator: repeat child evaluation until it returns failure.
    RepeatUntilFail(Box<Self>),
    /// Decorator: invert child success/failure status.
    Inverter(Box<Self>),
}

/// Compile-time static representation of a [`BehaviorNode`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StaticBehaviorNode {
    /// Condition: actor has line-of-sight to its current target.
    CanSeeTarget,
    /// Condition: actor detects an audible stimulus from its target.
    CanHearTarget,
    /// Condition: actor detects an olfactory trail.
    CanSmellTrail,
    /// Condition: actor health fraction is below threshold (`0..=1`).
    HealthBelow(f32),
    /// Condition: actor hunger fraction is above threshold (`0..=1`).
    HungerAbove(f32),
    /// Condition: local planetary sky state is nighttime.
    IsNighttime,
    /// Condition: ambient light level is below threshold (`0..=1`).
    LightLevelBelow(f32),
    /// Condition: local temperature lies within the creature's comfort bounds.
    TemperatureInRange,
    /// Condition: actor is within range of its home nest.
    NearNest,
    /// Condition: at least the given number of allied creatures are nearby.
    AlliesNearby(u8),
    /// Action: wander randomly within `radius` metres.
    Wander {
        /// Maximum wander radius in metres.
        radius: f32,
    },
    /// Action: patrol through ordered `waypoints`.
    Patrol {
        /// Static slice of patrol waypoints.
        waypoints: &'static [WorldPos],
    },
    /// Action: pursue the active target.
    ChaseTarget,
    /// Action: retreat away from the active target.
    FleeFromTarget,
    /// Action: perform a melee strike within `range` metres.
    AttackMelee {
        /// Base damage dealt per hit.
        damage: f32,
        /// Maximum strike reach in metres.
        range: f32,
    },
    /// Action: launch a `projectile` material within `range` metres.
    AttackRanged {
        /// Projectile material identifier.
        projectile: MaterialId,
        /// Maximum firing range in metres.
        range: f32,
    },
    /// Action: navigate back toward nest coordinate `pos`.
    ReturnToNest {
        /// Home nest voxel position.
        pos: WorldPos,
    },
    /// Action: consume a voxel or item of `target_material`.
    Eat {
        /// Edible material identifier.
        target_material: MaterialId,
    },
    /// Action: drink from a nearby liquid source.
    Drink,
    /// Action: excavate one voxel in `direction`.
    Dig {
        /// Excavation direction.
        direction: Direction,
    },
    /// Action: enter rest/sleep state.
    Sleep,
    /// Action: alert allied creatures within `radius` metres.
    CallAllies {
        /// Alert broadcast radius in metres.
        radius: f32,
    },
    /// Action: seek cover or reduce visibility.
    Hide,
    /// Composite: execute children sequentially until one fails.
    Sequence(&'static [Self]),
    /// Composite: execute children sequentially until one succeeds.
    Selector(&'static [Self]),
    /// Composite: evaluate all child branches concurrently.
    Parallel(&'static [Self]),
    /// Decorator: repeat child evaluation until it returns failure.
    RepeatUntilFail(&'static Self),
    /// Decorator: invert child success/failure status.
    Inverter(&'static Self),
}

/// Named behavior tree definition assigned to creature species.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BehaviorTreeDef {
    /// Unique behavior tree identifier.
    pub name: String,
    /// Root node of the behavior tree.
    pub root: BehaviorNode,
}

/// Compile-time static representation of a [`BehaviorTreeDef`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticBehaviorTreeDef {
    /// Unique static behavior tree identifier.
    pub name: &'static str,
    /// Root node of the behavior tree.
    pub root: StaticBehaviorNode,
}

/// Loaded registry of named creature behavior trees.
#[derive(Debug, Default, Clone)]
pub struct BehaviorTreeRegistry {
    trees: Vec<BehaviorTreeDef>,
}

impl BehaviorTreeRegistry {
    /// Builds a [`BehaviorTreeRegistry`] from compile-time static tree definitions.
    ///
    /// # Panics
    ///
    /// Panics if any tree fails [`Self::new`] validation.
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

    /// Validates and wraps a list of [`BehaviorTreeDef`] entries into a [`BehaviorTreeRegistry`].
    ///
    /// # Panics
    ///
    /// Panics if any tree has an empty name or duplicate name.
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

    /// Parses a behavior tree registry from TOML text containing `[[behavior_tree]]` entries.
    ///
    /// # Errors
    ///
    /// Returns a [`toml::de::Error`] if `input` is not valid behavior tree TOML.
    ///
    /// # Panics
    ///
    /// Panics if any parsed tree fails [`Self::new`] validation.
    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct BehaviorTable {
            behavior_tree: Vec<BehaviorTreeDef>,
        }

        let parsed: BehaviorTable = toml::from_str(input)?;
        Ok(Self::new(parsed.behavior_tree))
    }

    /// Looks up a behavior tree definition by `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&BehaviorTreeDef> {
        self.trees.iter().find(|tree| tree.name == name)
    }

    /// Returns the number of registered behavior trees.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.trees.len()
    }

    /// Whether the registry loaded no entries. A registry that parsed but came
    /// back empty means a truncated or misnamed asset, which callers check for
    /// rather than discovering later as a lookup failure.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.trees.is_empty()
    }

    /// Iterates all registered [`BehaviorTreeDef`] entries in definition order.
    pub fn iter(&self) -> impl Iterator<Item = &BehaviorTreeDef> {
        self.trees.iter()
    }
}

impl BehaviorNode {
    /// Converts a compile-time [`StaticBehaviorNode`] tree into an owned [`BehaviorNode`].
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

/// Returns `true` if `tree` contains any melee or ranged attack action node.
#[must_use]
pub fn behavior_tree_can_attack(tree: &BehaviorTreeDef) -> bool {
    behavior_node_can_attack(&tree.root)
}

/// Returns `true` if `node` or any descendant is an attack action node.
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
