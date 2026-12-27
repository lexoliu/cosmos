//! Trait-based `BehaviourCondition` / `BehaviourAction` Directed Acyclic Graphs (DAGs)
//! covering all 8 fauna behaviour templates from `specs/04b` and `assets/behavior_trees.toml`.
//!
//! Replaces sealed enum-only evaluation with extensible trait objects (`Arc<dyn BehaviourCondition>`
//! and `Arc<dyn BehaviourAction>`) while preserving lossless compilation from existing
//! [`cosmos_core::behavior::BehaviorNode`] assets and supporting shared subgraphs with
//! cycle validation.

use std::fmt::Debug;
use std::sync::Arc;

use cosmos_core::behavior::{BehaviorNode, BehaviorTreeRegistry};
use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::voxel::MaterialId;
use rustc_hash::FxHashMap;
use thiserror::Error;

use crate::fauna::body::CapabilityStatus;
use crate::fauna::senses::{
    CreatureNeeds, HearingResult, SightResult, SmellResult, ThermalComfort, compute_melee_damage,
    compute_ranged_damage,
};

/// Maximum iterations permitted for `CompositeNode::RepeatUntilFail` in a single tick.
const MAX_REPEAT_ITERATIONS_PER_TICK: usize = 8;

/// All 8 canonical behaviour DAG template names specified in `specs/04b`.
pub const ALL_BEHAVIOUR_TEMPLATES: [&str; 8] = [
    "passive_herbivore",
    "aggressive_herbivore",
    "ambush_predator",
    "pack_hunter",
    "territorial_guardian",
    "flying_scout",
    "ambush_burrower",
    "swarm",
];

/// Errors arising from invalid behaviour DAG construction or validation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum BehaviourDagError {
    /// A composite node referenced a [`NodeId`] that does not exist in the DAG arena.
    #[error("dangling node reference {0:?} in behaviour DAG")]
    DanglingNode(NodeId),
    /// The DAG contains a cycle (behaviour graphs must be acyclic).
    #[error("cycle detected involving node {0:?} in behaviour DAG")]
    CycleDetected(NodeId),
    /// Root node index is invalid.
    #[error("invalid root node {0:?}")]
    InvalidRoot(NodeId),
}

/// Stable handle referencing a node inside a [`BehaviourDag`] arena.
///
/// Multiple composite parents may reference the same `NodeId` to share reusable subgraphs
/// (e.g. a common "flee" subgraph) without cloning or duplicating nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub usize);

/// Result of evaluating a [`BehaviourCondition`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConditionResult {
    /// Condition holds.
    True,
    /// Condition does not hold.
    False,
}

impl ConditionResult {
    /// Converts a boolean into a [`ConditionResult`].
    #[must_use]
    pub const fn from_bool(value: bool) -> Self {
        if value { Self::True } else { Self::False }
    }

    /// Returns `true` iff this result is [`Self::True`].
    #[must_use]
    pub const fn is_true(self) -> bool {
        matches!(self, Self::True)
    }
}

/// Execution status returned by stepping a [`BehaviourAction`] or composite node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionStatus {
    /// Node completed successfully.
    Success,
    /// Node is actively executing and continues on subsequent ticks.
    Running,
    /// Node failed (allowing a parent `Selector` to try fallback branches).
    Failure,
}

/// Concrete world-interaction intent emitted by a [`BehaviourAction`] during a tick.
#[derive(Debug, Clone, PartialEq)]
pub enum BehaviourIntent {
    /// Request pathfinding/movement toward a target world position.
    MoveTo {
        /// Desired destination voxel.
        destination: WorldPos,
        /// Human-readable movement reason (e.g. `"wander"`, `"chase"`, `"patrol"`).
        reason: &'static str,
    },
    /// Flee directly away from a threat position.
    FleeFrom {
        /// Threat world position.
        threat: WorldPos,
        /// Safe escape destination.
        destination: WorldPos,
    },
    /// Execute a melee strike mitigated strictly against the **target's** armour.
    MeleeAttack {
        /// Target entity ID.
        target_id: Option<u64>,
        /// Target world position.
        target_pos: WorldPos,
        /// Unmitigated base damage before attack capability & target armour.
        base_damage: f32,
        /// Target's armour factor (`0.0..=0.9`), never the attacker's armour.
        target_armor: f32,
        /// Final damage after attacker capability scaling and target armour mitigation.
        final_damage: f32,
    },
    /// Execute a ranged attack mitigated against the **target's** armour.
    RangedAttack {
        /// Target entity ID.
        target_id: Option<u64>,
        /// Target world position.
        target_pos: WorldPos,
        /// Projectile material identifier.
        projectile: MaterialId,
        /// Target's armour factor (`0.0..=0.9`), never the attacker's armour.
        target_armor: f32,
        /// Final damage after target armour mitigation.
        final_damage: f32,
    },
    /// Excavate or move along `direction` (burrowers).
    Dig {
        /// Direction to dig.
        direction: Direction,
    },
    /// Forage/consume vegetation or food voxel of `target_material`.
    Eat {
        /// Material ID to consume.
        target_material: MaterialId,
    },
    /// Drink liquid water to restore thirst.
    Drink,
    /// Sleep to recover fatigue.
    Sleep,
    /// Alert nearby same-species allies within `radius`.
    CallAllies {
        /// Alert broadcast radius in metres.
        radius: f32,
    },
    /// Take cover / remain concealed near nest or ambush point.
    Hide {
        /// Concealment position.
        cover_pos: WorldPos,
    },
    /// Perch at elevated rest spot (flying creatures).
    Perch {
        /// Perch position.
        perch_pos: WorldPos,
    },
    /// Advance the creature's patrol waypoint index.
    AdvancePatrol {
        /// Next patrol index.
        next_index: usize,
    },
}

/// Snapshot of perception, survival needs, capabilities, and surroundings passed into
/// [`BehaviourCondition::evaluate`] and [`BehaviourAction::step`].
#[derive(Debug, Clone)]
pub struct BehaviourContext {
    /// Evaluating creature ID.
    pub creature_id: u64,
    /// Authoritative simulation tick.
    pub tick: u64,
    /// Local up for actions at the actor and at its home.
    pub up: Direction,
    /// Local up at the anchor of the patrol and wandering area.
    pub home_up: Direction,
    /// Stable waypoint sample for the current roaming interval.
    pub wander_seed: u64,
    /// Creature's current world position.
    pub position: WorldPos,
    /// Creature's home/nest world position.
    pub home: WorldPos,
    /// Current health points.
    pub health: f32,
    /// Species maximum health points.
    pub max_health: f32,
    /// Species base attack damage.
    pub base_damage: f32,
    /// Current homeostatic survival needs.
    pub needs: CreatureNeeds,
    /// Current body-part capability multipliers.
    pub capabilities: CapabilityStatus,
    /// Sight evaluation toward current primary target.
    pub sight: SightResult,
    /// Best acoustic stimulus heard this tick.
    pub hearing: HearingResult,
    /// Origin of best heard sound event, if any.
    pub heard_origin: Option<WorldPos>,
    /// Olfactory scent-trail detection result.
    pub smell: SmellResult,
    /// Estimated ambient + emissive light level at creature position (`0.0..=1.0`).
    pub light_level: f32,
    /// `true` if light level exceeds creature's photophobia threshold.
    pub photophobic_discomfort: bool,
    /// Local thermal comfort relative to species preference.
    pub thermal_comfort: ThermalComfort,
    /// `true` during nighttime ticks.
    pub is_nighttime: bool,
    /// Primary target entity ID (player or prey), if known.
    pub target_id: Option<u64>,
    /// Primary target world position, if known.
    pub target_pos: Option<WorldPos>,
    /// Primary target's armour factor (`0.0..=0.9`) — used for melee/ranged mitigation.
    pub target_armor: f32,
    /// Number of nearby same-species allies within pack range.
    pub allies_nearby: usize,
    /// Position of the nearest same-species ally, if any.
    pub nearest_ally_pos: Option<WorldPos>,
    /// Current patrol waypoint index.
    pub patrol_index: usize,
    /// Intents emitted by actions during this tick's DAG traversal.
    pub intents: Vec<BehaviourIntent>,
}

impl BehaviourContext {
    pub(super) fn wander_goal(&self, radius: i64) -> WorldPos {
        let sample = |bits: u64| bits.cast_signed().rem_euclid(2 * radius + 1) - radius;
        self.home_up.surface_offset(
            self.home,
            sample(self.wander_seed),
            0,
            sample(self.wander_seed.rotate_left(32)),
        )
    }

    /// Euclidean distance in metres from the creature to `target_pos`, if a target exists.
    #[must_use]
    pub fn distance_to_target(&self) -> Option<f32> {
        let target = self.target_pos?;
        #[allow(clippy::cast_precision_loss)]
        let dx = (target.x - self.position.x) as f32;
        #[allow(clippy::cast_precision_loss)]
        let dy = (target.y - self.position.y) as f32;
        #[allow(clippy::cast_precision_loss)]
        let dz = (target.z - self.position.z) as f32;
        Some(dz.mul_add(dz, dy.mul_add(dy, dx * dx)).sqrt())
    }

    /// Health fraction in `0.0..=1.0`.
    #[must_use]
    pub fn health_fraction(&self) -> f32 {
        if self.max_health <= 0.0 {
            0.0
        } else {
            (self.health / self.max_health).clamp(0.0, 1.0)
        }
    }
}

/// Extensible read-only condition trait for behaviour DAG leaves (`specs/04b`).
pub trait BehaviourCondition: Debug + Send + Sync {
    /// Diagnostic condition name.
    fn name(&self) -> &'static str;

    /// Evaluates whether this condition holds for `ctx`.
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult;
}

/// Extensible action trait for behaviour DAG leaves (`specs/04b`).
pub trait BehaviourAction: Debug + Send + Sync {
    /// Diagnostic action name.
    fn name(&self) -> &'static str;

    /// Steps this action for `dt` seconds, emitting [`BehaviourIntent`]s into `ctx`.
    fn step(&self, ctx: &mut BehaviourContext, dt: f32) -> ActionStatus;
}

/// Composite control-flow node inside a [`BehaviourDag`] (`specs/04b`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompositeNode {
    /// Executes children in order until one fails or is running.
    Sequence(Vec<NodeId>),
    /// Executes children in order until one succeeds or is running.
    Selector(Vec<NodeId>),
    /// Steps all children in a single tick without short-circuiting.
    Parallel(Vec<NodeId>),
    /// Repeats a child node until it fails (bounded per tick for termination).
    RepeatUntilFail(NodeId),
    /// Inverts `Success` <-> `Failure` while preserving `Running`.
    Inverter(NodeId),
}

/// Arena node inside a [`BehaviourDag`].
#[derive(Debug, Clone)]
pub enum DagNode {
    /// Extensible condition leaf.
    Condition(Arc<dyn BehaviourCondition>),
    /// Extensible action leaf.
    Action(Arc<dyn BehaviourAction>),
    /// Control-flow composite referencing child [`NodeId`]s.
    Composite(CompositeNode),
}

/// Validated Directed Acyclic Graph (DAG) of trait-based conditions, actions, and composites.
#[derive(Debug, Clone)]
pub struct BehaviourDag {
    /// Template identifier.
    pub name: String,
    nodes: Vec<DagNode>,
    root: NodeId,
}

impl BehaviourDag {
    /// Constructs and validates an acyclic [`BehaviourDag`].
    ///
    /// # Errors
    ///
    /// Returns [`BehaviourDagError`] if `root` or any child reference is out of bounds, or if
    /// the graph contains a cycle.
    pub fn new(
        name: impl Into<String>,
        nodes: Vec<DagNode>,
        root: NodeId,
    ) -> Result<Self, BehaviourDagError> {
        let dag = Self {
            name: name.into(),
            nodes,
            root,
        };
        dag.validate_acyclic()?;
        Ok(dag)
    }

    /// Returns the root [`NodeId`].
    #[must_use]
    pub const fn root(&self) -> NodeId {
        self.root
    }

    /// Returns total arena node count (shared subgraphs are stored once).
    #[must_use]
    pub const fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the number of incoming parent edges to `id` (`> 1` indicates a shared subgraph).
    #[must_use]
    pub fn in_degree(&self, id: NodeId) -> usize {
        let mut count = 0_usize;
        for node in &self.nodes {
            if let DagNode::Composite(comp) = node {
                match comp {
                    CompositeNode::Sequence(children)
                    | CompositeNode::Selector(children)
                    | CompositeNode::Parallel(children) => {
                        count += children.iter().filter(|&&c| c == id).count();
                    }
                    CompositeNode::RepeatUntilFail(child) | CompositeNode::Inverter(child) => {
                        if *child == id {
                            count += 1;
                        }
                    }
                }
            }
        }
        count
    }

    /// Validates that all node references are in-bounds and the graph contains zero cycles.
    ///
    /// # Errors
    ///
    /// Returns [`BehaviourDagError::InvalidRoot`], [`BehaviourDagError::DanglingNode`], or
    /// [`BehaviourDagError::CycleDetected`].
    pub fn validate_acyclic(&self) -> Result<(), BehaviourDagError> {
        if self.root.0 >= self.nodes.len() {
            return Err(BehaviourDagError::InvalidRoot(self.root));
        }
        // 0 = unvisited, 1 = on active recursion stack, 2 = completely explored (safe to share).
        let mut state = vec![0_u8; self.nodes.len()];
        self.dfs_validate(self.root, &mut state)
    }

    fn dfs_validate(&self, id: NodeId, state: &mut [u8]) -> Result<(), BehaviourDagError> {
        if id.0 >= self.nodes.len() {
            return Err(BehaviourDagError::DanglingNode(id));
        }
        match state[id.0] {
            1 => return Err(BehaviourDagError::CycleDetected(id)),
            2 => return Ok(()),
            _ => {}
        }
        state[id.0] = 1;
        if let DagNode::Composite(comp) = &self.nodes[id.0] {
            match comp {
                CompositeNode::Sequence(children)
                | CompositeNode::Selector(children)
                | CompositeNode::Parallel(children) => {
                    for &child in children {
                        self.dfs_validate(child, state)?;
                    }
                }
                CompositeNode::RepeatUntilFail(child) | CompositeNode::Inverter(child) => {
                    self.dfs_validate(*child, state)?;
                }
            }
        }
        state[id.0] = 2;
        Ok(())
    }

    /// Evaluates the DAG from `self.root` for one tick (`dt` seconds).
    pub fn evaluate(&self, ctx: &mut BehaviourContext, dt: f32) -> ActionStatus {
        self.eval_node(self.root, ctx, dt)
    }

    fn eval_node(&self, id: NodeId, ctx: &mut BehaviourContext, dt: f32) -> ActionStatus {
        match &self.nodes[id.0] {
            DagNode::Condition(cond) => {
                if cond.evaluate(ctx).is_true() {
                    ActionStatus::Success
                } else {
                    ActionStatus::Failure
                }
            }
            DagNode::Action(action) => action.step(ctx, dt),
            DagNode::Composite(comp) => match comp {
                CompositeNode::Sequence(children) => {
                    for &child in children {
                        match self.eval_node(child, ctx, dt) {
                            ActionStatus::Success => {}
                            ActionStatus::Running => return ActionStatus::Running,
                            ActionStatus::Failure => return ActionStatus::Failure,
                        }
                    }
                    ActionStatus::Success
                }
                CompositeNode::Selector(children) => {
                    for &child in children {
                        match self.eval_node(child, ctx, dt) {
                            ActionStatus::Failure => {}
                            other => return other,
                        }
                    }
                    ActionStatus::Failure
                }
                CompositeNode::Parallel(children) => {
                    let mut any_running = false;
                    let mut any_success = false;
                    for &child in children {
                        match self.eval_node(child, ctx, dt) {
                            ActionStatus::Running => any_running = true,
                            ActionStatus::Success => any_success = true,
                            ActionStatus::Failure => {}
                        }
                    }
                    if any_running {
                        ActionStatus::Running
                    } else if any_success {
                        ActionStatus::Success
                    } else {
                        ActionStatus::Failure
                    }
                }
                CompositeNode::RepeatUntilFail(child) => {
                    for _ in 0..MAX_REPEAT_ITERATIONS_PER_TICK {
                        match self.eval_node(*child, ctx, dt) {
                            ActionStatus::Failure => return ActionStatus::Success,
                            ActionStatus::Running => return ActionStatus::Running,
                            ActionStatus::Success => {}
                        }
                    }
                    ActionStatus::Running
                }
                CompositeNode::Inverter(child) => match self.eval_node(*child, ctx, dt) {
                    ActionStatus::Success => ActionStatus::Failure,
                    ActionStatus::Failure => ActionStatus::Success,
                    ActionStatus::Running => ActionStatus::Running,
                },
            },
        }
    }
}

/// Builder helper for assembling trait-based [`BehaviourDag`] instances with shared subgraphs.
#[derive(Debug, Default)]
pub struct BehaviourDagBuilder {
    nodes: Vec<DagNode>,
}

impl BehaviourDagBuilder {
    /// Creates an empty builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a condition leaf node and returns its [`NodeId`].
    pub fn condition<C: BehaviourCondition + 'static>(&mut self, cond: C) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(DagNode::Condition(Arc::new(cond)));
        id
    }

    /// Adds a shared `Arc<dyn BehaviourCondition>` leaf node.
    pub fn condition_arc(&mut self, cond: Arc<dyn BehaviourCondition>) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(DagNode::Condition(cond));
        id
    }

    /// Adds an action leaf node and returns its [`NodeId`].
    pub fn action<A: BehaviourAction + 'static>(&mut self, action: A) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(DagNode::Action(Arc::new(action)));
        id
    }

    /// Adds a shared `Arc<dyn BehaviourAction>` leaf node.
    pub fn action_arc(&mut self, action: Arc<dyn BehaviourAction>) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(DagNode::Action(action));
        id
    }

    /// Adds a `Sequence` composite node.
    pub fn sequence(&mut self, children: Vec<NodeId>) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes
            .push(DagNode::Composite(CompositeNode::Sequence(children)));
        id
    }

    /// Adds a `Selector` composite node.
    pub fn selector(&mut self, children: Vec<NodeId>) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes
            .push(DagNode::Composite(CompositeNode::Selector(children)));
        id
    }

    /// Adds a `Parallel` composite node.
    pub fn parallel(&mut self, children: Vec<NodeId>) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes
            .push(DagNode::Composite(CompositeNode::Parallel(children)));
        id
    }

    /// Adds an `Inverter` composite node.
    pub fn inverter(&mut self, child: NodeId) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes
            .push(DagNode::Composite(CompositeNode::Inverter(child)));
        id
    }

    /// Adds a `RepeatUntilFail` composite node.
    pub fn repeat_until_fail(&mut self, child: NodeId) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes
            .push(DagNode::Composite(CompositeNode::RepeatUntilFail(child)));
        id
    }

    /// Compiles a legacy [`BehaviorNode`] tree from `assets/behavior_trees.toml` into this DAG.
    pub fn compile_legacy_node(&mut self, node: &BehaviorNode) -> NodeId {
        match node {
            BehaviorNode::CanSeeTarget => self.condition(CanSeeTargetCond),
            BehaviorNode::CanHearTarget => self.condition(CanHearTargetCond),
            BehaviorNode::CanSmellTrail => self.condition(CanSmellTrailCond),
            BehaviorNode::HealthBelow(t) => self.condition(HealthBelowCond { threshold: *t }),
            BehaviorNode::HungerAbove(t) => self.condition(HungerAboveCond { threshold: *t }),
            BehaviorNode::IsNighttime => self.condition(IsNighttimeCond),
            BehaviorNode::LightLevelBelow(t) => {
                self.condition(LightLevelBelowCond { threshold: *t })
            }
            BehaviorNode::TemperatureInRange => self.condition(TemperatureInRangeCond),
            BehaviorNode::NearNest => self.condition(NearNestCond { radius: 8.0 }),
            BehaviorNode::AlliesNearby(n) => self.condition(AlliesNearbyCond { min_count: *n }),
            BehaviorNode::Wander { radius } => self.action(WanderAction { radius: *radius }),
            BehaviorNode::Patrol { waypoints } => self.action(PatrolAction {
                waypoints: waypoints.clone(),
            }),
            BehaviorNode::ChaseTarget => self.action(ChaseTargetAction),
            BehaviorNode::FleeFromTarget => self.action(FleeFromTargetAction),
            BehaviorNode::AttackMelee { damage, range } => self.action(AttackMeleeAction {
                damage: *damage,
                range: *range,
            }),
            BehaviorNode::AttackRanged { projectile, range } => self.action(AttackRangedAction {
                projectile: *projectile,
                range: *range,
            }),
            BehaviorNode::ReturnToNest { pos } => self.action(ReturnToNestAction {
                override_pos: Some(*pos),
            }),
            BehaviorNode::Eat { target_material } => self.action(EatAction {
                target_material: *target_material,
            }),
            BehaviorNode::Drink => self.action(DrinkAction),
            BehaviorNode::Dig { direction } => self.action(DigAction {
                direction: *direction,
            }),
            BehaviorNode::Sleep => self.action(SleepAction),
            BehaviorNode::CallAllies { radius } => {
                self.action(CallAlliesAction { radius: *radius })
            }
            BehaviorNode::Hide => self.action(HideAction),
            BehaviorNode::Sequence(children) => {
                let ids = children
                    .iter()
                    .map(|c| self.compile_legacy_node(c))
                    .collect();
                self.sequence(ids)
            }
            BehaviorNode::Selector(children) => {
                let ids = children
                    .iter()
                    .map(|c| self.compile_legacy_node(c))
                    .collect();
                self.selector(ids)
            }
            BehaviorNode::Parallel(children) => {
                let ids = children
                    .iter()
                    .map(|c| self.compile_legacy_node(c))
                    .collect();
                self.parallel(ids)
            }
            BehaviorNode::RepeatUntilFail(child) => {
                let id = self.compile_legacy_node(child);
                self.repeat_until_fail(id)
            }
            BehaviorNode::Inverter(child) => {
                let id = self.compile_legacy_node(child);
                self.inverter(id)
            }
        }
    }

    /// Finalizes and validates the DAG with `root`.
    ///
    /// # Errors
    ///
    /// Returns [`BehaviourDagError`] if validation fails.
    pub fn build(
        self,
        name: impl Into<String>,
        root: NodeId,
    ) -> Result<BehaviourDag, BehaviourDagError> {
        BehaviourDag::new(name, self.nodes, root)
    }
}

// ---------------------------------------------------------------------------
// Built-in trait-based Conditions (specs/04b)
// ---------------------------------------------------------------------------

/// True when the creature sees the target within its FOV and unobstructed sight rays.
#[derive(Debug, Clone, Copy)]
pub struct CanSeeTargetCond;
impl BehaviourCondition for CanSeeTargetCond {
    fn name(&self) -> &'static str {
        "CanSeeTarget"
    }
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult {
        ConditionResult::from_bool(ctx.sight.visible)
    }
}

/// True when an acoustic stimulus reaches the creature above [`HEARING_AUDIBILITY_THRESHOLD`].
#[derive(Debug, Clone, Copy)]
pub struct CanHearTargetCond;
impl BehaviourCondition for CanHearTargetCond {
    fn name(&self) -> &'static str {
        "CanHearTarget"
    }
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult {
        ConditionResult::from_bool(ctx.hearing.heard)
    }
}

/// True when an active wind/rain-modulated scent trail is detected.
#[derive(Debug, Clone, Copy)]
pub struct CanSmellTrailCond;
impl BehaviourCondition for CanSmellTrailCond {
    fn name(&self) -> &'static str {
        "CanSmellTrail"
    }
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult {
        ConditionResult::from_bool(ctx.smell.detected)
    }
}

/// True when health fraction is strictly below `threshold`.
#[derive(Debug, Clone, Copy)]
pub struct HealthBelowCond {
    /// Health ratio threshold (`0.0..=1.0`).
    pub threshold: f32,
}
impl BehaviourCondition for HealthBelowCond {
    fn name(&self) -> &'static str {
        "HealthBelow"
    }
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult {
        ConditionResult::from_bool(ctx.health_fraction() < self.threshold)
    }
}

/// True when hunger need exceeds `threshold`.
#[derive(Debug, Clone, Copy)]
pub struct HungerAboveCond {
    /// Hunger threshold (`0.0..=1.0`).
    pub threshold: f32,
}
impl BehaviourCondition for HungerAboveCond {
    fn name(&self) -> &'static str {
        "HungerAbove"
    }
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult {
        ConditionResult::from_bool(ctx.needs.hunger > self.threshold)
    }
}

/// True when thirst need exceeds `threshold`.
#[derive(Debug, Clone, Copy)]
pub struct ThirstAboveCond {
    /// Thirst threshold (`0.0..=1.0`).
    pub threshold: f32,
}
impl BehaviourCondition for ThirstAboveCond {
    fn name(&self) -> &'static str {
        "ThirstAbove"
    }
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult {
        ConditionResult::from_bool(ctx.needs.thirst > self.threshold)
    }
}

/// True when fear need exceeds `threshold`.
#[derive(Debug, Clone, Copy)]
pub struct FearAboveCond {
    /// Fear threshold (`0.0..=1.0`).
    pub threshold: f32,
}
impl BehaviourCondition for FearAboveCond {
    fn name(&self) -> &'static str {
        "FearAbove"
    }
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult {
        ConditionResult::from_bool(ctx.needs.fear > self.threshold)
    }
}

/// True during nighttime ticks.
#[derive(Debug, Clone, Copy)]
pub struct IsNighttimeCond;
impl BehaviourCondition for IsNighttimeCond {
    fn name(&self) -> &'static str {
        "IsNighttime"
    }
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult {
        ConditionResult::from_bool(ctx.is_nighttime)
    }
}

/// True when ambient + emissive light level is below `threshold`.
#[derive(Debug, Clone, Copy)]
pub struct LightLevelBelowCond {
    /// Light threshold (`0.0..=1.0`).
    pub threshold: f32,
}
impl BehaviourCondition for LightLevelBelowCond {
    fn name(&self) -> &'static str {
        "LightLevelBelow"
    }
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult {
        ConditionResult::from_bool(ctx.light_level < self.threshold)
    }
}

/// True when local voxel temperature lies within the creature's SI kelvin preference.
#[derive(Debug, Clone, Copy)]
pub struct TemperatureInRangeCond;
impl BehaviourCondition for TemperatureInRangeCond {
    fn name(&self) -> &'static str {
        "TemperatureInRange"
    }
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult {
        ConditionResult::from_bool(matches!(
            ctx.thermal_comfort,
            ThermalComfort::InRange { .. }
        ))
    }
}

/// True when the creature is within `radius` metres of its home nest.
#[derive(Debug, Clone, Copy)]
pub struct NearNestCond {
    /// Radius in metres.
    pub radius: f32,
}
impl BehaviourCondition for NearNestCond {
    fn name(&self) -> &'static str {
        "NearNest"
    }
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult {
        #[allow(clippy::cast_precision_loss)]
        let dx = (ctx.position.x - ctx.home.x) as f32;
        #[allow(clippy::cast_precision_loss)]
        let dy = (ctx.position.y - ctx.home.y) as f32;
        #[allow(clippy::cast_precision_loss)]
        let dz = (ctx.position.z - ctx.home.z) as f32;
        ConditionResult::from_bool(
            dz.mul_add(dz, dy.mul_add(dy, dx * dx)) <= self.radius * self.radius,
        )
    }
}

/// True when at least `min_count` same-species allies are nearby.
#[derive(Debug, Clone, Copy)]
pub struct AlliesNearbyCond {
    /// Minimum required ally count.
    pub min_count: u8,
}
impl BehaviourCondition for AlliesNearbyCond {
    fn name(&self) -> &'static str {
        "AlliesNearby"
    }
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult {
        ConditionResult::from_bool(ctx.allies_nearby >= usize::from(self.min_count))
    }
}

/// True when a target exists within `range_m` metres.
#[derive(Debug, Clone, Copy)]
pub struct TargetInRangeCond {
    /// Engagement range in metres.
    pub range_m: f32,
}
impl BehaviourCondition for TargetInRangeCond {
    fn name(&self) -> &'static str {
        "TargetInRange"
    }
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult {
        ConditionResult::from_bool(
            ctx.distance_to_target()
                .is_some_and(|dist| dist <= self.range_m),
        )
    }
}

/// True when photophobic discomfort is triggered by bright ambient/emissive light.
#[derive(Debug, Clone, Copy)]
pub struct PhotophobicDiscomfortCond;
impl BehaviourCondition for PhotophobicDiscomfortCond {
    fn name(&self) -> &'static str {
        "PhotophobicDiscomfort"
    }
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult {
        ConditionResult::from_bool(ctx.photophobic_discomfort)
    }
}

// ---------------------------------------------------------------------------
// Built-in trait-based Actions (specs/04b)
// ---------------------------------------------------------------------------

/// Deterministic wander around `ctx.home` within `radius`.
#[derive(Debug, Clone, Copy)]
pub struct WanderAction {
    /// Maximum wander distance from home in metres.
    pub radius: f32,
}
impl BehaviourAction for WanderAction {
    fn name(&self) -> &'static str {
        "Wander"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        #[allow(clippy::cast_possible_truncation)]
        let radius = self.radius.max(2.0).round() as i64;
        ctx.intents.push(BehaviourIntent::MoveTo {
            destination: ctx.wander_goal(radius),
            reason: "wander",
        });
        ActionStatus::Running
    }
}

/// Patrols through relative `waypoints` offset from `ctx.home`.
#[derive(Debug, Clone)]
pub struct PatrolAction {
    /// Home-relative patrol offsets.
    pub waypoints: Vec<WorldPos>,
}
impl BehaviourAction for PatrolAction {
    fn name(&self) -> &'static str {
        "Patrol"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        if self.waypoints.is_empty() {
            return ActionStatus::Failure;
        }
        let idx = ctx.patrol_index % self.waypoints.len();
        let wp = self.waypoints[idx];
        let dest = ctx.home_up.surface_offset(ctx.home, wp.x, wp.y, wp.z);
        // Ground patrol points follow terrain even when the path crosses a slope.
        if ctx.position == dest
            || (wp.y == 0 && ctx.home_up.surface_delta(ctx.position, dest) == (0, 0))
        {
            let next_index = (idx + 1) % self.waypoints.len();
            ctx.intents
                .push(BehaviourIntent::AdvancePatrol { next_index });
            return ActionStatus::Success;
        }
        ctx.intents.push(BehaviourIntent::MoveTo {
            destination: dest,
            reason: "patrol",
        });
        ActionStatus::Running
    }
}

/// Pursues the primary target (or scent trail / heard sound origin if target not directly seen).
#[derive(Debug, Clone, Copy)]
pub struct ChaseTargetAction;
impl BehaviourAction for ChaseTargetAction {
    fn name(&self) -> &'static str {
        "ChaseTarget"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        let destination = if ctx.sight.visible {
            ctx.target_pos
        } else {
            ctx.heard_origin
                .or_else(|| ctx.smell.strongest_sample.map(|sample| sample.pos))
        };
        let Some(dest) = destination else {
            return ActionStatus::Failure;
        };
        ctx.intents.push(BehaviourIntent::MoveTo {
            destination: dest,
            reason: "chase",
        });
        ActionStatus::Running
    }
}

/// Flanking movement for pack hunters: offsets perpendicular to the ally->target axis.
#[derive(Debug, Clone, Copy)]
pub struct FlankTargetAction;
impl BehaviourAction for FlankTargetAction {
    fn name(&self) -> &'static str {
        "FlankTarget"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        let Some(target) = ctx.target_pos else {
            return ActionStatus::Failure;
        };
        let dest = ctx.nearest_ally_pos.map_or(target, |ally| {
            let (east, north) = ctx.up.surface_delta(ally, target);
            // Approach three metres to one side of the pack's line of attack.
            ctx.up
                .surface_offset(target, -north.signum() * 3, 0, east.signum() * 3)
        });
        ctx.intents.push(BehaviourIntent::MoveTo {
            destination: dest,
            reason: "flank",
        });
        ActionStatus::Running
    }
}

/// Flees directly away from the nearest threat or bright repelling light.
#[derive(Debug, Clone, Copy)]
pub struct FleeFromTargetAction;
impl BehaviourAction for FleeFromTargetAction {
    fn name(&self) -> &'static str {
        "FleeFromTarget"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        let threat = ctx
            .target_pos
            .filter(|_| ctx.sight.visible)
            .or(ctx.heard_origin)
            .unwrap_or(ctx.home);
        let (east, north) = ctx.up.surface_delta(threat, ctx.position);
        let east = if east == 0 && north == 0 {
            1
        } else {
            east.signum()
        };
        // Put eight metres between the animal and the immediate threat.
        let destination = ctx
            .up
            .surface_offset(ctx.position, east * 8, 0, north.signum() * 8);
        ctx.intents.push(BehaviourIntent::FleeFrom {
            threat,
            destination,
        });
        ActionStatus::Running
    }
}

/// Melee attack that mitigates damage strictly against **`ctx.target_armor`** (never attacker
/// armour) and scales damage by `ctx.capabilities.attack_multiplier`.
#[derive(Debug, Clone, Copy)]
pub struct AttackMeleeAction {
    /// Base attack damage (if `<= 0.0`, falls back to `ctx.base_damage`).
    pub damage: f32,
    /// Melee reach in metres.
    pub range: f32,
}
impl BehaviourAction for AttackMeleeAction {
    fn name(&self) -> &'static str {
        "AttackMelee"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        let Some(target_pos) = ctx.target_pos else {
            return ActionStatus::Failure;
        };
        let Some(dist) = ctx.distance_to_target() else {
            return ActionStatus::Failure;
        };
        if dist > self.range {
            ctx.intents.push(BehaviourIntent::MoveTo {
                destination: target_pos,
                reason: "melee_approach",
            });
            return ActionStatus::Running;
        }
        let base = if self.damage > 0.0 {
            self.damage
        } else {
            ctx.base_damage
        };
        let final_damage =
            compute_melee_damage(base, ctx.capabilities.attack_multiplier, ctx.target_armor);
        ctx.intents.push(BehaviourIntent::MeleeAttack {
            target_id: ctx.target_id,
            target_pos,
            base_damage: base,
            target_armor: ctx.target_armor,
            final_damage,
        });
        ActionStatus::Success
    }
}

/// Ranged attack mitigated strictly against `ctx.target_armor`.
#[derive(Debug, Clone, Copy)]
pub struct AttackRangedAction {
    /// Projectile material ID.
    pub projectile: MaterialId,
    /// Maximum attack range in metres.
    pub range: f32,
}
impl BehaviourAction for AttackRangedAction {
    fn name(&self) -> &'static str {
        "AttackRanged"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        let Some(target_pos) = ctx.target_pos else {
            return ActionStatus::Failure;
        };
        let Some(dist) = ctx.distance_to_target() else {
            return ActionStatus::Failure;
        };
        if dist > self.range {
            ctx.intents.push(BehaviourIntent::MoveTo {
                destination: target_pos,
                reason: "ranged_approach",
            });
            return ActionStatus::Running;
        }
        let final_damage = compute_ranged_damage(
            ctx.base_damage * 0.75,
            ctx.capabilities.attack_multiplier,
            ctx.target_armor,
        );
        ctx.intents.push(BehaviourIntent::RangedAttack {
            target_id: ctx.target_id,
            target_pos,
            projectile: self.projectile,
            target_armor: ctx.target_armor,
            final_damage,
        });
        ActionStatus::Success
    }
}

/// Returns to home nest (or explicit override position).
#[derive(Debug, Clone, Copy)]
pub struct ReturnToNestAction {
    /// Optional explicit destination overriding `ctx.home`.
    pub override_pos: Option<WorldPos>,
}
impl BehaviourAction for ReturnToNestAction {
    fn name(&self) -> &'static str {
        "ReturnToNest"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        let destination = self.override_pos.unwrap_or(ctx.home);
        if ctx.position == destination {
            return ActionStatus::Success;
        }
        ctx.intents.push(BehaviourIntent::MoveTo {
            destination,
            reason: "return_to_nest",
        });
        ActionStatus::Running
    }
}

/// Consumes vegetation/food voxels of `target_material`.
#[derive(Debug, Clone, Copy)]
pub struct EatAction {
    /// Target material ID (e.g. wood/leaf/grass/berry).
    pub target_material: MaterialId,
}
impl BehaviourAction for EatAction {
    fn name(&self) -> &'static str {
        "Eat"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        ctx.intents.push(BehaviourIntent::Eat {
            target_material: self.target_material,
        });
        ActionStatus::Success
    }
}

/// Drinks water to satisfy thirst.
#[derive(Debug, Clone, Copy)]
pub struct DrinkAction;
impl BehaviourAction for DrinkAction {
    fn name(&self) -> &'static str {
        "Drink"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        ctx.intents.push(BehaviourIntent::Drink);
        ActionStatus::Success
    }
}

/// Digs in `direction` (burrowers).
#[derive(Debug, Clone, Copy)]
pub struct DigAction {
    /// Excavation direction.
    pub direction: Direction,
}
impl BehaviourAction for DigAction {
    fn name(&self) -> &'static str {
        "Dig"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        ctx.intents.push(BehaviourIntent::Dig {
            direction: ctx.up.surface_direction(self.direction),
        });
        ActionStatus::Success
    }
}

/// Sleeps to recover fatigue.
#[derive(Debug, Clone, Copy)]
pub struct SleepAction;
impl BehaviourAction for SleepAction {
    fn name(&self) -> &'static str {
        "Sleep"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        ctx.intents.push(BehaviourIntent::Sleep);
        ActionStatus::Success
    }
}

/// Calls nearby same-species allies within `radius`.
#[derive(Debug, Clone, Copy)]
pub struct CallAlliesAction {
    /// Call radius in metres.
    pub radius: f32,
}
impl BehaviourAction for CallAlliesAction {
    fn name(&self) -> &'static str {
        "CallAllies"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        ctx.intents.push(BehaviourIntent::CallAllies {
            radius: self.radius,
        });
        ActionStatus::Success
    }
}

/// Hides near nest / ambush spot.
#[derive(Debug, Clone, Copy)]
pub struct HideAction;
impl BehaviourAction for HideAction {
    fn name(&self) -> &'static str {
        "Hide"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        ctx.intents.push(BehaviourIntent::Hide {
            cover_pos: ctx.home,
        });
        ActionStatus::Running
    }
}

/// Moves toward the nearest same-species ally (used by `swarm`).
#[derive(Debug, Clone, Copy)]
pub struct FollowNearestAllyAction;
impl BehaviourAction for FollowNearestAllyAction {
    fn name(&self) -> &'static str {
        "FollowNearestAlly"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        let Some(ally_pos) = ctx.nearest_ally_pos else {
            return ActionStatus::Failure;
        };
        ctx.intents.push(BehaviourIntent::MoveTo {
            destination: ally_pos,
            reason: "follow_ally",
        });
        ActionStatus::Running
    }
}

/// Perches at an elevated home rest point (used by `flying_scout`).
#[derive(Debug, Clone, Copy)]
pub struct PerchAction;
impl BehaviourAction for PerchAction {
    fn name(&self) -> &'static str {
        "Perch"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        ctx.intents.push(BehaviourIntent::Perch {
            perch_pos: ctx.home,
        });
        ActionStatus::Success
    }
}

// ---------------------------------------------------------------------------
// Registry containing all 8 canonical spec templates + custom DAGs
// ---------------------------------------------------------------------------

/// Registry of named trait-based [`BehaviourDag`] templates covering all 8 canonical templates
/// from `specs/04b` plus any compiled `assets/behavior_trees.toml` or custom DAGs.
#[derive(Debug, Default, Clone)]
pub struct BehaviourDagRegistry {
    dags: FxHashMap<String, BehaviourDag>,
}

impl BehaviourDagRegistry {
    /// Creates an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a registry populated with all 8 canonical trait-based DAG templates from
    /// `specs/04b`:
    /// `passive_herbivore`, `aggressive_herbivore`, `ambush_predator`, `pack_hunter`,
    /// `territorial_guardian`, `flying_scout`, `ambush_burrower`, and `swarm`.
    #[must_use]
    pub fn with_default_templates() -> Self {
        let mut reg = Self::new();
        reg.register(build_passive_herbivore_dag());
        reg.register(build_aggressive_herbivore_dag());
        reg.register(build_ambush_predator_dag());
        reg.register(build_pack_hunter_dag());
        reg.register(build_territorial_guardian_dag());
        reg.register(build_flying_scout_dag());
        reg.register(build_ambush_burrower_dag());
        reg.register(build_swarm_dag());
        reg
    }

    /// Creates a registry starting from all 8 canonical templates, then optionally overlaying
    /// compiled entries from a [`BehaviorTreeRegistry`] (`assets/behavior_trees.toml`) while
    /// keeping `ambush_predator` and `swarm` available.
    ///
    /// # Panics
    ///
    /// Panics if a registered tree cannot be compiled into a valid DAG.
    #[must_use]
    pub fn from_asset_registry(asset_trees: &BehaviorTreeRegistry) -> Self {
        let mut reg = Self::with_default_templates();
        for tree in asset_trees.iter() {
            let mut builder = BehaviourDagBuilder::new();
            let root = builder.compile_legacy_node(&tree.root);
            let dag = builder
                .build(tree.name.clone(), root)
                .unwrap_or_else(|error| panic!("invalid behaviour tree {}: {error}", tree.name));
            reg.register(dag);
        }
        reg
    }

    /// Registers or replaces a named [`BehaviourDag`].
    pub fn register(&mut self, dag: BehaviourDag) {
        self.dags.insert(dag.name.clone(), dag);
    }

    /// Looks up a registered [`BehaviourDag`] by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&BehaviourDag> {
        self.dags.get(name)
    }

    /// Number of registered templates.
    #[must_use]
    pub fn len(&self) -> usize {
        self.dags.len()
    }

    /// Returns `true` if no templates are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dags.is_empty()
    }
}

fn build_passive_herbivore_dag() -> BehaviourDag {
    let mut b = BehaviourDagBuilder::new();
    // Shared flee leaf referenced by both low-health and high-fear threat branches (true DAG!).
    let flee_action = b.action(FleeFromTargetAction);
    let low_hp = b.condition(HealthBelowCond { threshold: 0.3 });
    let scared = b.condition(FearAboveCond { threshold: 0.4 });
    let flee_low_hp = b.sequence(vec![low_hp, flee_action]);
    let flee_scared = b.sequence(vec![scared, flee_action]);

    let thirsty = b.condition(ThirstAboveCond { threshold: 0.65 });
    let drink = b.action(DrinkAction);
    let drink_seq = b.sequence(vec![thirsty, drink]);

    let hungry = b.condition(HungerAboveCond { threshold: 0.65 });
    let eat = b.action(EatAction {
        target_material: 24,
    });
    let eat_seq = b.sequence(vec![hungry, eat]);

    let wander = b.action(WanderAction { radius: 24.0 });
    let root = b.selector(vec![flee_low_hp, flee_scared, drink_seq, eat_seq, wander]);
    b.build("passive_herbivore", root)
        .expect("passive_herbivore DAG is acyclic")
}

fn build_aggressive_herbivore_dag() -> BehaviourDag {
    let mut b = BehaviourDagBuilder::new();
    // Cornered (health < 30%) -> fight back!
    let cornered_hp = b.condition(HealthBelowCond { threshold: 0.3 });
    let sees_threat = b.condition(CanSeeTargetCond);
    let melee = b.action(AttackMeleeAction {
        damage: 14.0,
        range: 2.5,
    });
    let cornered_attack = b.sequence(vec![cornered_hp, sees_threat, melee]);

    // Threat detected while healthy -> flee.
    let scared = b.condition(FearAboveCond { threshold: 0.45 });
    let flee = b.action(FleeFromTargetAction);
    let flee_seq = b.sequence(vec![scared, flee]);

    let hungry = b.condition(HungerAboveCond { threshold: 0.65 });
    let eat = b.action(EatAction {
        target_material: 24,
    });
    let eat_seq = b.sequence(vec![hungry, eat]);

    let wander = b.action(WanderAction { radius: 20.0 });
    let root = b.selector(vec![cornered_attack, flee_seq, eat_seq, wander]);
    b.build("aggressive_herbivore", root)
        .expect("aggressive_herbivore DAG is acyclic")
}

fn build_ambush_predator_dag() -> BehaviourDag {
    let mut b = BehaviourDagBuilder::new();
    let can_see = b.condition(CanSeeTargetCond);
    let in_range = b.condition(TargetInRangeCond { range_m: 3.0 });
    let melee = b.action(AttackMeleeAction {
        damage: 16.0,
        range: 3.0,
    });
    let ambush_strike = b.sequence(vec![can_see, in_range, melee]);

    let chase = b.action(ChaseTargetAction);
    let chase_seq = b.sequence(vec![can_see, chase]);

    // Hide if no target in sight (reusing shared `can_see` condition via Inverter).
    let no_target = b.inverter(can_see);
    let dark_enough = b.condition(LightLevelBelowCond { threshold: 0.75 });
    let hide = b.action(HideAction);
    let hide_seq = b.sequence(vec![no_target, dark_enough, hide]);

    let sleep = b.action(SleepAction);
    let root = b.selector(vec![ambush_strike, chase_seq, hide_seq, sleep]);
    b.build("ambush_predator", root)
        .expect("ambush_predator DAG is acyclic")
}

fn build_pack_hunter_dag() -> BehaviourDag {
    let mut b = BehaviourDagBuilder::new();
    let can_see = b.condition(CanSeeTargetCond);
    let call_allies = b.action(CallAlliesAction { radius: 18.0 });
    let in_melee = b.condition(TargetInRangeCond { range_m: 2.5 });
    let melee = b.action(AttackMeleeAction {
        damage: 10.0,
        range: 2.5,
    });
    let attack_seq = b.sequence(vec![can_see, call_allies, in_melee, melee]);

    let has_ally = b.condition(AlliesNearbyCond { min_count: 1 });
    let chase = b.action(ChaseTargetAction);
    let flank = b.action(FlankTargetAction);
    let pack_flank = b.parallel(vec![chase, flank]);
    let flank_seq = b.sequence(vec![can_see, has_ally, pack_flank]);

    let solo_chase = b.sequence(vec![can_see, call_allies, chase]);

    let can_smell = b.condition(CanSmellTrailCond);
    let track_scent = b.sequence(vec![can_smell, chase]);

    let wander = b.action(WanderAction { radius: 28.0 });
    let root = b.selector(vec![attack_seq, flank_seq, solo_chase, track_scent, wander]);
    b.build("pack_hunter", root)
        .expect("pack_hunter DAG is acyclic")
}

fn build_territorial_guardian_dag() -> BehaviourDag {
    let mut b = BehaviourDagBuilder::new();
    let can_see = b.condition(CanSeeTargetCond);
    let melee = b.action(AttackMeleeAction {
        damage: 24.0,
        range: 2.8,
    });
    let defend = b.sequence(vec![can_see, melee]);

    let patrol = b.action(PatrolAction {
        waypoints: vec![
            WorldPos { x: -8, y: 0, z: -8 },
            WorldPos { x: 8, y: 0, z: -8 },
            WorldPos { x: 8, y: 0, z: 8 },
            WorldPos { x: -8, y: 0, z: 8 },
        ],
    });
    let near_nest = b.condition(NearNestCond { radius: 14.0 });
    let patrol_seq = b.sequence(vec![near_nest, patrol]);

    let sleep = b.action(SleepAction);
    let root = b.selector(vec![defend, patrol_seq, sleep]);
    b.build("territorial_guardian", root)
        .expect("territorial_guardian DAG is acyclic")
}

fn build_flying_scout_dag() -> BehaviourDag {
    let mut b = BehaviourDagBuilder::new();
    let damaged = b.condition(HealthBelowCond { threshold: 0.35 });
    let flee = b.action(FleeFromTargetAction);
    let flee_seq = b.sequence(vec![damaged, flee]);

    let can_see = b.condition(CanSeeTargetCond);
    let dive_ranged = b.action(AttackRangedAction {
        projectile: 4,
        range: 18.0,
    });
    let engage_seq = b.sequence(vec![can_see, dive_ranged]);

    let is_night = b.condition(IsNighttimeCond);
    let perch = b.action(PerchAction);
    let perch_seq = b.sequence(vec![is_night, perch]);

    let patrol = b.action(PatrolAction {
        waypoints: vec![
            WorldPos { x: 0, y: 12, z: 0 },
            WorldPos {
                x: 24,
                y: 18,
                z: 24,
            },
        ],
    });
    let root = b.selector(vec![flee_seq, engage_seq, perch_seq, patrol]);
    b.build("flying_scout", root)
        .expect("flying_scout DAG is acyclic")
}

fn build_ambush_burrower_dag() -> BehaviourDag {
    let mut b = BehaviourDagBuilder::new();
    let damaged = b.condition(HealthBelowCond { threshold: 0.25 });
    let dig_down = b.action(DigAction {
        direction: Direction::NegY,
    });
    let hide = b.action(HideAction);
    let retreat_seq = b.sequence(vec![damaged, dig_down, hide]);

    let hears = b.condition(CanHearTargetCond);
    let dig_up = b.action(DigAction {
        direction: Direction::PosY,
    });
    let emerge_attack = b.action(AttackMeleeAction {
        damage: 22.0,
        range: 3.0,
    });
    let ambush_seq = b.sequence(vec![hears, dig_up, emerge_attack]);

    let root = b.selector(vec![retreat_seq, ambush_seq, hide]);
    b.build("ambush_burrower", root)
        .expect("ambush_burrower DAG is acyclic")
}

fn build_swarm_dag() -> BehaviourDag {
    let mut b = BehaviourDagBuilder::new();
    // Parallel: follow nearest ally + attack nearest target + flee if alone (specs/04b).
    let has_ally = b.condition(AlliesNearbyCond { min_count: 1 });
    let follow_ally = b.action(FollowNearestAllyAction);
    let flock_branch = b.sequence(vec![has_ally, follow_ally]);

    let can_see = b.condition(CanSeeTargetCond);
    let attack = b.action(AttackMeleeAction {
        damage: 6.0,
        range: 2.0,
    });
    let attack_branch = b.sequence(vec![has_ally, can_see, attack]);

    let alone = b.inverter(has_ally);
    let flee = b.action(FleeFromTargetAction);
    let flee_if_alone = b.sequence(vec![alone, flee]);

    let root = b.parallel(vec![flock_branch, attack_branch, flee_if_alone]);
    b.build("swarm", root).expect("swarm DAG is acyclic")
}
