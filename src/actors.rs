use cosmos_core::actor::{
    ActorPose, ActorProfile, MoveOutcome, MovementProfile, SensorProfile, VoxelView, WorldActor,
    try_move_actor,
};
use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::item::ItemStack;
use cosmos_core::voxel::MaterialId;

/// Unique runtime identifier for an actor.
pub type ActorId = u64;

/// Health and material state of a single anatomical body part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BodyPartState {
    /// Current hit points remaining for this body part.
    pub health: u16,
    /// Material identifier representing the body part's composition.
    pub material: MaterialId,
}

/// Collection of body-part states for a humanoid player actor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlayerBodyParts {
    /// Head body part.
    pub head: BodyPartState,
    /// Torso body part.
    pub torso: BodyPartState,
    /// Left arm body part.
    pub left_arm: BodyPartState,
    /// Right arm body part.
    pub right_arm: BodyPartState,
    /// Left leg body part.
    pub left_leg: BodyPartState,
    /// Right leg body part.
    pub right_leg: BodyPartState,
}

/// Active locomotion flags and stamina for a player actor.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct MovementState {
    /// Whether the actor is standing on solid ground.
    pub grounded: bool,
    /// Whether the actor is swimming in liquid.
    pub swimming: bool,
    /// Whether the actor is climbing a surface.
    pub climbing: bool,
    /// Whether the actor is in zero-gravity flight.
    pub zero_g: bool,
    /// Remaining sprint stamina in `[0.0, 1.0]`.
    pub sprint_stamina: f32,
}

/// Full runtime actor state for the local or remote player.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerActorState {
    /// Current world pose.
    pub pose: ActorPose,
    /// Movement and sensor capabilities.
    pub profile: ActorProfile,
    /// Per-limb health and materials.
    pub body: PlayerBodyParts,
    /// Active locomotion flags and stamina.
    pub movement: MovementState,
}

/// Runtime actor state for a stationary world machine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MachineActorState {
    /// Current world pose.
    pub pose: ActorPose,
    /// Movement and sensor capabilities.
    pub profile: ActorProfile,
    /// Primary voxel material identifier.
    pub material: MaterialId,
}

/// Runtime actor state for a creature or fauna entity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CreatureActorState {
    /// Current world pose.
    pub pose: ActorPose,
    /// Movement and sensor capabilities.
    pub profile: ActorProfile,
    /// Primary voxel material identifier.
    pub material: MaterialId,
}

/// Operating mode of an autonomous robot actor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RobotMode {
    /// Robot is stationary and awaiting orders.
    Idle,
    /// Robot mines resources and transports them to smelters.
    MineAndSmelt,
}

/// Runtime actor state for an autonomous robot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RobotActorState {
    /// Unique actor identifier.
    pub id: ActorId,
    /// Current world pose.
    pub pose: ActorPose,
    /// Movement and sensor capabilities.
    pub profile: ActorProfile,
    /// Primary voxel material identifier.
    pub material: MaterialId,
    /// Item stack currently carried by the robot, if any.
    pub carried: Option<ItemStack>,
    /// Current operating mode.
    pub mode: RobotMode,
    /// Cumulative number of voxels traversed.
    pub traveled_voxels: u64,
}

impl PlayerActorState {
    /// Create a player actor standing at `position` with default health and full stamina.
    #[must_use]
    pub const fn new(position: WorldPos) -> Self {
        Self {
            pose: ActorPose {
                position,
                facing: Direction::PosZ,
                eye_height: crate::player::EYE_HEIGHT,
            },
            profile: player_profile(),
            body: PlayerBodyParts {
                head: BodyPartState {
                    health: 100,
                    material: 0,
                },
                torso: BodyPartState {
                    health: 100,
                    material: 0,
                },
                left_arm: BodyPartState {
                    health: 100,
                    material: 0,
                },
                right_arm: BodyPartState {
                    health: 100,
                    material: 0,
                },
                left_leg: BodyPartState {
                    health: 100,
                    material: 0,
                },
                right_leg: BodyPartState {
                    health: 100,
                    material: 0,
                },
            },
            movement: MovementState {
                grounded: true,
                swimming: false,
                climbing: false,
                zero_g: false,
                sprint_stamina: 1.0,
            },
        }
    }
}

impl MachineActorState {
    /// Create a machine actor placed at `position` with `material`.
    #[must_use]
    pub const fn new(position: WorldPos, material: MaterialId) -> Self {
        Self {
            pose: ActorPose {
                position,
                facing: Direction::PosZ,
                eye_height: 0.5,
            },
            profile: machine_profile(),
            material,
        }
    }
}

impl CreatureActorState {
    /// Create a creature actor at `position` with the given material, movement speed, and sight range.
    #[must_use]
    pub const fn new(
        position: WorldPos,
        material: MaterialId,
        speed: f32,
        sight_range: f32,
    ) -> Self {
        Self {
            pose: ActorPose {
                position,
                facing: Direction::PosZ,
                eye_height: 1.0,
            },
            profile: creature_profile(speed, sight_range),
            material,
        }
    }
}

impl RobotActorState {
    /// Create a robot actor with `id`, starting `position`, and `material`.
    #[must_use]
    pub const fn new(id: ActorId, position: WorldPos, material: MaterialId) -> Self {
        Self {
            id,
            pose: ActorPose {
                position,
                facing: Direction::PosZ,
                eye_height: 1.0,
            },
            profile: robot_profile(),
            material,
            carried: None,
            mode: RobotMode::MineAndSmelt,
            traveled_voxels: 0,
        }
    }

    /// Return `true` when the robot is not carrying an item stack.
    #[must_use]
    pub const fn cargo_empty(&self) -> bool {
        self.carried.is_none()
    }
}

impl WorldActor for PlayerActorState {
    fn pose(&self) -> ActorPose {
        self.pose
    }

    fn set_pose(&mut self, pose: ActorPose) {
        self.pose = pose;
    }

    fn profile(&self) -> ActorProfile {
        self.profile
    }
}

impl WorldActor for MachineActorState {
    fn pose(&self) -> ActorPose {
        self.pose
    }

    fn set_pose(&mut self, pose: ActorPose) {
        self.pose = pose;
    }

    fn profile(&self) -> ActorProfile {
        self.profile
    }
}

impl WorldActor for CreatureActorState {
    fn pose(&self) -> ActorPose {
        self.pose
    }

    fn set_pose(&mut self, pose: ActorPose) {
        self.pose = pose;
    }

    fn profile(&self) -> ActorProfile {
        self.profile
    }
}

impl WorldActor for RobotActorState {
    fn pose(&self) -> ActorPose {
        self.pose
    }

    fn set_pose(&mut self, pose: ActorPose) {
        self.pose = pose;
    }

    fn profile(&self) -> ActorProfile {
        self.profile
    }
}

/// Return the default movement and sensor profile for player actors.
#[must_use]
pub const fn player_profile() -> ActorProfile {
    ActorProfile {
        movement: MovementProfile {
            speed: 4.5,
            can_translate: true,
            can_step_over_solids: true,
        },
        sensors: SensorProfile {
            sight_range: 96.0,
            interaction_range: 4.0,
        },
    }
}

/// Return the default movement and sensor profile for machine actors.
#[must_use]
pub const fn machine_profile() -> ActorProfile {
    ActorProfile {
        movement: MovementProfile {
            speed: 0.0,
            can_translate: false,
            can_step_over_solids: false,
        },
        sensors: SensorProfile {
            sight_range: 8.0,
            interaction_range: 2.0,
        },
    }
}

/// Build a creature actor profile with the specified speed and sight range.
#[must_use]
pub const fn creature_profile(speed: f32, sight_range: f32) -> ActorProfile {
    ActorProfile {
        movement: MovementProfile {
            speed,
            can_translate: true,
            can_step_over_solids: false,
        },
        sensors: SensorProfile {
            sight_range,
            interaction_range: 2.5,
        },
    }
}

/// Return the default movement and sensor profile for robot actors.
#[must_use]
pub const fn robot_profile() -> ActorProfile {
    ActorProfile {
        movement: MovementProfile {
            speed: 2.5,
            can_translate: true,
            can_step_over_solids: false,
        },
        sensors: SensorProfile {
            sight_range: 48.0,
            interaction_range: 2.5,
        },
    }
}

/// Attempt to step `actor` one voxel towards `target`, trying ranked candidate axes.
#[must_use]
pub fn step_actor_towards<A: WorldActor, W: VoxelView>(
    actor: &mut A,
    world: &W,
    target: WorldPos,
) -> MoveOutcome {
    let origin = actor.pose().position;
    let candidates = candidate_directions(origin, target);
    if candidates.is_empty() {
        return MoveOutcome::Blocked(origin);
    }
    for direction in candidates {
        let outcome = try_move_actor(actor, world, direction);
        if matches!(outcome, MoveOutcome::Moved(_)) {
            return outcome;
        }
    }
    MoveOutcome::Blocked(origin)
}

/// Rank non-zero cardinal directions from `origin` towards `target` by descending axis distance.
#[must_use]
pub fn candidate_directions(origin: WorldPos, target: WorldPos) -> Vec<Direction> {
    let dx = target.x - origin.x;
    let dy = target.y - origin.y;
    let dz = target.z - origin.z;
    let mut ranked = [
        (
            dx.abs(),
            axis_direction(dx, Direction::PosX, Direction::NegX),
        ),
        (
            dy.abs(),
            axis_direction(dy, Direction::PosY, Direction::NegY),
        ),
        (
            dz.abs(),
            axis_direction(dz, Direction::PosZ, Direction::NegZ),
        ),
    ]
    .into_iter()
    .filter_map(|(magnitude, direction)| direction.map(|direction| (magnitude, direction)))
    .collect::<Vec<_>>();
    ranked.sort_by_key(|(magnitude, _)| std::cmp::Reverse(*magnitude));
    ranked.into_iter().map(|(_, direction)| direction).collect()
}

#[must_use]
const fn axis_direction(delta: i64, positive: Direction, negative: Direction) -> Option<Direction> {
    match delta {
        1.. => Some(positive),
        ..=-1 => Some(negative),
        0 => None,
    }
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashMap;

    use cosmos_core::actor::{
        MoveOutcome, VoxelView, WorldActor, can_interact_with, can_see_target, try_move_actor,
    };
    use cosmos_core::coord::WorldPos;
    use cosmos_core::direction::Direction;
    use cosmos_core::voxel::Voxel;

    use super::{MachineActorState, PlayerActorState, RobotActorState, step_actor_towards};

    #[derive(Debug, Default)]
    struct TestWorld {
        voxels: FxHashMap<WorldPos, Voxel>,
    }

    impl VoxelView for TestWorld {
        fn voxel_at(&self, pos: WorldPos) -> Voxel {
            self.voxels.get(&pos).copied().unwrap_or(Voxel::VACUUM)
        }
    }

    #[test]
    fn runtime_wrappers_share_the_core_actor_contract() {
        let mut world = TestWorld::default();
        world
            .voxels
            .insert(WorldPos { x: 2, y: 0, z: 0 }, Voxel::solid(1));
        let mut player = PlayerActorState::new(WorldPos { x: 0, y: 0, z: 0 });
        let mut robot = RobotActorState::new(7, WorldPos { x: 0, y: 0, z: 1 }, 9);
        let mut machine = MachineActorState::new(WorldPos { x: 0, y: 0, z: 2 }, 6);

        assert_eq!(
            try_move_actor(&mut player, &world, Direction::PosX),
            MoveOutcome::Moved(WorldPos { x: 1, y: 0, z: 0 })
        );
        assert_eq!(
            step_actor_towards(&mut robot, &world, WorldPos { x: 3, y: 0, z: 1 }),
            MoveOutcome::Moved(WorldPos { x: 1, y: 0, z: 1 })
        );
        assert_eq!(
            try_move_actor(&mut machine, &world, Direction::PosX),
            MoveOutcome::Immobile
        );
        assert!(can_interact_with(&player, WorldPos { x: 3, y: 0, z: 0 }));
        assert!(can_see_target(&robot, &world, WorldPos { x: 1, y: 0, z: 1 }).visible);
        assert!(!can_see_target(&player, &world, WorldPos { x: 5, y: 0, z: 0 }).visible);
        assert_eq!(machine.pose().position, WorldPos { x: 0, y: 0, z: 2 });
    }
}
