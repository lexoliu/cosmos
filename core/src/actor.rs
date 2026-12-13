use bitcode::{Decode, Encode};
use serde::{Deserialize, Serialize};

use crate::coord::WorldPos;
use crate::direction::Direction;
use crate::voxel::Voxel;

/// Discrete voxel pose of a world actor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct ActorPose {
    /// Current voxel position in metres.
    pub position: WorldPos,
    /// Cardinal facing direction.
    pub facing: Direction,
    /// Eye height above `position` in metres.
    pub eye_height: f32,
}

/// Locomotion capabilities of an actor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct MovementProfile {
    /// Nominal travel speed in `m/s`.
    pub speed: f32,
    /// Whether the actor can move between voxels.
    pub can_translate: bool,
    /// Whether the actor can traverse solid-occupied voxels.
    pub can_step_over_solids: bool,
}

/// Sensory and reach ranges of an actor in metres.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct SensorProfile {
    /// Maximum line-of-sight range in metres.
    pub sight_range: f32,
    /// Maximum interaction reach in metres.
    pub interaction_range: f32,
}

/// Combined movement and sensory capabilities of an actor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct ActorProfile {
    /// Movement parameters.
    pub movement: MovementProfile,
    /// Sensory and reach parameters.
    pub sensors: SensorProfile,
}

/// Result of attempting a single-voxel actor step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoveOutcome {
    /// Actor stepped onto the destination voxel.
    Moved(WorldPos),
    /// Destination voxel was obstructed by a non-vacuum material.
    Blocked(WorldPos),
    /// Actor movement profile forbids translation.
    Immobile,
}

/// Result of a voxel line-of-sight ray check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SightLine {
    /// Whether `target` is visible from the actor's position.
    pub visible: bool,
    /// First blocking voxel or out-of-range target position, if occluded.
    pub obstructed_at: Option<WorldPos>,
}

/// Read-only voxel grid interface used by actor movement and sight queries.
pub trait VoxelView {
    /// Returns the voxel state at global coordinate `pos`.
    fn voxel_at(&self, pos: WorldPos) -> Voxel;
}

/// Common state and capability contract shared by players, creatures, and machines.
pub trait WorldActor {
    /// Returns the actor's current [`ActorPose`].
    fn pose(&self) -> ActorPose;
    /// Updates the actor's [`ActorPose`].
    fn set_pose(&mut self, pose: ActorPose);
    /// Returns the actor's [`ActorProfile`].
    fn profile(&self) -> ActorProfile;
}

/// Attempts to move `actor` by one voxel in `direction` against `world`.
#[must_use]
pub fn try_move_actor<A: WorldActor, W: VoxelView>(
    actor: &mut A,
    world: &W,
    direction: Direction,
) -> MoveOutcome {
    let profile = actor.profile();
    if !profile.movement.can_translate {
        return MoveOutcome::Immobile;
    }
    let pose = actor.pose();
    let (dx, dy, dz) = direction.offset();
    let next = WorldPos {
        x: pose.position.x + i64::from(dx),
        y: pose.position.y + i64::from(dy),
        z: pose.position.z + i64::from(dz),
    };
    let target = world.voxel_at(next);
    if target.material != 0 && !profile.movement.can_step_over_solids {
        return MoveOutcome::Blocked(next);
    }
    actor.set_pose(ActorPose {
        position: next,
        facing: direction,
        ..pose
    });
    MoveOutcome::Moved(next)
}

/// Returns `true` if `target` lies within `actor`'s Euclidean interaction range.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "relative voxel deltas fit accurately within f32 interaction range"
)]
pub fn can_interact_with<A: WorldActor>(actor: &A, target: WorldPos) -> bool {
    let pose = actor.pose();
    let dx = (pose.position.x - target.x) as f32;
    let dy = (pose.position.y - target.y) as f32;
    let dz = (pose.position.z - target.z) as f32;
    let distance = dx.mul_add(dx, dy.mul_add(dy, dz * dz)).sqrt();
    distance <= actor.profile().sensors.interaction_range
}

/// Checks whether `actor` has an unobstructed voxel line of sight to `target`.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "squared voxel delta fits accurately within f32 sight range"
)]
pub fn can_see_target<A: WorldActor, W: VoxelView>(
    actor: &A,
    world: &W,
    target: WorldPos,
) -> SightLine {
    let pose = actor.pose();
    let dx = target.x - pose.position.x;
    let dy = target.y - pose.position.y;
    let dz = target.z - pose.position.z;
    let max_component = dx.abs().max(dy.abs()).max(dz.abs());
    let distance = ((dx * dx + dy * dy + dz * dz) as f32).sqrt();
    if distance > actor.profile().sensors.sight_range {
        return SightLine {
            visible: false,
            obstructed_at: Some(target),
        };
    }
    if max_component == 0 {
        return SightLine {
            visible: true,
            obstructed_at: None,
        };
    }
    for step in 1..=max_component {
        let sample = WorldPos {
            x: pose.position.x + dx * step / max_component,
            y: pose.position.y + dy * step / max_component,
            z: pose.position.z + dz * step / max_component,
        };
        if sample == target {
            break;
        }
        if world.voxel_at(sample).material != 0 {
            return SightLine {
                visible: false,
                obstructed_at: Some(sample),
            };
        }
    }
    SightLine {
        visible: true,
        obstructed_at: None,
    }
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashMap;

    use super::{
        ActorPose, ActorProfile, MoveOutcome, MovementProfile, SensorProfile, VoxelView,
        WorldActor, can_interact_with, can_see_target, try_move_actor,
    };
    use crate::coord::WorldPos;
    use crate::direction::Direction;
    use crate::voxel::Voxel;

    #[derive(Debug, Default)]
    struct TestWorld {
        voxels: FxHashMap<WorldPos, Voxel>,
    }

    impl VoxelView for TestWorld {
        fn voxel_at(&self, pos: WorldPos) -> Voxel {
            self.voxels.get(&pos).copied().unwrap_or(Voxel::VACUUM)
        }
    }

    #[derive(Debug, Clone, Copy)]
    struct TestActor {
        pose: ActorPose,
        profile: ActorProfile,
    }

    impl WorldActor for TestActor {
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

    fn actor(can_translate: bool, sight_range: f32) -> TestActor {
        TestActor {
            pose: ActorPose {
                position: WorldPos { x: 0, y: 0, z: 0 },
                facing: Direction::PosX,
                eye_height: 1.6,
            },
            profile: ActorProfile {
                movement: MovementProfile {
                    speed: 1.0,
                    can_translate,
                    can_step_over_solids: false,
                },
                sensors: SensorProfile {
                    sight_range,
                    interaction_range: 2.5,
                },
            },
        }
    }

    #[test]
    fn player_creature_and_machine_share_move_see_interact_contract() {
        let mut player = actor(true, 10.0);
        let mut creature = actor(true, 8.0);
        let mut machine = actor(false, 6.0);
        let mut world = TestWorld::default();
        world
            .voxels
            .insert(WorldPos { x: 3, y: 0, z: 0 }, Voxel::solid(1));

        assert_eq!(
            try_move_actor(&mut player, &world, Direction::PosX),
            MoveOutcome::Moved(WorldPos { x: 1, y: 0, z: 0 })
        );
        assert_eq!(
            try_move_actor(&mut creature, &world, Direction::PosX),
            MoveOutcome::Moved(WorldPos { x: 1, y: 0, z: 0 })
        );
        assert_eq!(
            try_move_actor(&mut machine, &world, Direction::PosX),
            MoveOutcome::Immobile
        );
        assert!(can_interact_with(&player, WorldPos { x: 2, y: 0, z: 0 }));
        assert!(can_see_target(&machine, &world, WorldPos { x: 2, y: 0, z: 0 }).visible);
        assert!(!can_see_target(&player, &world, WorldPos { x: 5, y: 0, z: 0 }).visible);
    }
}
