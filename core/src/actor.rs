use bitcode::{Decode, Encode};
use serde::{Deserialize, Serialize};

use crate::coord::WorldPos;
use crate::direction::Direction;
use crate::voxel::Voxel;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct ActorPose {
    pub position: WorldPos,
    pub facing: Direction,
    pub eye_height: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct MovementProfile {
    pub speed: f32,
    pub can_translate: bool,
    pub can_step_over_solids: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct SensorProfile {
    pub sight_range: f32,
    pub interaction_range: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct ActorProfile {
    pub movement: MovementProfile,
    pub sensors: SensorProfile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoveOutcome {
    Moved(WorldPos),
    Blocked(WorldPos),
    Immobile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SightLine {
    pub visible: bool,
    pub obstructed_at: Option<WorldPos>,
}

pub trait VoxelView {
    fn voxel_at(&self, pos: WorldPos) -> Voxel;
}

pub trait WorldActor {
    fn pose(&self) -> ActorPose;
    fn set_pose(&mut self, pose: ActorPose);
    fn profile(&self) -> ActorProfile;
}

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

#[must_use]
pub fn can_interact_with<A: WorldActor>(actor: &A, target: WorldPos) -> bool {
    let pose = actor.pose();
    let dx = (pose.position.x - target.x) as f32;
    let dy = (pose.position.y - target.y) as f32;
    let dz = (pose.position.z - target.z) as f32;
    let distance = (dx * dx + dy * dy + dz * dz).sqrt();
    distance <= actor.profile().sensors.interaction_range
}

#[must_use]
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
        world.voxels.insert(
            WorldPos { x: 3, y: 0, z: 0 },
            Voxel {
                material: 1,
                ..Voxel::VACUUM
            },
        );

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
