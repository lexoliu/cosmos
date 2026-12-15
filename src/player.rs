//! Continuous player body.
//!
//! Movement used to be a single voxel per key press, snapped to one of four
//! compass directions: `CameraState::direction` rounded yaw to the nearest
//! axis, so walking forward moved you along whichever axis you happened to be
//! closest to facing rather than where you were looking. There was no gravity,
//! no jumping and no collision response beyond "is the destination voxel
//! solid". That is the single biggest reason the game does not feel playable.
//!
//! This body integrates velocity every frame, walks in the direction the camera
//! is actually pointing, falls, jumps, and slides along walls.
//!
//! The position is split into an integer voxel and a fraction in `[0, 1)`
//! rather than kept as one float triple. On a planet kilometres across an f32
//! world coordinate runs out of mantissa long before it runs out of range, and
//! the renderer already works in camera-relative space for the same reason.

use cosmos_core::coord::WorldPos;
use cosmos_voxel::VoxelWorld;
use glam::Vec3;

/// Player collision box, in voxels (= metres).
const HALF_WIDTH: f32 = 0.3;
const HEIGHT: f32 = 1.8;
/// Eye offset above the feet.
const EYE_HEIGHT: f32 = 1.62;

const GRAVITY: f32 = -24.0;
const WALK_SPEED: f32 = 4.8;
const SPRINT_SPEED: f32 = 6.8;
const JUMP_SPEED: f32 = 8.4;
/// Creative flight speeds and response (SI m/s and m/s²).
const FLY_SPEED: f32 = 10.8;
const FLY_SPRINT_SPEED: f32 = 18.0;
const FLY_VERTICAL_SPEED: f32 = 8.4;
const FLY_VERTICAL_SPRINT_SPEED: f32 = 13.5;
const FLY_ACCEL: f32 = 28.0;
/// Terminal fall speed, so a long drop cannot tunnel through a floor between
/// two frames.
const MAX_FALL_SPEED: f32 = 48.0;
/// How quickly horizontal velocity reaches the requested speed. Ground has
/// grip; air does not, which is what makes a jump keep its momentum.
const GROUND_ACCEL: f32 = 38.0;
const AIR_ACCEL: f32 = 6.0;
/// Largest step a single integration may take, in voxels. A frame longer than
/// this is split, so a stall cannot move the body through a wall.
const MAX_SUBSTEP: f32 = 0.25;
/// How far the body may be lifted in one frame to escape terrain it is inside.
/// Generous enough to clear a chunk that streamed in around it.
const MAX_DEPENETRATION_LIFT: u32 = 48;
/// How far up a spawn point may be lifted to find clear space, in voxels.
/// Comfortably more than the terrain noise amplitude of any shipped planet.
const MAX_SPAWN_LIFT: u32 = 64;
/// Bisection steps used to find the contact point against a blocking voxel.
/// Twelve halvings of a step no larger than `MAX_SUBSTEP` resolve contact to
/// well under a tenth of a millimetre.
const CONTACT_BISECTION_STEPS: u32 = 12;

/// What the player is asking the body to do this frame.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MoveIntent {
    /// Forward/back along the camera's heading, in `[-1, 1]`.
    pub forward: f32,
    /// Right/left across the camera's heading, in `[-1, 1]`.
    pub right: f32,
    /// Whether the jump / ascend control is held.
    pub jump: bool,
    /// Whether the crouch / descend control is held.
    pub crouch: bool,
    /// Whether the sprint / fast-flight control is held.
    pub sprint: bool,
    /// Camera heading in radians, matching `CameraState::yaw_radians`.
    pub yaw: f32,
}

impl MoveIntent {
    /// Requested horizontal velocity in world space at `speed` metres per second.
    ///
    /// Yaw is used in full rather than rounded to an axis, which is the whole
    /// point: the player walks where the camera looks.
    fn desired_velocity(self, speed: f32) -> Vec3 {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        // Matches `forward_dir` in common/camera.wgsl with pitch removed.
        let forward = Vec3::new(sin_yaw, 0.0, -cos_yaw);
        let right = Vec3::new(cos_yaw, 0.0, sin_yaw);
        let requested = forward * self.forward + right * self.right;
        let length = requested.length();
        if length <= f32::EPSILON {
            return Vec3::ZERO;
        }
        // Normalise so moving diagonally is not faster than moving straight.
        requested / length * speed * length.min(1.0)
    }
}

/// A player as a moving box in the voxel world.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerBody {
    /// Voxel the feet are in. The fractional part lives in `offset`.
    voxel: WorldPos,
    /// Feet position within `voxel`, each component in `[0, 1)`.
    offset: Vec3,
    velocity: Vec3,
    on_ground: bool,
    /// Whether Creative-mode free flight is currently engaged.
    flying: bool,
}

impl PlayerBody {
    /// Stand a body in the middle of `spawn`, without checking the world.
    #[must_use]
    pub const fn spawn_at(spawn: WorldPos) -> Self {
        Self {
            voxel: spawn,
            offset: Vec3::new(0.5, 0.0, 0.5),
            velocity: Vec3::ZERO,
            on_ground: false,
            flying: false,
        }
    }

    /// Stand a body at `spawn`, lifting it clear if that point is inside
    /// terrain.
    ///
    /// A planet's declared spawn point sits at a fixed altitude while the
    /// surface under it moves with the terrain noise, so it can land inside
    /// rock. That did not matter when the player had no body; now it does — a
    /// body that starts embedded is blocked on every axis and can never move
    /// again. Anything left above the ground simply falls.
    #[must_use]
    pub fn spawn_on_surface(world: &VoxelWorld, spawn: WorldPos) -> Self {
        let mut body = Self::spawn_at(spawn);
        for _ in 0..MAX_SPAWN_LIFT {
            if !intersects_solid(world, body.voxel, body.offset) {
                return body;
            }
            body.voxel.y += 1;
        }
        // Nothing clear within the search range: leave the body at the top of
        // it rather than embedded at the bottom, so the player can still move.
        body
    }

    /// The voxel the feet occupy. This is what gameplay treats as the player's
    /// position: interaction range, scent trails and achievements all work in
    /// whole voxels.
    #[must_use]
    pub const fn voxel(self) -> WorldPos {
        self.voxel
    }

    /// Eye position, split the way the renderer wants it: an integer voxel and
    /// a sub-voxel offset.
    #[must_use]
    pub fn eye(self) -> (WorldPos, Vec3) {
        (
            self.voxel,
            Vec3::new(self.offset.x, self.offset.y + EYE_HEIGHT, self.offset.z),
        )
    }

    /// Whether Creative free flight is currently active.
    #[must_use]
    pub const fn is_flying(self) -> bool {
        self.flying
    }

    /// Enables or disables Creative free flight.
    pub const fn set_flying(&mut self, flying: bool) {
        self.flying = flying;
        if flying {
            self.on_ground = false;
            self.velocity.y = self.velocity.y.max(0.0);
        }
    }

    /// Toggles Creative free flight and returns the updated state.
    pub const fn toggle_flying(&mut self) -> bool {
        let next = !self.flying;
        self.set_flying(next);
        next
    }

    /// Advance by `dt` seconds.
    ///
    /// # Panics
    ///
    /// If `dt` is negative or not finite. A bad timestep would move the body
    /// an arbitrary distance, which is worth stopping at rather than absorbing.
    pub fn step(&mut self, world: &VoxelWorld, intent: MoveIntent, dt: f32) {
        assert!(dt >= 0.0 && dt.is_finite(), "timestep must be finite: {dt}");
        if dt == 0.0 {
            return;
        }
        // Long frames are split so the body can never cross a wall in one
        // integration, which is the classic way a player ends up inside terrain.
        let steps = (dt / MAX_SUBSTEP).ceil().max(1.0);
        let sub_dt = dt / steps;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let step_count = steps as u32;
        for _ in 0..step_count {
            self.integrate(world, intent, sub_dt);
        }
    }

    fn integrate(&mut self, world: &VoxelWorld, intent: MoveIntent, dt: f32) {
        self.resolve_penetration(world);
        if self.flying {
            let horiz_speed = if intent.sprint {
                FLY_SPRINT_SPEED
            } else {
                FLY_SPEED
            };
            let vert_speed = if intent.sprint {
                FLY_VERTICAL_SPRINT_SPEED
            } else {
                FLY_VERTICAL_SPEED
            };
            let desired_horiz = intent.desired_velocity(horiz_speed);
            let vertical_input =
                f32::from(u8::from(intent.jump)) - f32::from(u8::from(intent.crouch));
            let desired = Vec3::new(
                desired_horiz.x,
                vertical_input * vert_speed,
                desired_horiz.z,
            );
            let blend = (FLY_ACCEL * dt).min(1.0);
            self.velocity += (desired - self.velocity) * blend;

            self.move_axis(world, Vec3::X, self.velocity.x * dt);
            let vertical = self.velocity.y * dt;
            let hit_vertical = self.move_axis(world, Vec3::Y, vertical);
            if hit_vertical {
                if vertical < 0.0 {
                    // Touching down while descending exits flight cleanly.
                    self.flying = false;
                    self.on_ground = true;
                }
                self.velocity.y = 0.0;
            } else {
                self.on_ground = false;
            }
            self.move_axis(world, Vec3::Z, self.velocity.z * dt);
            return;
        }

        let ground_speed = if intent.sprint {
            SPRINT_SPEED
        } else {
            WALK_SPEED
        };
        let desired = intent.desired_velocity(ground_speed);
        let accel = if self.on_ground {
            GROUND_ACCEL
        } else {
            AIR_ACCEL
        };
        let blend = (accel * dt).min(1.0);
        self.velocity.x = (desired.x - self.velocity.x).mul_add(blend, self.velocity.x);
        self.velocity.z = (desired.z - self.velocity.z).mul_add(blend, self.velocity.z);

        if intent.jump && self.on_ground {
            self.velocity.y = JUMP_SPEED;
            self.on_ground = false;
        }

        self.velocity.y = GRAVITY.mul_add(dt, self.velocity.y).max(-MAX_FALL_SPEED);

        // Axis at a time, so a body that cannot move along one axis still
        // slides along the others instead of stopping dead against a wall.
        self.move_axis(world, Vec3::X, self.velocity.x * dt);
        let vertical = self.velocity.y * dt;
        let hit_vertical = self.move_axis(world, Vec3::Y, vertical);
        if hit_vertical {
            self.on_ground = vertical < 0.0;
            self.velocity.y = 0.0;
        } else if vertical < 0.0 {
            self.on_ground = false;
        }
        self.move_axis(world, Vec3::Z, self.velocity.z * dt);
    }

    /// Lift the body out of any terrain it is already inside.
    ///
    /// Every axis of movement is resolved by bisecting between "here" and
    /// "there", which assumes "here" is clear. A body that starts a frame
    /// embedded has no clear starting point, so every axis reports blocked and
    /// it can never move again — it is stuck for the rest of the session.
    ///
    /// It can end up embedded through no fault of its own: terrain streams in
    /// underneath it, a chunk it was standing in is edited, or it spawns before
    /// the ground below has loaded and lands inside what arrives. Lifting is
    /// the only recovery, and it has to happen before anything else each frame.
    fn resolve_penetration(&mut self, world: &VoxelWorld) {
        if !intersects_solid(world, self.voxel, self.offset) {
            return;
        }
        for _ in 0..MAX_DEPENETRATION_LIFT {
            self.voxel.y += 1;
            if !intersects_solid(world, self.voxel, self.offset) {
                // Whatever downward speed it had was accumulated inside solid
                // matter and is not worth carrying out.
                self.velocity.y = self.velocity.y.max(0.0);
                self.on_ground = true;
                return;
            }
        }
    }

    /// Move along one axis, stopping against the first solid voxel. Returns
    /// whether the move was blocked.
    fn move_axis(&mut self, world: &VoxelWorld, axis: Vec3, distance: f32) -> bool {
        if distance == 0.0 {
            return false;
        }
        let (moved_voxel, moved_offset) = normalise(self.voxel, self.offset + axis * distance);
        if !intersects_solid(world, moved_voxel, moved_offset) {
            self.voxel = moved_voxel;
            self.offset = moved_offset;
            return false;
        }

        // Blocked. Bisect for the furthest distance that still clears, rather
        // than rejecting the move outright, so walking into a wall leaves the
        // body flush against it and sliding stays smooth.
        //
        // Snapping the body's centre to the voxel grid instead — the obvious
        // shortcut — is wrong: contact happens where the box's leading *face*
        // meets the wall, which is HALF_WIDTH short of that, and the shortcut
        // walks the body into the wall by exactly that margin.
        let mut clear = 0.0;
        let mut blocked = distance;
        for _ in 0..CONTACT_BISECTION_STEPS {
            let candidate = f32::midpoint(clear, blocked);
            let (voxel, offset) = normalise(self.voxel, self.offset + axis * candidate);
            if intersects_solid(world, voxel, offset) {
                blocked = candidate;
            } else {
                clear = candidate;
            }
        }
        let (voxel, offset) = normalise(self.voxel, self.offset + axis * clear);
        self.voxel = voxel;
        self.offset = offset;
        true
    }
}

/// Convert a finite sub-voxel coordinate to its containing voxel index.
const fn floor_to_voxel_index(value: f32) -> i64 {
    #[allow(clippy::cast_possible_truncation)]
    {
        value.floor() as i64
    }
}

/// Re-split a position so every offset component is back in `[0, 1)`.
fn normalise(voxel: WorldPos, offset: Vec3) -> (WorldPos, Vec3) {
    let carry = Vec3::new(offset.x.floor(), offset.y.floor(), offset.z.floor());
    (
        WorldPos {
            x: voxel.x + floor_to_voxel_index(carry.x),
            y: voxel.y + floor_to_voxel_index(carry.y),
            z: voxel.z + floor_to_voxel_index(carry.z),
        },
        offset - carry,
    )
}

/// Does the collision box centred on this position overlap any solid voxel?
fn intersects_solid(world: &VoxelWorld, voxel: WorldPos, offset: Vec3) -> bool {
    let min = Vec3::new(offset.x - HALF_WIDTH, offset.y, offset.z - HALF_WIDTH);
    let max = Vec3::new(
        offset.x + HALF_WIDTH,
        offset.y + HEIGHT,
        offset.z + HALF_WIDTH,
    );
    // `max` is exclusive: a box whose face sits exactly on a boundary must not
    // claim the voxel on the far side of it, or standing on the ground would
    // read as standing inside it.
    for vy in floor_to_voxel_index(min.y)..=floor_to_voxel_index(max.y - 1e-4) {
        for vz in floor_to_voxel_index(min.z)..=floor_to_voxel_index(max.z - 1e-4) {
            for vx in floor_to_voxel_index(min.x)..=floor_to_voxel_index(max.x - 1e-4) {
                let probe = WorldPos {
                    x: voxel.x + vx,
                    y: voxel.y + vy,
                    z: voxel.z + vz,
                };
                if world.get_voxel(probe).material != 0 {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::{HEIGHT, MoveIntent, PlayerBody};
    use cosmos_core::coord::WorldPos;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    const ORIGIN: WorldPos = WorldPos { x: 0, y: 0, z: 0 };

    fn solid_at(world: &mut VoxelWorld, x: i64, y: i64, z: i64) {
        world.set_voxel(WorldPos { x, y, z }, Voxel::solid(1));
    }

    /// A floor at y = -1 wide enough that a body walking for a second or two
    /// stays on it, so a test that means to check collision does not
    /// accidentally check falling off the edge.
    fn world_with_floor() -> VoxelWorld {
        let mut world = VoxelWorld::new();
        for z in -24..24 {
            for x in -24..24 {
                solid_at(&mut world, x, -1, z);
            }
        }
        world
    }

    fn idle(yaw: f32) -> MoveIntent {
        MoveIntent {
            yaw,
            ..MoveIntent::default()
        }
    }

    /// A spawn point inside terrain must not trap the player.
    #[test]
    fn spawning_inside_terrain_lifts_the_body_clear() {
        let mut world = world_with_floor();
        // Fill the spawn column solid from y = 0 to y = 5.
        for y in 0..6 {
            solid_at(&mut world, 0, y, 0);
        }
        let body = PlayerBody::spawn_on_surface(&world, ORIGIN);
        assert!(
            body.voxel().y >= 6,
            "body spawned inside terrain at y = {}",
            body.voxel().y
        );

        // And it can still move once lifted.
        let mut moved = body;
        let before = moved.voxel();
        for _ in 0..60 {
            moved.step(
                &world,
                MoveIntent {
                    forward: 1.0,
                    ..MoveIntent::default()
                },
                1.0 / 60.0,
            );
        }
        assert_ne!(moved.voxel(), before, "lifted body could not move");
    }

    /// A body that finds itself inside terrain must climb out rather than
    /// staying wedged: every axis is blocked while it overlaps, so without
    /// this it is stuck for good.
    #[test]
    fn a_body_buried_by_terrain_climbs_out_and_can_move_again() {
        let mut world = world_with_floor();
        let mut body = PlayerBody::spawn_at(ORIGIN);
        for _ in 0..30 {
            body.step(&world, idle(0.0), 1.0 / 60.0);
        }
        assert!(body.on_ground);

        // Bury it: fill the voxels it occupies, as a streamed-in chunk would.
        for y in 0..3 {
            solid_at(&mut world, 0, y, 0);
        }
        assert!(super::intersects_solid(&world, body.voxel(), body.offset));

        let before = body.voxel();
        for _ in 0..120 {
            body.step(
                &world,
                MoveIntent {
                    forward: 1.0,
                    ..MoveIntent::default()
                },
                1.0 / 60.0,
            );
        }
        assert!(
            !super::intersects_solid(&world, body.voxel(), body.offset),
            "body never climbed out of the terrain that buried it"
        );
        assert_ne!(
            body.voxel(),
            before,
            "body stayed wedged and could not move"
        );
    }

    #[test]
    fn a_body_falls_until_it_lands_on_the_floor() {
        let world = world_with_floor();
        let mut body = PlayerBody::spawn_at(WorldPos { x: 0, y: 4, z: 0 });
        for _ in 0..240 {
            body.step(&world, idle(0.0), 1.0 / 60.0);
        }
        assert!(body.on_ground, "body never landed");
        let (voxel, offset) = body.eye();
        assert_eq!(voxel.y, 0, "feet should rest in the voxel above the floor");
        assert!(
            offset.y.abs() - super::EYE_HEIGHT < 1e-2,
            "eye should sit an eye-height above the floor"
        );
    }

    #[test]
    fn a_resting_body_does_not_sink_through_the_floor() {
        let world = world_with_floor();
        let mut body = PlayerBody::spawn_at(ORIGIN);
        for _ in 0..600 {
            body.step(&world, idle(0.0), 1.0 / 60.0);
        }
        assert_eq!(body.voxel().y, 0);
    }

    /// The bug this replaces: forward used to snap to a compass axis, so a
    /// camera facing 45 degrees moved along one axis only.
    #[test]
    fn walking_forward_follows_the_camera_rather_than_an_axis() {
        let world = world_with_floor();
        let mut body = PlayerBody::spawn_at(ORIGIN);
        let yaw = std::f32::consts::FRAC_PI_4;
        for _ in 0..60 {
            body.step(
                &world,
                MoveIntent {
                    forward: 1.0,
                    yaw,
                    ..MoveIntent::default()
                },
                1.0 / 60.0,
            );
        }
        let velocity = body.velocity;
        assert!(
            velocity.x > 0.5 && velocity.z < -0.5,
            "diagonal heading must produce motion on both axes, got {velocity:?}"
        );
    }

    #[test]
    fn a_wall_blocks_movement_without_stopping_the_other_axis() {
        let mut world = world_with_floor();
        // Wall along x = 2, spanning the body's full height.
        for y in 0..=super::floor_to_voxel_index(HEIGHT.ceil()) {
            for z in -24..24 {
                solid_at(&mut world, 2, y, z);
            }
        }
        let mut body = PlayerBody::spawn_at(ORIGIN);
        // Facing +x, and also pushing along +z.
        let yaw = std::f32::consts::FRAC_PI_2;
        for _ in 0..180 {
            body.step(
                &world,
                MoveIntent {
                    forward: 1.0,
                    right: 1.0,
                    yaw,
                    ..MoveIntent::default()
                },
                1.0 / 60.0,
            );
        }
        assert!(body.voxel().x < 2, "body walked into the wall");
        assert!(
            body.voxel().z > 1,
            "body should still have slid along the wall, z = {}",
            body.voxel().z
        );
    }

    #[test]
    fn jumping_leaves_the_ground_and_returns_to_it() {
        let world = world_with_floor();
        let mut body = PlayerBody::spawn_at(ORIGIN);
        for _ in 0..30 {
            body.step(&world, idle(0.0), 1.0 / 60.0);
        }
        assert!(body.on_ground);
        body.step(
            &world,
            MoveIntent {
                jump: true,
                ..MoveIntent::default()
            },
            1.0 / 60.0,
        );
        assert!(!body.on_ground, "jump did not leave the ground");
        let mut peak = body.eye().0.y;
        for _ in 0..120 {
            body.step(&world, idle(0.0), 1.0 / 60.0);
            peak = peak.max(body.voxel().y);
        }
        assert!(peak >= 1, "jump did not clear a voxel, peak = {peak}");
        assert!(body.on_ground, "body never came back down");
        assert_eq!(body.voxel().y, 0);
    }

    /// A long frame must not let the body pass through the floor.
    #[test]
    fn a_long_frame_is_substepped_rather_than_tunnelling() {
        let world = world_with_floor();
        let mut body = PlayerBody::spawn_at(WorldPos { x: 0, y: 20, z: 0 });
        // One enormous step: without substepping this falls far past the floor.
        body.step(&world, idle(0.0), 1.0);
        assert!(
            body.voxel().y >= 0,
            "body tunnelled to y = {}",
            body.voxel().y
        );
    }

    #[test]
    fn creative_flight_hovers_without_gravity_and_ascends_with_jump() {
        let world = world_with_floor();
        let mut body = PlayerBody::spawn_at(WorldPos { x: 0, y: 8, z: 0 });
        assert!(body.toggle_flying());
        assert!(body.is_flying());

        // Hovering in mid-air must not drop under gravity.
        for _ in 0..60 {
            body.step(&world, idle(0.0), 1.0 / 60.0);
        }
        assert!(body.is_flying());
        assert_eq!(body.voxel().y, 8, "hovering body drifted vertically");

        // Holding jump ascends smoothly.
        for _ in 0..30 {
            body.step(
                &world,
                MoveIntent {
                    jump: true,
                    ..MoveIntent::default()
                },
                1.0 / 60.0,
            );
        }
        assert!(
            body.voxel().y >= 11,
            "ascending in flight did not gain altitude, y = {}",
            body.voxel().y
        );
    }

    #[test]
    fn descending_into_floor_while_flying_lands_and_exits_flight() {
        let world = world_with_floor();
        let mut body = PlayerBody::spawn_at(WorldPos { x: 0, y: 3, z: 0 });
        body.set_flying(true);
        for _ in 0..90 {
            body.step(
                &world,
                MoveIntent {
                    crouch: true,
                    ..MoveIntent::default()
                },
                1.0 / 60.0,
            );
        }
        assert!(
            !body.is_flying(),
            "touching the ground while descending must exit flight"
        );
        assert!(body.on_ground);
        assert_eq!(body.voxel().y, 0);
    }
}
