//! Continuous player body with radial planetary gravity and 6-DoF space EVA.
//!
//! Movement used to be a single voxel per key press, snapped to one of four
//! compass directions: `CameraState::direction` rounded yaw to the nearest
//! axis, so walking forward moved you along whichever axis you happened to be
//! closest to facing rather than where you were looking. There was no gravity,
//! no jumping and no collision response beyond "is the destination voxel
//! solid". That is the single biggest reason the game does not feel playable.
//!
//! This body integrates velocity every frame, walks in the direction the camera
//! is actually pointing along the local planetary tangent plane, falls toward
//! the dominant gravitational body, jumps radially outward, slides along walls,
//! and switches smoothly to 6-DoF EVA jetpack thrust above a planet's atmosphere.
//!
//! The position is split into an integer voxel and a fraction in `[0, 1)`
//! rather than kept as one float triple. On a planet kilometres across an f32
//! world coordinate runs out of mantissa long before it runs out of range, and
//! the renderer already works in camera-relative space for the same reason.

mod contact;

use contact::Terrain;
use cosmos_core::coord::WorldPos;
use cosmos_core::material::MaterialRegistry;
use cosmos_engine::player_sim::body::{Immersion, ShoreClimb};
use cosmos_physics::GRAVITATIONAL_CONSTANT;
use cosmos_planet::PlanetDef;
use cosmos_voxel::VoxelWorld;
use glam::{DVec3, Quat, Vec3};

/// Eye offset above the feet along local radial up.
#[expect(
    clippy::cast_possible_truncation,
    reason = "client positions use f32 sub-voxel offsets"
)]
pub const EYE_HEIGHT: f32 = cosmos_engine::player_sim::body::PLAYER_EYE_HEIGHT_M as f32;

/// Standard planetary surface gravity (`m/s²`), matching Terra (`G * M / R² = 9.81 m/s²`).
const GRAVITY: f32 = -9.81;
/// Maximum radial planetary gravitational acceleration (`m/s²`) to clamp near-center singularities.
const MAX_PLANETARY_GRAVITY: f64 = 100.0;
/// Altitude above an airless body's surface (`m`) where microgravity EVA auto-engages.
const AIRLESS_EVA_ALTITUDE_M: f64 = 64.0;
/// Microgravity acceleration threshold (`m/s²`) below which EVA auto-engages on airless bodies.
const MICROGRAVITY_ACCEL_THRESHOLD_M_S2: f64 = 0.05;

const WALK_SPEED: f32 = 4.8;
const SPRINT_SPEED: f32 = 6.8;
/// Physical surface jump speed (`m/s`), yielding ~1.83 m jump height at 1g (`9.81 m/s²`).
const JUMP_SPEED: f32 = 6.0;
/// Creative flight speeds and response (SI m/s and m/s²).
const FLY_SPEED: f32 = 10.8;
const FLY_SPRINT_SPEED: f32 = 18.0;
const FLY_VERTICAL_SPEED: f32 = 8.4;
const FLY_VERTICAL_SPRINT_SPEED: f32 = 13.5;
const FLY_ACCEL: f32 = 28.0;
/// Space EVA 6-DoF jetpack thrust, top speed, and inertial damping (SI units).
const EVA_THRUST_ACCEL: f32 = 14.0;
const EVA_SPRINT_THRUST_ACCEL: f32 = 24.0;
const EVA_MAX_SPEED: f32 = 16.0;
const EVA_SPRINT_MAX_SPEED: f32 = 32.0;
const EVA_INERTIAL_DAMPING: f32 = 1.2;
/// Terminal fall speed, so a long drop cannot tunnel through a floor between
/// two frames.
const MAX_FALL_SPEED: f32 = 48.0;
/// How quickly horizontal velocity reaches the requested speed. Ground has
/// grip; air does not, which is what makes a jump keep its momentum.
const GROUND_ACCEL: f32 = 38.0;
const AIR_ACCEL: f32 = 6.0;
/// Maximum per-frame elapsed time integrated in one [`PlayerBody::step`] call (seconds).
/// Prevents a slow chunk-rebuild frame (e.g. after digging a block underfoot) from
/// teleporting the body downward in a single jump.
const MAX_FRAME_DT: f32 = 1.0 / 20.0;
/// Maximum integration substep duration in seconds (`120 Hz`), keeping contact
/// resolution and falling acceleration smooth across variable frame rates.
const MAX_SUBSTEP_DT: f32 = 1.0 / 120.0;
/// Gravitational environment governing a [`PlayerBody`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GravityContext {
    /// Uniform constant gravity vector (used by flat-world tests and legacy callers).
    Uniform {
        /// Constant gravitational acceleration vector in SI `m/s²`.
        acceleration: Vec3,
    },
    /// Spherical radial Newtonian gravity from a dominant planet or moon.
    Radial {
        /// Planet center in shared `i64` world metres.
        center: DVec3,
        /// Planet mass in kilograms (`kg`).
        mass_kg: f64,
        /// Mean solid surface radius in metres (`m`).
        surface_radius_m: f64,
        /// Top of sensible atmosphere above `surface_radius_m` in metres (`0.0` if airless).
        atmosphere_height_m: f64,
    },
    /// Deep-space microgravity with zero gravitational pull and 6-DoF EVA active.
    ZeroG,
}

impl Default for GravityContext {
    fn default() -> Self {
        Self::flat_world()
    }
}

impl GravityContext {
    /// Standard 1g flat-world gravity along `-Y` (`-9.81 m/s²`).
    #[must_use]
    pub const fn flat_world() -> Self {
        Self::Uniform {
            acceleration: Vec3::new(0.0, GRAVITY, 0.0),
        }
    }

    /// Deep-space zero-gravity context where 6-DoF EVA jetpack mode is active.
    #[must_use]
    pub const fn zero_g() -> Self {
        Self::ZeroG
    }

    /// Uniform constant gravity vector in SI `m/s²`.
    #[must_use]
    pub const fn uniform(acceleration: Vec3) -> Self {
        Self::Uniform { acceleration }
    }

    /// Radial spherical gravity context from explicit planetary parameters in SI units.
    #[must_use]
    pub const fn spherical(
        center: DVec3,
        mass_kg: f64,
        surface_radius_m: f64,
        atmosphere_height_m: f64,
    ) -> Self {
        Self::Radial {
            center,
            mass_kg,
            surface_radius_m,
            atmosphere_height_m,
        }
    }

    /// Constructs a radial gravity context directly from a [`PlanetDef`].
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn from_planet(planet: &PlanetDef) -> Self {
        let atmosphere_height_m = if planet.has_atmosphere {
            planet.atmosphere_height.max(0) as f64
        } else {
            0.0
        };
        Self::Radial {
            center: DVec3::new(
                planet.center.x as f64,
                planet.center.y as f64,
                planet.center.z as f64,
            ),
            mass_kg: planet.mass_kg,
            surface_radius_m: planet.radius.max(1) as f64,
            atmosphere_height_m,
        }
    }

    /// Selects the dominant gravitational body from `planets` at `world_pos` and returns
    /// its radial [`GravityContext`], or [`Self::ZeroG`] when `planets` is empty.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn from_planets<'a>(
        planets: impl IntoIterator<Item = &'a PlanetDef>,
        world_pos: DVec3,
    ) -> Self {
        let Some(dominant) = planets.into_iter().max_by(|a, b| {
            let ca = DVec3::new(a.center.x as f64, a.center.y as f64, a.center.z as f64);
            let cb = DVec3::new(b.center.x as f64, b.center.y as f64, b.center.z as f64);
            let ga =
                GRAVITATIONAL_CONSTANT * a.mass_kg / (world_pos - ca).length_squared().max(1.0);
            let gb =
                GRAVITATIONAL_CONSTANT * b.mass_kg / (world_pos - cb).length_squared().max(1.0);
            ga.total_cmp(&gb)
        }) else {
            return Self::ZeroG;
        };
        Self::from_planet(dominant)
    }

    /// Unit radial-outward ("local up") vector at `world_pos`.
    #[must_use]
    pub fn local_up(&self, world_pos: DVec3) -> Vec3 {
        match *self {
            Self::Uniform { acceleration } => {
                let len_sq = acceleration.length_squared();
                if len_sq > f32::EPSILON {
                    -acceleration / len_sq.sqrt()
                } else {
                    Vec3::Y
                }
            }
            Self::Radial { center, .. } => {
                let radial = world_pos - center;
                if radial.length_squared() > 1e-12 {
                    radial.normalize().as_vec3()
                } else {
                    Vec3::Y
                }
            }
            Self::ZeroG => Vec3::Y,
        }
    }

    /// Gravitational acceleration vector in SI `m/s²` at `world_pos`.
    ///
    /// For [`Self::Radial`], follows Newton's inverse-square law `-G · M / r² · r̂`,
    /// yielding ~`9.81 m/s²` on Terra (`r = 5000 m, M = 3.6745e18 kg`) and falling
    /// off smoothly with altitude.
    #[must_use]
    pub fn acceleration_at(&self, world_pos: DVec3) -> DVec3 {
        match *self {
            Self::Uniform { acceleration } => acceleration.as_dvec3(),
            Self::Radial {
                center, mass_kg, ..
            } => {
                if mass_kg <= 0.0 {
                    return DVec3::ZERO;
                }
                let offset = world_pos - center;
                let dist_sq = offset.length_squared();
                if dist_sq < 1.0 {
                    return DVec3::ZERO;
                }
                let dist = dist_sq.sqrt();
                let mag = (GRAVITATIONAL_CONSTANT * mass_kg / dist_sq).min(MAX_PLANETARY_GRAVITY);
                -(offset / dist) * mag
            }
            Self::ZeroG => DVec3::ZERO,
        }
    }

    /// Scalar gravitational acceleration magnitude in SI `m/s²` at `world_pos`.
    #[must_use]
    pub fn gravity_magnitude_at(&self, world_pos: DVec3) -> f64 {
        self.acceleration_at(world_pos).length()
    }

    /// Altitude above mean planetary surface in metres (`None` for uniform / zero-g contexts).
    #[must_use]
    pub fn altitude_m(&self, world_pos: DVec3) -> Option<f64> {
        match *self {
            Self::Radial {
                center,
                surface_radius_m,
                ..
            } => Some((world_pos - center).length() - surface_radius_m),
            Self::Uniform { .. } | Self::ZeroG => None,
        }
    }

    /// Returns whether `world_pos` is in microgravity / space above the planet's atmosphere,
    /// engaging 6-DoF EVA jetpack controls.
    #[must_use]
    pub fn is_microgravity(&self, world_pos: DVec3) -> bool {
        match *self {
            Self::Uniform { .. } => false,
            Self::ZeroG => true,
            Self::Radial {
                center,
                surface_radius_m,
                atmosphere_height_m,
                ..
            } => {
                let altitude = (world_pos - center).length() - surface_radius_m;
                if atmosphere_height_m > 0.0 {
                    altitude > atmosphere_height_m
                } else {
                    altitude > AIRLESS_EVA_ALTITUDE_M
                        || self.gravity_magnitude_at(world_pos) < MICROGRAVITY_ACCEL_THRESHOLD_M_S2
                }
            }
        }
    }
}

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
    /// Tangent velocity in the same transported frame as the view, in metres per second.
    fn desired_tangent_velocity(self, speed: f32, frame: Quat) -> Vec3 {
        let (forward, right) = tangent_basis(self.yaw, frame);
        let requested = forward * self.forward + right * self.right;
        let length = requested.length();
        if length <= f32::EPSILON {
            return Vec3::ZERO;
        }
        // Normalise so moving diagonally is not faster than moving straight.
        requested / length * speed * length.min(1.0)
    }
}

/// Rotation mapping canonical `+Y` up onto `local_up`, handling the antiparallel `-Y` pole cleanly.
fn rotation_from_y_to(local_up: Vec3) -> Quat {
    // The usual shortest-arc epsilon snaps centimetres of travel to a
    // different basis near the poles. Use the half angle directly and avoid
    // cancelling 1 + y near the south pole.
    let u = local_up.normalize();
    let horizontal_sq = u.x.mul_add(u.x, u.z * u.z);
    if horizontal_sq == 0.0 && u.y < 0.0 {
        return Quat::from_xyzw(1.0, 0.0, 0.0, 0.0);
    }
    let w = if u.y < 0.0 {
        horizontal_sq / (1.0 - u.y)
    } else {
        1.0 + u.y
    };
    Quat::from_xyzw(u.z, 0.0, -u.x, w).normalize()
}

/// Heading in the parallel-transported tangent plane.
fn tangent_basis(yaw: f32, frame: Quat) -> (Vec3, Vec3) {
    let (sin_yaw, cos_yaw) = yaw.sin_cos();
    (
        frame * Vec3::new(sin_yaw, 0.0, -cos_yaw),
        frame * Vec3::new(cos_yaw, 0.0, sin_yaw),
    )
}

/// A player with a radial collision capsule in the voxel world.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct PlayerBody {
    /// Voxel the feet are in. The fractional part lives in `offset`.
    voxel: WorldPos,
    /// Feet position within `voxel`, each component in `[0, 1)`.
    offset: Vec3,
    velocity: Vec3,
    /// Current local radial-outward unit vector (`+Y` in flat-world / north pole).
    local_up: Vec3,
    frame: Quat,
    /// Radial distance already climbed on the current ledge.
    step_lift: f32,
    jump_held: bool,
    shore: ShoreClimb,
    swimming: bool,
    on_ground: bool,
    /// Whether Creative-mode free flight is currently engaged.
    flying: bool,
    /// Explicit manual 6-DoF EVA jetpack toggle.
    eva_mode: bool,
    /// Whether the body was in microgravity/space on the most recent step.
    in_microgravity: bool,
}

impl PlayerBody {
    /// Stand a body in the middle of `spawn`, without checking the world.
    #[must_use]
    pub const fn spawn_at(spawn: WorldPos) -> Self {
        Self {
            voxel: spawn,
            offset: Vec3::new(0.5, 0.0, 0.5),
            velocity: Vec3::ZERO,
            local_up: Vec3::Y,
            frame: Quat::IDENTITY,
            step_lift: 0.0,
            jump_held: false,
            shore: ShoreClimb::new(),
            swimming: false,
            on_ground: false,
            flying: false,
            eva_mode: false,
            in_microgravity: false,
        }
    }

    /// Stand a body at `spawn`, lifting it clear along `+Y` if that point is inside
    /// terrain.
    ///
    /// A planet's declared spawn point sits at a fixed altitude while the
    /// surface under it moves with the terrain noise, so it can land inside
    /// rock. That did not matter when the player had no body; now it does — a
    /// body that starts embedded is blocked on every axis and can never move
    /// again. Anything left above the ground simply falls.
    #[must_use]
    pub fn spawn_on_surface(
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        spawn: WorldPos,
    ) -> Self {
        Self::spawn_on_surface_with_gravity(world, materials, spawn, &GravityContext::flat_world())
    }

    /// Stand a body at `spawn`, orienting it along the dominant planet's radial `local_up`
    /// and lifting it radially outward if that point is inside terrain.
    #[must_use]
    pub fn spawn_on_surface_with_gravity(
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        spawn: WorldPos,
        gravity: &GravityContext,
    ) -> Self {
        let mut body = Self::spawn_at(spawn);
        let initial_pos = body.world_position_dvec3();
        let up = gravity.local_up(initial_pos);
        body.align_up(up);
        body.in_microgravity = gravity.is_microgravity(initial_pos);
        (body.voxel, body.offset) =
            cosmos_engine::player_sim::normalise_pos(spawn, (DVec3::ONE - up.as_dvec3()) * 0.5);
        body.resolve_penetration(&Terrain {
            world,
            materials,
            gravity,
        });
        body.align_up(gravity.local_up(body.world_position_dvec3()));
        body
    }

    /// The voxel the feet occupy. This is what gameplay treats as the player's
    /// position: interaction range, scent trails and achievements all work in
    /// whole voxels.
    #[must_use]
    pub const fn voxel(self) -> WorldPos {
        self.voxel
    }

    /// Continuous world-space feet position in SI metres (`f64` precision).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn world_position_dvec3(self) -> DVec3 {
        DVec3::new(
            self.voxel.x as f64 + f64::from(self.offset.x),
            self.voxel.y as f64 + f64::from(self.offset.y),
            self.voxel.z as f64 + f64::from(self.offset.z),
        )
    }

    /// Current linear velocity in world SI `m/s`.
    #[must_use]
    pub const fn velocity(self) -> Vec3 {
        self.velocity
    }

    /// Overrides the body's world-space linear velocity (`m/s`), e.g. when unboarding a moving ship.
    pub const fn set_velocity(&mut self, velocity: Vec3) {
        self.velocity = velocity;
    }

    // Transport the previous tangent frame by the shortest rotation between
    // consecutive normals. Rebuilding it from world Y every frame would spin
    // the camera around the antipodal singularity when crossing the south pole.
    fn align_up(&mut self, up: Vec3) {
        if self.local_up != up {
            let relative = self.frame.conjugate() * up;
            self.frame = (self.frame * rotation_from_y_to(relative)).normalize();
            self.local_up = up;
        }
    }

    /// Rotation taking the local walking and viewing axes into world space.
    #[must_use]
    pub const fn frame(self) -> Quat {
        self.frame
    }

    /// Current unit radial-outward ("local up") vector.
    #[must_use]
    pub const fn local_up(self) -> Vec3 {
        self.local_up
    }

    /// Whether the body is currently resting on solid ground along `-local_up`.
    #[must_use]
    pub const fn is_on_ground(self) -> bool {
        self.on_ground
    }

    /// Eye position, split the way the renderer wants it: an integer voxel and
    /// a sub-voxel offset along [`Self::local_up`].
    #[must_use]
    pub fn eye(self) -> (WorldPos, Vec3) {
        (self.voxel, self.offset + self.local_up * EYE_HEIGHT)
    }

    /// Whether the latest motion step was governed by buoyancy and drag.
    #[must_use]
    pub(crate) const fn is_swimming(self) -> bool {
        self.swimming
    }

    /// Whether Creative free flight is currently active.
    #[must_use]
    pub const fn is_flying(self) -> bool {
        self.flying
    }

    /// Enables or disables Creative free flight.
    pub fn set_flying(&mut self, flying: bool) {
        self.flying = flying;
        if flying {
            self.on_ground = false;
            let v_up = self.velocity.dot(self.local_up);
            if v_up < 0.0 {
                self.velocity -= self.local_up * v_up;
            }
        }
    }

    /// Toggles Creative free flight and returns the updated state.
    pub fn toggle_flying(&mut self) -> bool {
        let next = !self.flying;
        self.set_flying(next);
        next
    }

    /// Whether 6-DoF space EVA jetpack mode is currently active (either manually enabled
    /// or automatically engaged above a planet's atmosphere / in zero-g).
    #[must_use]
    pub const fn is_eva_mode(self) -> bool {
        self.eva_mode || self.in_microgravity
    }

    /// Manually enables or disables 6-DoF EVA jetpack mode.
    pub const fn set_eva_mode(&mut self, enabled: bool) {
        self.eva_mode = enabled;
        if enabled {
            self.on_ground = false;
        }
    }

    /// Toggles manual 6-DoF EVA jetpack mode and returns the updated manual flag.
    pub const fn toggle_eva_mode(&mut self) -> bool {
        let next = !self.eva_mode;
        self.set_eva_mode(next);
        next
    }

    /// Advance by `dt` seconds under the default flat-world gravity context.
    ///
    /// # Panics
    ///
    /// If `dt` is negative or not finite. A bad timestep would move the body
    /// an arbitrary distance, which is worth stopping at rather than absorbing.
    pub fn step(
        &mut self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        intent: MoveIntent,
        dt: f32,
    ) {
        self.step_with_gravity_and_pitch(
            world,
            materials,
            intent,
            0.0,
            &GravityContext::flat_world(),
            dt,
        );
    }

    /// Advance by `dt` seconds under an explicit [`GravityContext`] (radial planetary
    /// gravity or space microgravity).
    ///
    /// # Panics
    ///
    /// If `dt` is negative or not finite.
    pub fn step_with_gravity(
        &mut self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        intent: MoveIntent,
        gravity: &GravityContext,
        dt: f32,
    ) {
        self.step_with_gravity_and_pitch(world, materials, intent, 0.0, gravity, dt);
    }

    /// Advance by `dt` seconds under `gravity` with full 3D camera `pitch` (radians)
    /// applied to forward/up EVA jetpack thrust in microgravity.
    ///
    /// # Panics
    ///
    /// If `dt` is negative or not finite.
    pub fn step_with_gravity_and_pitch(
        &mut self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        intent: MoveIntent,
        pitch: f32,
        gravity: &GravityContext,
        dt: f32,
    ) {
        assert!(dt >= 0.0 && dt.is_finite(), "timestep must be finite: {dt}");
        if dt == 0.0 {
            return;
        }
        // Clamp frame spikes (e.g. chunk rebuild stalls after digging a block)
        // so the body never teleports downward, then substep at >= 120 Hz.
        let clamped_dt = dt.min(MAX_FRAME_DT);
        let steps = (clamped_dt / MAX_SUBSTEP_DT).ceil().max(1.0);
        let sub_dt = clamped_dt / steps;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let step_count = steps as u32;
        for _ in 0..step_count {
            self.integrate(world, materials, intent, pitch, gravity, sub_dt);
        }
        self.align_up(gravity.local_up(self.world_position_dvec3()));
    }

    fn integrate(
        &mut self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        intent: MoveIntent,
        pitch: f32,
        gravity: &GravityContext,
        dt: f32,
    ) {
        let jump_pressed = intent.jump && !self.jump_held;
        self.jump_held = intent.jump;
        let world_pos = self.world_position_dvec3();
        let up = gravity.local_up(world_pos);
        self.align_up(up);
        self.in_microgravity = gravity.is_microgravity(world_pos);
        self.swimming = false;

        let terrain = Terrain {
            world,
            materials,
            gravity,
        };
        self.resolve_penetration(&terrain);
        let frame_rot = self.frame;
        let axis_x = frame_rot * Vec3::X;
        let axis_z = frame_rot * Vec3::Z;

        if self.flying || self.is_eva_mode() {
            self.shore = ShoreClimb::new();
        }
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
            let desired_horiz = intent.desired_tangent_velocity(horiz_speed, self.frame);
            let vertical_input =
                f32::from(u8::from(intent.jump)) - f32::from(u8::from(intent.crouch));
            let desired = desired_horiz + up * (vertical_input * vert_speed);
            let blend = (FLY_ACCEL * dt).min(1.0);
            self.velocity += (desired - self.velocity) * blend;

            self.drift(&terrain, axis_x, axis_z, dt);
            return;
        }

        if self.is_eva_mode() {
            self.integrate_eva(&terrain, intent, pitch, axis_x, up, axis_z, dt);
            return;
        }

        let gravity_mps2 = gravity.gravity_magnitude_at(world_pos);
        if self.integrate_swimming(&terrain, intent, gravity_mps2, dt) {
            return;
        }

        let ground_speed = if intent.sprint {
            SPRINT_SPEED
        } else {
            WALK_SPEED
        };
        let desired_tangent = intent.desired_tangent_velocity(ground_speed, self.frame);
        let accel = if self.on_ground || self.step_lift > 0.0 {
            GROUND_ACCEL
        } else {
            AIR_ACCEL
        };
        // Solve dv/dt = accel * (target - v) over the actual frame
        // interval. Integrating this velocity also avoids a step-length
        // change when an uneven frame needs an extra physics substep.
        let blend = -(-accel * dt).exp_m1();

        let mut v_up = self.velocity.dot(up);
        let v_tangent = self.velocity - up * v_up;
        let next_tangent = v_tangent + (desired_tangent - v_tangent) * blend;

        if jump_pressed && self.on_ground {
            v_up = JUMP_SPEED;
            self.on_ground = false;
        }

        #[allow(clippy::cast_possible_truncation)]
        let g_mag = gravity_mps2 as f32;
        let next_up = (-g_mag).mul_add(dt, v_up).max(-MAX_FALL_SPEED);
        self.velocity = next_tangent + up * next_up;
        let tangent = desired_tangent * dt + (v_tangent - next_tangent) / accel;
        self.walk(
            &terrain,
            tangent,
            f32::midpoint(v_up, next_up) * dt,
            axis_x,
            desired_tangent,
        );
    }

    /// Continue a shore grip even after the feet leave the water. A
    /// released grip falls through to ordinary gravity on the same step.
    fn integrate_swimming(
        &mut self,
        terrain: &Terrain<'_>,
        intent: MoveIntent,
        gravity_mps2: f64,
        dt: f32,
    ) -> bool {
        let immersion = Immersion::sample(
            terrain.world,
            terrain.materials,
            self.voxel,
            self.offset,
            self.local_up.as_dvec3(),
        );
        let tangent = intent.desired_tangent_velocity(1.0, self.frame);
        let vertical = f64::from(intent.jump) - f64::from(intent.crouch);
        if let Some((v, o)) = self.shore.advance(
            terrain.world,
            terrain.materials,
            (self.voxel, self.offset),
            immersion,
            (tangent.as_dvec3(), vertical),
            f64::from(dt),
        ) {
            self.voxel = v;
            self.offset = o;
            self.velocity = Vec3::ZERO;
            self.step_lift = 0.0;
            self.on_ground = false;
            return true;
        }
        if immersion.swimming() {
            self.swimming = true;
            self.on_ground = false;
            self.velocity = immersion
                .swim_velocity(
                    self.velocity.as_dvec3(),
                    tangent.as_dvec3(),
                    vertical,
                    gravity_mps2,
                    f64::from(dt),
                )
                .as_vec3();
            self.drift(terrain, self.frame * Vec3::X, self.frame * Vec3::Z, dt);
            return true;
        }
        false
    }

    /// Integrates 6-DoF space EVA jetpack thrust along the 3D camera basis with gentle
    /// inertial damping so a player in orbit or deep space can maneuver freely.
    #[allow(clippy::too_many_arguments)]
    fn integrate_eva(
        &mut self,
        terrain: &Terrain<'_>,
        intent: MoveIntent,
        pitch: f32,
        axis_x: Vec3,
        axis_y: Vec3,
        axis_z: Vec3,
        dt: f32,
    ) {
        self.on_ground = false;
        let (h_fwd, h_right) = tangent_basis(intent.yaw, self.frame);
        let (sin_p, cos_p) = pitch.sin_cos();
        let cam_forward = (h_fwd * cos_p + axis_y * sin_p).normalize_or_zero();
        let cam_up = (axis_y * cos_p - h_fwd * sin_p).normalize_or_zero();
        let vertical_input = f32::from(u8::from(intent.jump)) - f32::from(u8::from(intent.crouch));

        let raw_thrust =
            cam_forward * intent.forward + h_right * intent.right + cam_up * vertical_input;
        let thrust_len = raw_thrust.length();
        let (accel, max_speed) = if intent.sprint {
            (EVA_SPRINT_THRUST_ACCEL, EVA_SPRINT_MAX_SPEED)
        } else {
            (EVA_THRUST_ACCEL, EVA_MAX_SPEED)
        };

        if thrust_len > f32::EPSILON {
            let thrust_dir = raw_thrust / thrust_len;
            let throttle = thrust_len.min(1.0);
            self.velocity += thrust_dir * (accel * throttle * dt);
            // Gently damp velocity perpendicular to the commanded thrust axis so lateral drift settles.
            let parallel = thrust_dir * self.velocity.dot(thrust_dir);
            let perp = self.velocity - parallel;
            let perp_damp = (-EVA_INERTIAL_DAMPING * 0.5 * dt).exp();
            self.velocity = parallel + perp * perp_damp;
        } else {
            // Gentle inertial damping brings the suit to a smooth halt when coasting.
            let damp = (-EVA_INERTIAL_DAMPING * dt).exp();
            self.velocity *= damp;
            if self.velocity.length_squared() < 1e-6 {
                self.velocity = Vec3::ZERO;
            }
        }

        let speed = self.velocity.length();
        if speed > max_speed {
            self.velocity = (self.velocity / speed) * max_speed;
        }

        self.step_lift = 0.0;
        // Slide cleanly along all three local axes against spacecraft hulls or asteroids.
        for axis in [axis_x, axis_y, axis_z] {
            let v_axis = self.velocity.dot(axis);
            if self.translate(terrain, axis * (v_axis * dt)) {
                self.velocity -= axis * v_axis;
            }
        }
    }

    fn drift(&mut self, terrain: &Terrain<'_>, right: Vec3, back: Vec3, dt: f32) {
        self.step_lift = 0.0;
        for axis in [right, back] {
            let speed = self.velocity.dot(axis);
            if self.translate(terrain, axis * (speed * dt)) {
                self.velocity -= axis * speed;
            }
        }
        self.vertical_contact(terrain, self.velocity.dot(self.local_up) * dt);
    }
}

#[cfg(test)]
mod tests {
    use super::{MoveIntent, PlayerBody, Terrain};
    use cosmos_core::coord::WorldPos;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    const ORIGIN: WorldPos = WorldPos { x: 0, y: 0, z: 0 };

    fn solid_at(world: &mut VoxelWorld, x: i64, y: i64, z: i64) {
        // Stone in assets/materials.toml.
        world.set_voxel(WorldPos { x, y, z }, Voxel::solid(2));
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

    fn walking_course(x: i64) -> VoxelWorld {
        let mut world = VoxelWorld::new();
        for z in -28..4 {
            for lane in -2..=2 {
                solid_at(&mut world, x + lane, 4999, z);
            }
        }
        world
    }

    #[test]
    fn radial_walk_stays_on_the_same_voxel_face_across_poles_and_frame_rates() {
        let materials = cosmos_compiled_assets::materials();
        let gravity =
            super::GravityContext::spherical(glam::DVec3::ZERO, 3.6745e18, 5000.0, 8000.0);
        // At 3 km from the pole, heading east or west crosses a steeply tilted
        // gravity frame. Near the pole the tilt changes sign on the first stride.
        for x in [0, 3000, -3000] {
            let mut world = walking_course(x);
            for lane in -25..=25 {
                for z in -3..=3 {
                    solid_at(&mut world, x + lane, 4999, z);
                }
            }
            let spawn = WorldPos { x, y: 5000, z: 0 };
            for yaw in [
                0.0,
                std::f32::consts::FRAC_PI_2,
                -std::f32::consts::FRAC_PI_2,
            ] {
                let mut end = None;
                for (ticks, pattern) in [(120, [1.0, 1.0]), (60, [1.0, 1.0]), (60, [0.5, 1.5])] {
                    let mut body = PlayerBody::spawn_on_surface_with_gravity(
                        &world, &materials, spawn, &gravity,
                    );
                    for _ in 0..30 {
                        body.step_with_gravity(&world, &materials, idle(yaw), &gravity, 1.0 / 60.0);
                    }
                    let start = body.world_position_dvec3();
                    let forward = super::tangent_basis(yaw, body.frame()).0.as_dvec3();
                    let mut last = start;
                    for i in 0..ticks * 2 {
                        let dt = pattern[i % 2] / if ticks == 60 { 60.0 } else { 120.0 };
                        body.step_with_gravity(
                            &world,
                            &materials,
                            MoveIntent {
                                forward: 1.0,
                                ..idle(yaw)
                            },
                            &gravity,
                            dt,
                        );
                        let pos = body.world_position_dvec3();
                        let stride = (pos - last).dot(forward);
                        let speed = f64::from(super::WALK_SPEED * dt);
                        assert!(
                            body.on_ground && (pos.y - start.y).abs() < 0.002,
                            "x={x}, yaw={yaw}, {i}: {pos:?} from {start:?}"
                        );
                        if i > ticks / 4 {
                            assert!(
                                (stride - speed).abs() < speed * 0.01,
                                "x={x}, yaw={yaw}, {i}: {stride} vs {speed}"
                            );
                        }
                        last = pos;
                    }
                    assert!((last - start).dot(forward) > 9.4);
                    let reference = *end.get_or_insert(last);
                    assert!(
                        last.distance(reference) < 0.002,
                        "{last:?} vs {reference:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn jumping_while_walking_keeps_the_eye_on_one_continuous_arc() {
        let materials = cosmos_compiled_assets::materials();
        let gravity =
            super::GravityContext::spherical(glam::DVec3::ZERO, 3.6745e18, 5000.0, 8000.0);
        let world = walking_course(0);
        let mut body = PlayerBody::spawn_at(WorldPos {
            x: 0,
            y: 5000,
            z: 0,
        });
        let mut last = body.world_position_dvec3();
        let mut landings = 0;
        let mut peak = last.y;
        for frame in 0..240 {
            let dt = [1.0 / 120.0, 1.0 / 40.0][frame % 2];
            let airborne = !body.on_ground;
            body.step_with_gravity(
                &world,
                &materials,
                MoveIntent {
                    forward: 1.0,
                    jump: frame >= 40,
                    ..idle(0.0)
                },
                &gravity,
                dt,
            );
            let now = body.world_position_dvec3();
            assert!(now.z <= last.z && last.z - now.z <= f64::from(super::WALK_SPEED * dt) + 0.001);
            assert!(
                (now.y - last.y).abs() <= f64::from(super::JUMP_SPEED * dt) + 0.001,
                "{frame}: {last:?} -> {now:?}"
            );
            let (cell, eye) = body.eye();
            let delta = cosmos_engine::player_sim::relative_position_m(cell, eye, body.voxel)
                - body.offset.as_dvec3();
            assert!((delta.length() - f64::from(super::EYE_HEIGHT)).abs() < 1e-6);
            if airborne && body.on_ground && frame > 40 {
                landings += 1;
            }
            peak = peak.max(now.y);
            last = now;
        }
        assert_eq!(landings, 1);
        assert!((5001.81..5001.86).contains(&peak), "{peak}");
        assert!(body.on_ground && last.z < -18.0);
    }

    #[test]
    fn side_contacts_preserve_ascent_and_descent_but_a_ceiling_stops_ascent() {
        let materials = cosmos_compiled_assets::materials();
        // One sign leans into the wall going up. The other leans into it
        // on the way down. A held jump must land just once in both cases.
        for tilt in [-0.001, 0.001, -0.15, 0.15] {
            let gravity = super::GravityContext::uniform(glam::Vec3::new(0.0, -9.81, tilt));
            for roof in [false, true] {
                let mut world = world_with_floor();
                for y in 0..12 {
                    solid_at(&mut world, 0, y, -2);
                }
                if roof {
                    for z in -1..2 {
                        solid_at(&mut world, 0, 2, z);
                    }
                }
                let mut body = PlayerBody::spawn_at(ORIGIN);
                let dt = 1.0 / 120.0;
                let mut apex = 0.0_f64;
                let mut landings = 0;
                for frame in 0..260 {
                    let before = body.world_position_dvec3();
                    let airborne = !body.on_ground;
                    let jump = frame >= 60;
                    body.step_with_gravity(
                        &world,
                        &materials,
                        MoveIntent {
                            forward: 1.0,
                            jump,
                            ..idle(0.0)
                        },
                        &gravity,
                        dt,
                    );
                    let pos = body.world_position_dvec3();
                    assert!(
                        pos.distance(before) < 0.09,
                        "tilt {tilt} frame {frame} {before:?} -> {pos:?}"
                    );
                    if jump {
                        apex = apex.max(pos.y);
                        landings += usize::from(airborne && body.on_ground);
                    } else if frame >= 45 {
                        assert!(
                            body.on_ground && pos.y < 0.01,
                            "wall climb {pos:?} at {tilt}"
                        );
                    }
                }
                let expected = if roof { 0.18..0.24 } else { 1.65..1.94 };
                assert!(
                    expected.contains(&apex),
                    "tilt {tilt}, roof {roof}, apex {apex}"
                );
                assert_eq!(landings, 1, "tilt {tilt}, roof {roof}");
                assert!(body.on_ground && body.world_position_dvec3().y < 0.01);
            }
        }
    }

    #[test]
    fn a_wall_arriving_against_the_shoulder_pushes_sideways() {
        let materials = cosmos_compiled_assets::materials();
        let mut world = world_with_floor();
        let mut body = PlayerBody::spawn_at(ORIGIN);
        body.offset.x = 0.75;
        for y in 1..16 {
            solid_at(&mut world, 1, y, 0);
        }
        body.step(&world, &materials, idle(0.0), 1.0 / 60.0);
        let pos = body.world_position_dvec3();
        assert!(
            (pos.x - 0.70).abs() < 0.001 && pos.y.abs() < 0.001,
            "{pos:?}"
        );
        assert!(body.on_ground);
    }

    #[test]
    fn a_south_pole_crossing_preserves_the_players_heading() {
        let mut body = PlayerBody::spawn_at(ORIGIN);
        let mut previous: Option<glam::Vec3> = None;
        // Pass 1 cm from the pole on a five-kilometre planet.
        for i in -50_i16..=50 {
            let up = glam::Vec3::new(f32::from(i) * 0.04, -5000.0, 0.01).normalize();
            body.align_up(up);
            let (forward, right) = super::tangent_basis(0.4, body.frame());
            assert!((right.cross(forward) - up).length() < 1e-5);
            if let Some(last) = previous {
                assert!(
                    last.distance(forward) < 1e-4,
                    "{i}: {last:?} -> {forward:?}"
                );
            }
            previous = Some(forward);
        }
    }

    #[test]
    fn tangent_motion_remains_orthogonal_to_gravity_near_both_poles() {
        for pole in [-1.0, 1.0] {
            for offset in [0.0, 0.000_01, 0.001, 0.002] {
                let up = glam::Vec3::new(offset, pole, -offset * 0.5).normalize();
                let (forward, right) = super::tangent_basis(1.0, super::rotation_from_y_to(up));
                assert!(forward.dot(up).abs() < 1e-6 && right.dot(up).abs() < 1e-6);
                assert!((right.cross(forward) - up).length() < 1e-6);
            }
        }
    }

    #[test]
    fn a_walkable_riser_lifts_over_time_and_a_low_ceiling_prevents_the_step() {
        let materials = cosmos_compiled_assets::materials();
        for roof in [false, true] {
            let mut world = world_with_floor();
            for z in -12..=-3 {
                solid_at(&mut world, 0, 0, z);
                if roof {
                    solid_at(&mut world, 0, 2, z);
                }
            }
            let mut body = PlayerBody::spawn_at(ORIGIN);
            let mut last = body.world_position_dvec3();
            for _ in 0..100 {
                body.step(
                    &world,
                    &materials,
                    MoveIntent {
                        forward: 1.0,
                        ..idle(0.0)
                    },
                    1.0 / 60.0,
                );
                let p = body.world_position_dvec3();
                assert!(
                    p.distance(last) < 0.15,
                    "discontinuous step: {last:?} -> {p:?}"
                );
                last = p;
            }
            assert!(body.on_ground);
            if roof {
                assert!(last.z > -2.0 && last.y < 0.001, "{last:?}");
            } else {
                assert!(last.z < -4.0 && (last.y - 1.0).abs() < 0.001, "{last:?}");
            }
        }
    }

    #[test]
    fn inclined_steps_follow_the_face_and_let_go_without_input() {
        let materials = cosmos_compiled_assets::materials();
        let mut world = world_with_floor();
        for x in -3..=3 {
            for z in -12..=-3 {
                solid_at(&mut world, x, 0, z);
            }
        }
        // Tilt gravity both into and away from the wall. A slight tilt
        // gives near-simultaneous contact with the wall and the floor.
        for tilt in [-0.6, -0.02, 0.0, 0.02, 0.6] {
            let gravity = super::GravityContext::uniform(glam::Vec3::new(0.0, -9.81, 9.81 * tilt));
            for hz in [30_u16, 60, 120] {
                let dt = 1.0 / f32::from(hz);
                let mut body =
                    PlayerBody::spawn_on_surface_with_gravity(&world, &materials, ORIGIN, &gravity);
                for _ in 0..hz / 2 {
                    body.step_with_gravity(&world, &materials, idle(0.0), &gravity, dt);
                }
                let floor = body.world_position_dvec3().y;
                let walk = MoveIntent {
                    forward: 1.0,
                    ..idle(0.0)
                };
                let mut last = body.world_position_dvec3();
                // On the flat sections the projected tangent speed is
                // WALK_SPEED. A step cannot outpace the stride on that face.
                let stride = f64::from(super::WALK_SPEED * dt / body.local_up().y);
                let mut released = None;
                for _ in 0..hz * 2 {
                    body.step_with_gravity(&world, &materials, walk, &gravity, dt);
                    let pos = body.world_position_dvec3();
                    assert!(
                        pos.distance(last) <= stride + 0.001 && pos.y >= last.y - 0.001,
                        "stride {last:?} -> {pos:?} at {hz} Hz, tilt={tilt}"
                    );
                    last = pos;
                    if pos.y > floor + 0.4 && released.is_none() {
                        assert!(!body.is_on_ground());
                        released = Some(body);
                    }
                }
                assert!(
                    body.is_on_ground() && last.z < -4.0 && (last.y - floor - 1.0).abs() < 0.001,
                    "failed to clear riser at {hz} Hz, tilt={tilt}: {body:?}"
                );

                let mut stopped = released.expect("partway up the riser");
                for _ in 0..hz {
                    stopped.step_with_gravity(&world, &materials, idle(0.0), &gravity, dt);
                }
                assert!(
                    stopped.is_on_ground()
                        && (stopped.world_position_dvec3().y - floor).abs() < 0.001,
                    "lost floor at {hz} Hz, tilt={tilt}: {stopped:?}"
                );
            }
        }
    }

    #[test]
    fn frozen_water_supports_the_capsule_and_meltwater_immerses_it() {
        let materials = cosmos_compiled_assets::materials();
        let water = materials.id_of("water").unwrap();
        let ice = materials.id_of("ice").unwrap();
        let mut world = world_with_floor();
        let phase = |world: &VoxelWorld| {
            super::Immersion::sample(
                world,
                &materials,
                ORIGIN,
                glam::Vec3::new(0.5, 0.0, 0.5),
                glam::DVec3::Y,
            )
        };
        world.set_voxel(ORIGIN, Voxel::new(water, 0, 0, 260.0, 101_325.0));
        assert!(!phase(&world).swimming());
        assert!(cosmos_engine::player_sim::is_solid_voxel(
            &world, &materials, ORIGIN
        ));
        world.set_voxel(ORIGIN, Voxel::new(0, ice, 255, 285.0, 101_325.0));
        assert!(phase(&world).swimming());
        assert!(!cosmos_engine::player_sim::is_solid_voxel(
            &world, &materials, ORIGIN
        ));
    }

    fn idle(yaw: f32) -> MoveIntent {
        MoveIntent {
            yaw,
            ..MoveIntent::default()
        }
    }

    #[test]
    fn held_strokes_surface_and_dive_along_each_radial_axis() {
        use cosmos_core::direction::Direction;
        use glam::Vec3;

        let materials = cosmos_compiled_assets::materials();
        let water = materials.id_of("water").unwrap();
        let air = materials.id_of("air").unwrap();
        for axis in Direction::all() {
            let (x, y, z) = axis.offset();
            let up = glam::IVec3::new(x, y, z).as_vec3();
            let gravity = super::GravityContext::uniform(-9.81 * up);
            let mut world = VoxelWorld::new();
            for layer in -2..8 {
                let cell = up.as_ivec3() * layer;
                let pos = WorldPos {
                    x: i64::from(cell.x),
                    y: i64::from(cell.y),
                    z: i64::from(cell.z),
                };
                let fluid = if layer < 4 { water } else { air };
                world.set_voxel(pos, Voxel::new(0, fluid, 255, 293.0, 101_325.0));
            }
            let mut body = PlayerBody::spawn_at(ORIGIN);
            body.offset = Vec3::splat(0.5);
            let phase = |body: &PlayerBody| {
                super::Immersion::sample(&world, &materials, body.voxel, body.offset, up.as_dvec3())
            };
            assert!(phase(&body).eye_underwater());
            for _ in 0..180 {
                body.step_with_gravity(
                    &world,
                    &materials,
                    MoveIntent {
                        jump: true,
                        ..idle(0.0)
                    },
                    &gravity,
                    1.0 / 60.0,
                );
            }
            assert!(
                !phase(&body).eye_underwater(),
                "still underwater on {axis:?}"
            );
            assert!(phase(&body).swimming(), "flew away from water on {axis:?}");
            for _ in 0..90 {
                body.step_with_gravity(
                    &world,
                    &materials,
                    MoveIntent {
                        crouch: true,
                        ..idle(0.0)
                    },
                    &gravity,
                    1.0 / 60.0,
                );
            }
            assert!(phase(&body).eye_underwater(), "did not dive on {axis:?}");
        }
    }

    #[test]
    fn a_surface_stroke_clears_one_bank_but_never_a_wall_or_a_low_roof() {
        use cosmos_core::direction::Direction;
        use glam::{IVec3, Vec3};

        let materials = cosmos_compiled_assets::materials();
        let sand = materials.id_of("sand").unwrap();
        let water = materials.id_of("water").unwrap();
        for axis in Direction::all() {
            let unit = |direction: Direction| {
                let (x, y, z) = direction.offset();
                IVec3::new(x, y, z).as_vec3()
            };
            let up = unit(axis);
            let east = unit(axis.surface_direction(Direction::PosX));
            let gravity = super::GravityContext::uniform(-9.81 * up);
            let terrain_frame = super::rotation_from_y_to(up);
            let forward = terrain_frame * Vec3::NEG_Z;
            let right = terrain_frame * Vec3::X;
            let at = |x, y| axis.surface_offset(ORIGIN, x, y, 0);
            for (height, fill, roof) in [
                (1, 255, false),
                (1, 240, false),
                (0, 128, false),
                (2, 255, false),
                (1, 255, true),
            ] {
                let mut world = VoxelWorld::new();
                for x in -1..=1 {
                    for y in -5..0 {
                        let level = if y == -1 { fill } else { 255 };
                        world.set_voxel(at(x, y), Voxel::new(0, water, level, 293.0, 101_325.0));
                    }
                }
                for x in 2..=20 {
                    for y in -5..height {
                        world.set_voxel(at(x, y), Voxel::solid(sand));
                    }
                    if roof {
                        world.set_voxel(at(x, height + 1), Voxel::solid(sand));
                    }
                }
                let terrain = Terrain {
                    world: &world,
                    materials: &materials,
                    gravity: &gravity,
                };
                let mut body = PlayerBody::spawn_at(at(0, -3));
                body.offset = Vec3::splat(0.5);
                let intent = MoveIntent {
                    jump: true,
                    forward: east.dot(forward),
                    right: east.dot(right),
                    ..idle(0.0)
                };
                let mut last = body.world_position_dvec3();
                let mut landed = false;
                for frame in 0..240 {
                    let dt = [1.0 / 120.0, 1.0 / 40.0][frame % 2];
                    body.step_with_gravity(&world, &materials, intent, &gravity, dt);
                    let now = body.world_position_dvec3();
                    assert!(
                        now.distance(last) <= f64::from(super::WALK_SPEED * dt) + 0.001,
                        "{axis:?} {frame}: {last:?} -> {now:?}"
                    );
                    assert!(!body.intersects(&terrain));
                    assert!(
                        !landed || body.on_ground,
                        "held jump relaunched on {axis:?}"
                    );
                    landed |= body.on_ground;
                    last = now;
                }
                let advance = last.dot(east.as_dvec3());
                if roof || height == 2 {
                    assert!(
                        !landed && body.swimming && advance < 2.0,
                        "{axis:?}: {last:?}"
                    );
                } else {
                    assert!(
                        landed && !body.swimming && advance > 5.0,
                        "{axis:?} {height}: {last:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn air_density_and_shallow_water_do_not_trigger_swimming() {
        let materials = cosmos_compiled_assets::materials();
        let water = materials.id_of("water").unwrap();
        let air = materials.id_of("air").unwrap();
        let mut world = world_with_floor();
        let mut body = PlayerBody::spawn_at(ORIGIN);
        let head = WorldPos { y: 1, ..ORIGIN };
        world.set_voxel(head, Voxel::new(0, air, 255, 293.0, 101_325.0));
        for (fluid, level) in [(air, 255), (water, 32)] {
            world.set_voxel(ORIGIN, Voxel::new(0, fluid, level, 293.0, 101_325.0));
            body.step(&world, &materials, idle(0.0), 1.0 / 60.0);
            assert!(body.is_on_ground());
            let sample = super::Immersion::sample(
                &world,
                &materials,
                body.voxel,
                body.offset,
                glam::DVec3::Y,
            );
            assert!(!sample.swimming() && !sample.eye_underwater());
        }
        for (level, submerged) in [(157, false), (159, true)] {
            world.set_voxel(head, Voxel::new(0, water, level, 293.0, 101_325.0));
            let sample = super::Immersion::sample(
                &world,
                &materials,
                body.voxel,
                body.offset,
                glam::DVec3::Y,
            );
            assert_eq!(sample.eye_underwater(), submerged);
        }
    }

    /// A spawn point inside terrain must not trap the player.
    #[test]
    fn spawning_inside_terrain_lifts_the_body_clear() {
        let materials = cosmos_compiled_assets::materials();
        let mut world = world_with_floor();
        // Fill the spawn column solid from y = 0 to y = 5.
        for y in 0..6 {
            solid_at(&mut world, 0, y, 0);
        }
        let body = PlayerBody::spawn_on_surface(&world, &materials, ORIGIN);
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
                &materials,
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
        let materials = cosmos_compiled_assets::materials();
        let mut world = world_with_floor();
        let mut body = PlayerBody::spawn_at(ORIGIN);
        for _ in 0..30 {
            body.step(&world, &materials, idle(0.0), 1.0 / 60.0);
        }
        assert!(body.on_ground);

        // Bury it: fill the voxels it occupies, as a streamed-in chunk would.
        for y in 0..3 {
            solid_at(&mut world, 0, y, 0);
        }
        assert!(body.intersects(&Terrain {
            world: &world,
            materials: &materials,
            gravity: &super::GravityContext::flat_world(),
        }));

        let before = body.voxel();
        for _ in 0..120 {
            body.step(
                &world,
                &materials,
                MoveIntent {
                    forward: 1.0,
                    ..MoveIntent::default()
                },
                1.0 / 60.0,
            );
        }
        assert!(
            !body.intersects(&Terrain {
                world: &world,
                materials: &materials,
                gravity: &super::GravityContext::flat_world(),
            }),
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
        let materials = cosmos_compiled_assets::materials();
        let world = world_with_floor();
        let mut body = PlayerBody::spawn_at(WorldPos { x: 0, y: 4, z: 0 });
        for _ in 0..240 {
            body.step(&world, &materials, idle(0.0), 1.0 / 60.0);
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
        let materials = cosmos_compiled_assets::materials();
        let world = world_with_floor();
        let mut body = PlayerBody::spawn_at(ORIGIN);
        for _ in 0..600 {
            body.step(&world, &materials, idle(0.0), 1.0 / 60.0);
        }
        assert_eq!(body.voxel().y, 0);
    }

    /// The bug this replaces: forward used to snap to a compass axis, so a
    /// camera facing 45 degrees moved along one axis only.
    #[test]
    fn walking_forward_follows_the_camera_rather_than_an_axis() {
        let materials = cosmos_compiled_assets::materials();
        let world = world_with_floor();
        let mut body = PlayerBody::spawn_at(ORIGIN);
        let yaw = std::f32::consts::FRAC_PI_4;
        for _ in 0..60 {
            body.step(
                &world,
                &materials,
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
        let materials = cosmos_compiled_assets::materials();
        let mut world = world_with_floor();
        // Wall along x = 2, spanning the body's full height.
        for y in 0..=2 {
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
                &materials,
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
    fn held_jump_lands_once_and_rearms_on_release() {
        let materials = cosmos_compiled_assets::materials();
        let world = world_with_floor();
        for hz in [30.0, 60.0, 144.0] {
            let mut body = PlayerBody::spawn_at(ORIGIN);
            let dt = 1.0 / hz;
            let held = MoveIntent {
                jump: true,
                ..idle(0.0)
            };
            body.step(&world, &materials, idle(0.0), dt);
            body.step(&world, &materials, held, dt);
            assert!(!body.on_ground);
            let mut landed = false;
            for _ in 0..480 {
                body.step(&world, &materials, held, dt);
                if landed {
                    assert!(body.on_ground);
                }
                landed |= body.on_ground;
            }
            assert!(landed);
            body.step(&world, &materials, idle(0.0), dt);
            body.step(&world, &materials, held, dt);
            assert!(!body.on_ground);
        }
    }

    #[test]
    fn jumping_leaves_the_ground_and_returns_to_it() {
        let materials = cosmos_compiled_assets::materials();
        let world = world_with_floor();
        let mut body = PlayerBody::spawn_at(ORIGIN);
        for _ in 0..30 {
            body.step(&world, &materials, idle(0.0), 1.0 / 60.0);
        }
        assert!(body.on_ground);
        body.step(
            &world,
            &materials,
            MoveIntent {
                jump: true,
                ..MoveIntent::default()
            },
            1.0 / 60.0,
        );
        assert!(!body.on_ground, "jump did not leave the ground");
        let mut peak = body.eye().0.y;
        for _ in 0..120 {
            body.step(&world, &materials, idle(0.0), 1.0 / 60.0);
            peak = peak.max(body.voxel().y);
        }
        assert!(peak >= 1, "jump did not clear a voxel, peak = {peak}");
        assert!(body.on_ground, "body never came back down");
        assert_eq!(body.voxel().y, 0);
    }

    /// A long frame must not let the body pass through the floor.
    #[test]
    fn a_long_frame_is_substepped_rather_than_tunnelling() {
        let materials = cosmos_compiled_assets::materials();
        let world = world_with_floor();
        let mut body = PlayerBody::spawn_at(WorldPos { x: 0, y: 20, z: 0 });
        // One enormous step: without substepping this falls far past the floor.
        body.step(&world, &materials, idle(0.0), 1.0);
        assert!(
            body.voxel().y >= 0,
            "body tunnelled to y = {}",
            body.voxel().y
        );
    }

    #[test]
    fn creative_flight_hovers_without_gravity_and_ascends_with_jump() {
        let materials = cosmos_compiled_assets::materials();
        let world = world_with_floor();
        let mut body = PlayerBody::spawn_at(WorldPos { x: 0, y: 8, z: 0 });
        assert!(body.toggle_flying());
        assert!(body.is_flying());

        // Hovering in mid-air must not drop under gravity.
        for _ in 0..60 {
            body.step(&world, &materials, idle(0.0), 1.0 / 60.0);
        }
        assert!(body.is_flying());
        assert_eq!(body.voxel().y, 8, "hovering body drifted vertically");

        // Holding jump ascends smoothly.
        for _ in 0..30 {
            body.step(
                &world,
                &materials,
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
        let materials = cosmos_compiled_assets::materials();
        let world = world_with_floor();
        let mut body = PlayerBody::spawn_at(WorldPos { x: 0, y: 3, z: 0 });
        body.set_flying(true);
        for _ in 0..90 {
            body.step(
                &world,
                &materials,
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

    #[test]
    fn terra_radial_gravity_matches_si_surface_and_inverse_square_falloff() {
        use super::GravityContext;
        use glam::DVec3;

        let terra = GravityContext::spherical(DVec3::ZERO, 3.6745e18, 5000.0, 8000.0);
        let g_surface = terra.gravity_magnitude_at(DVec3::new(0.0, 5000.0, 0.0));
        assert!(
            (g_surface - 9.81).abs() < 0.01,
            "Terra surface gravity must be ~9.81 m/s², got {g_surface}"
        );

        let g_double_r = terra.gravity_magnitude_at(DVec3::new(10000.0, 0.0, 0.0));
        assert!(
            g_surface.mul_add(-0.25, g_double_r).abs() < 1e-4,
            "inverse-square falloff at 2R must be g/4, got {g_double_r}"
        );

        assert!(!terra.is_microgravity(DVec3::new(0.0, 5000.0, 0.0)));
        assert!(!terra.is_microgravity(DVec3::new(0.0, 12999.0, 0.0)));
        assert!(terra.is_microgravity(DVec3::new(0.0, 13001.0, 0.0)));
    }

    #[test]
    fn radial_gravity_pulls_toward_planet_center_on_equator_and_allows_walking_and_jumping() {
        use super::GravityContext;
        use glam::{DVec3, Vec3};

        let materials = cosmos_compiled_assets::materials();
        // Build a vertical wall of ground at x = 4999 on the +X equator of Terra (center at 0,0,0).
        let mut world = VoxelWorld::new();
        for y in -12..=12 {
            for z in -12..=12 {
                solid_at(&mut world, 4999, y, z);
            }
        }
        let terra = GravityContext::spherical(DVec3::ZERO, 3.6745e18, 5000.0, 8000.0);
        let mut body = PlayerBody::spawn_on_surface_with_gravity(
            &world,
            &materials,
            WorldPos {
                x: 5003,
                y: 0,
                z: 0,
            },
            &terra,
        );

        // Fall radially inward (-X) onto the x = 4999 equator surface.
        for _ in 0..180 {
            body.step_with_gravity(&world, &materials, idle(0.0), &terra, 1.0 / 60.0);
        }
        assert!(body.is_on_ground(), "body never landed on +X equator");
        assert_eq!(
            body.voxel().x,
            5000,
            "feet should rest on x=5000 above x=4999 equator ground"
        );
        assert!(
            (body.local_up() - Vec3::X).length() < 1e-3,
            "local_up on +X equator should be +X, got {:?}",
            body.local_up()
        );

        // Jump radially outward (+X) and land back on the equator.
        body.step_with_gravity(
            &world,
            &materials,
            MoveIntent {
                jump: true,
                ..MoveIntent::default()
            },
            &terra,
            1.0 / 60.0,
        );
        assert!(!body.is_on_ground(), "radial jump did not leave equator");
        let mut peak_x = body.voxel().x;
        for _ in 0..120 {
            body.step_with_gravity(&world, &materials, idle(0.0), &terra, 1.0 / 60.0);
            peak_x = peak_x.max(body.voxel().x);
        }
        assert!(
            peak_x >= 5001,
            "radial jump did not clear a voxel, peak_x = {peak_x}"
        );
        assert!(body.is_on_ground(), "body did not land back on equator");
        assert_eq!(body.voxel().x, 5000);

        // Walk tangentially along the equator surface without falling off or sinking.
        let before = body.voxel();
        for _ in 0..60 {
            body.step_with_gravity(
                &world,
                &materials,
                MoveIntent {
                    forward: 1.0,
                    ..MoveIntent::default()
                },
                &terra,
                1.0 / 60.0,
            );
        }
        assert_eq!(body.voxel().x, 5000, "equator walk drifted radially");
        assert!(
            body.voxel().y != before.y || body.voxel().z != before.z,
            "body failed to walk tangentially along equator"
        );
    }

    #[test]
    fn microgravity_above_atmosphere_engages_eva_6dof_jetpack_with_damping() {
        use super::GravityContext;
        use glam::DVec3;

        let materials = cosmos_compiled_assets::materials();
        let world = VoxelWorld::new();
        let terra = GravityContext::spherical(DVec3::ZERO, 3.6745e18, 5000.0, 8000.0);
        // 9000 m AGL (r = 14000 m > 5000 + 8000 = 13000 m): above Terra's atmosphere.
        let start = WorldPos {
            x: 0,
            y: 14_000,
            z: 0,
        };
        let mut body = PlayerBody::spawn_at(start);

        // Thrust forward, right, and up simultaneously in 6-DoF EVA mode.
        for _ in 0..60 {
            body.step_with_gravity(
                &world,
                &materials,
                MoveIntent {
                    forward: 1.0,
                    right: 1.0,
                    jump: true,
                    ..MoveIntent::default()
                },
                &terra,
                1.0 / 60.0,
            );
        }
        assert!(
            body.is_eva_mode(),
            "EVA mode must engage automatically above planet atmosphere"
        );
        let moved = body.voxel();
        assert!(moved.z < start.z, "EVA forward thrust failed: {moved:?}");
        assert!(moved.x > start.x, "EVA right thrust failed: {moved:?}");
        assert!(moved.y > start.y, "EVA up thrust failed: {moved:?}");

        let speed_after_burn = body.velocity().length();
        assert!(
            speed_after_burn > 3.0,
            "EVA thrust did not accelerate body: {speed_after_burn}"
        );

        // Coast with no input: gentle inertial damping must bring velocity smoothly down.
        for _ in 0..240 {
            body.step_with_gravity(&world, &materials, idle(0.0), &terra, 1.0 / 60.0);
        }
        let speed_after_coast = body.velocity().length();
        assert!(
            speed_after_coast < speed_after_burn * 0.1,
            "EVA inertial damping did not settle velocity: before={speed_after_burn}, after={speed_after_coast}"
        );

        // Thrust down with crouch to confirm full 6-DoF control.
        let y_before_down = body.voxel().y;
        for _ in 0..60 {
            body.step_with_gravity(
                &world,
                &materials,
                MoveIntent {
                    crouch: true,
                    ..MoveIntent::default()
                },
                &terra,
                1.0 / 60.0,
            );
        }
        assert!(
            body.voxel().y < y_before_down,
            "EVA crouch/down thrust failed"
        );
    }

    #[test]
    fn digging_floor_underfoot_falls_smoothly_without_single_frame_teleport() {
        let materials = cosmos_compiled_assets::materials();
        let mut world = world_with_floor();
        // Secondary catch floor 1 m below (at y = -2).
        for z in -4..=4 {
            for x in -4..=4 {
                solid_at(&mut world, x, -2, z);
            }
        }
        let mut body = PlayerBody::spawn_at(ORIGIN);
        for _ in 0..30 {
            body.step(&world, &materials, idle(0.0), 1.0 / 60.0);
        }
        assert!(body.is_on_ground());
        assert_eq!(body.voxel().y, 0);

        // Dig out the block directly underneath the standing player.
        world.set_voxel(WorldPos { x: 0, y: -1, z: 0 }, Voxel::VACUUM);

        // Even if the first frame stalls to 0.25 s (e.g. chunk rebuild), clamping +
        // 120 Hz substepping must NEVER teleport >= 0.5 m in one frame.
        let y_start = body.world_position_dvec3().y;
        body.step(&world, &materials, idle(0.0), 0.25);
        let first_frame_drop = y_start - body.world_position_dvec3().y;
        assert!(
            first_frame_drop > 0.0 && first_frame_drop < 0.05,
            "first frame after digging floor must fall smoothly, dropped {first_frame_drop} m"
        );
        assert!(
            !body.is_on_ground(),
            "body must still be smoothly airborne after first frame"
        );

        // Now verify full 1.0 m drop timing from rest at 60 Hz (~0.45 s under 9.81 m/s²).
        let mut smooth_body = PlayerBody::spawn_at(ORIGIN);
        for _ in 0..10 {
            smooth_body.step(&world, &materials, idle(0.0), 1.0 / 60.0);
        }
        // Reset cleanly onto y = 0 with floor removed.
        let mut drop_body = PlayerBody::spawn_at(ORIGIN);
        let mut elapsed = 0.0_f32;
        let mut prev_y = drop_body.world_position_dvec3().y;
        let mut intermediate_samples = 0u32;
        while !drop_body.is_on_ground() && elapsed < 2.0 {
            drop_body.step(&world, &materials, idle(0.0), 1.0 / 60.0);
            elapsed += 1.0 / 60.0;
            let y = drop_body.world_position_dvec3().y;
            assert!(
                y <= prev_y + 1e-6,
                "falling body must descend monotonically: prev={prev_y}, y={y}"
            );
            assert!(
                prev_y - y < 0.15,
                "single 60 Hz frame must never jump vertically by {} m",
                prev_y - y
            );
            if y < -0.1 && y > -0.9 {
                intermediate_samples += 1;
            }
            prev_y = y;
        }
        assert!(drop_body.is_on_ground(), "body never landed on lower floor");
        assert_eq!(drop_body.voxel().y, -1);
        assert!(
            (0.40..=0.52).contains(&elapsed),
            "1.0 m fall at 9.81 m/s² should take ~0.45 s, took {elapsed:.3} s"
        );
        assert!(
            intermediate_samples >= 10,
            "1.0 m fall should span many intermediate frames, got {intermediate_samples}"
        );
    }
}
