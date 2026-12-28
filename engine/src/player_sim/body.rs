//! Spherical radial [`PlayerBody`] physics and locomotion.
//!
//! Aligns the player's local vertical axis `up` continuously to the dominant gravitational
//! body's outward radial unit normal `r_hat = normalize(pos - planet.center)` using parallel
//! transport (`DQuat::from_rotation_arc`), eliminating gimbal lock across all six hemispheres
//! and both poles. Supports 1 m radial ledge auto-step, fluid-buoyancy swimming, surface
//! climbing, 6-DoF zero-G EVA jetpack thrust, and leg-first radial fall impact detection.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::suboptimal_flops
)]

mod shore;

pub use shore::ShoreClimb;

use cosmos_core::coord::WorldPos;
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::voxel::MaterialId;
use cosmos_planet::PlanetDef;
use cosmos_voxel::VoxelWorld;
use glam::{DQuat, DVec3, Vec3};
use serde::{Deserialize, Serialize};

/// Player collision capsule radius in SI metres (diameter `0.6 m`, fits within a `1 m` voxel).
pub const PLAYER_CAPSULE_RADIUS_M: f64 = 0.30;

/// Player standing height in SI metres (`1.8 m`, occupies ~2 vertical voxels).
pub const PLAYER_HEIGHT_M: f64 = 1.80;

/// First-person camera eye height above feet along radial `+up` in SI metres.
pub const PLAYER_EYE_HEIGHT_M: f64 = 1.62;

/// Base walking speed in SI `m/s`.
pub const BASE_WALK_SPEED_MPS: f64 = 4.8;

/// Sprint speed multiplier over base walk speed.
pub const SPRINT_SPEED_MULTIPLIER: f64 = 1.5;

/// Base radial jump launch speed in SI `m/s` (reaches ~1.8 m at `9.81 m/s^2`).
pub const BASE_JUMP_SPEED_MPS: f64 = 6.2;

/// Terminal radial fall speed in SI `m/s` to prevent high-velocity tunnelling.
pub const MAX_FALL_SPEED_MPS: f64 = 55.0;

/// Radial landing impact speed threshold (SI `m/s`) above which leg-first fall damage applies.
///
/// Normal jumps (`~6.2 m/s`) land safely below this threshold.
pub const SAFE_LANDING_SPEED_MPS: f64 = 8.5;

/// Fall damage scaling in HP per `m/s` above [`SAFE_LANDING_SPEED_MPS`].
pub const FALL_DAMAGE_PER_MPS: f32 = 8.0;

/// Maximum radial ledge height (SI metres) cleared by automatic step-up.
///
/// `1.25 m` clears both axis-aligned `1 m` ledges and mid-latitude spherical voxel staircases
/// while remaining firmly blocked by `2 m` walls.
pub const AUTO_STEP_MAX_HEIGHT_M: f64 = 1.25;

/// Gravity acceleration magnitude threshold (SI `m/s^2`) below which the player enters zero-G EVA.
pub const ZERO_G_GRAVITY_THRESHOLD_MPS2: f64 = 0.05;

/// Jetpack translation acceleration in zero-G EVA (SI `m/s^2`).
pub const JETPACK_ACCEL_MPS2: f64 = 6.0;

/// Jetpack fuel burn rate at full throttle (fuel units per second).
pub const JETPACK_FUEL_BURN_PER_SEC: f32 = 1.0;

/// Radial climbing speed on adjacent climbable surfaces (SI `m/s`).
pub const CLIMB_SPEED_MPS: f64 = 3.2;

/// Maximum sprint stamina reserve.
pub const MAX_SPRINT_STAMINA: f32 = 100.0;

/// Sprint stamina drain per second while sprinting.
const SPRINT_STAMINA_DRAIN_PER_SEC: f32 = 18.0;

/// Sprint stamina recovery per second when not sprinting.
const SPRINT_STAMINA_REGEN_PER_SEC: f32 = 14.0;

/// Ground horizontal acceleration in SI `m/s^2`.
const GROUND_ACCEL_MPS2: f64 = 38.0;

/// Airborne horizontal acceleration in SI `m/s^2`.
const AIR_ACCEL_MPS2: f64 = 6.0;

/// Swimming horizontal/vertical thrust acceleration in SI `m/s^2`.
const SWIM_ACCEL_MPS2: f64 = 12.0;

/// Swimming maximum speed in SI `m/s`.
const SWIM_MAX_SPEED_MPS: f64 = 3.6;

/// Buoyancy multiplier relative to local gravity at full submersion (`1.15` gives gentle positive
/// buoyancy at depth and neutral equilibrium near the surface).
const SWIM_BUOYANCY_FACTOR: f64 = 1.15;

/// Linear fluid drag rate while submerged (`1/s`).
const SWIM_DRAG_PER_SEC: f64 = 3.5;

/// Length of the player's radial centreline in liquid, expressed as a fraction
/// of standing height. The same sample controls swimming and breathing.
#[derive(Clone, Copy, Debug, Default)]
pub struct Immersion {
    fraction: f64,
    eye_underwater: bool,
    up: DVec3,
}

impl Immersion {
    /// Height of mobile liquid in a voxel in metres. A frozen species
    /// occupies the structural slot. Melted ice retains its species in the
    /// fluid slot, while the levels of gases and plasmas measure density.
    #[must_use]
    pub fn liquid_height(
        voxel: &cosmos_core::voxel::Voxel,
        materials: &MaterialRegistry,
    ) -> Option<f64> {
        (voxel.material == 0
            && voxel.fluid_level > 0
            && voxel.fluid_type != 0
            && !matches!(
                materials[voxel.fluid_type].phase_at_293k,
                Phase::Gas | Phase::Plasma
            ))
        .then(|| cosmos_core::voxel::decode_liquid_fraction(voxel.fluid_level))
    }

    /// Intersect the feet-to-crown segment with liquid cells. Offsets are
    /// relative to the feet voxel, so distant planets retain sub-voxel precision.
    /// `up` is the unit vector opposite local gravity.
    #[must_use]
    pub fn sample(
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        feet: WorldPos,
        offset: Vec3,
        up: DVec3,
    ) -> Self {
        let start = offset.as_dvec3();
        let speed = up.abs();
        // Same cardinal frame and X/Y/Z tie break as the rendered free surface.
        let vertical = if speed.x >= speed.y.max(speed.z) {
            0
        } else {
            usize::from(speed.z > speed.y) + 1
        };
        let mut fraction = 0.0;
        let mut eye_underwater = false;
        let delta = up * PLAYER_HEIGHT_M;
        for (cell, span) in feet.ray_intervals(start.to_array(), delta.to_array()) {
            let voxel = world.get_voxel(cell);
            let Some(fill) = Self::liquid_height(&voxel, materials) else {
                continue;
            };
            let relative = relative_position_m(feet, offset, cell)[vertical];
            let bottom = if up[vertical] > 0.0 {
                relative
            } else {
                1.0 - relative
            };
            let surface = (fill - bottom) / delta[vertical].abs();
            let wet_end = surface.min(span.end);
            fraction += (wet_end - span.start).max(0.0);
            eye_underwater |=
                (span.start..wet_end).contains(&(PLAYER_EYE_HEIGHT_M / PLAYER_HEIGHT_M));
        }
        Self {
            fraction,
            eye_underwater,
            up,
        }
    }

    /// Whether the waterline is above the player's eyes.
    #[must_use]
    pub const fn eye_underwater(self) -> bool {
        self.eye_underwater
    }

    /// Retain ground control in water shallower than the lower shin.
    #[must_use]
    pub fn swimming(self) -> bool {
        self.fraction > 0.15
    }

    /// Integrate radial buoyancy, stroke input and fluid drag over a physics
    /// substep. Tangent input is in units of full swim effort.
    #[must_use]
    pub fn swim_velocity(
        self,
        velocity: DVec3,
        tangent: DVec3,
        vertical: f64,
        gravity_mps2: f64,
        dt: f64,
    ) -> DVec3 {
        // Exact solution for constant acceleration and linear drag during dt.
        // Up/down strokes use 60% of the horizontal acceleration budget.
        let lift = gravity_mps2 * (self.fraction * SWIM_BUOYANCY_FACTOR - 1.0)
            + vertical * (0.6 * SWIM_ACCEL_MPS2);
        let radial = velocity.dot(self.up);
        let sideways = velocity - self.up * radial;
        let radial_step = -(-SWIM_DRAG_PER_SEC * dt).exp_m1();
        let rising = radial + (lift / SWIM_DRAG_PER_SEC - radial) * radial_step;
        let response = SWIM_ACCEL_MPS2 / SWIM_MAX_SPEED_MPS;
        let damping = response + SWIM_DRAG_PER_SEC;
        let terminal = tangent * (SWIM_ACCEL_MPS2 / damping);
        sideways + (terminal - sideways) * -(-damping * dt).exp_m1() + self.up * rising
    }
}

/// Maximum substep duration in SI seconds to prevent tunnelling across thin walls.
const MAX_SUBSTEP_DT_S: f64 = 0.025;

/// Contact bisection iterations for smooth wall/floor sliding.
const CONTACT_BISECTION_STEPS: u32 = 12;

/// Maximum radial depenetration steps when emerging from streamed-in solid terrain.
const MAX_DEPENETRATION_STEPS: u32 = 48;

/// Collision epsilon preventing flush-standing surfaces from reporting overlap.
const SOLID_EPSILON: f64 = 1e-4;

/// A supporting voxel face can tilt at most acos(1/sqrt(3)) from radial up.
const SUPPORT_COS: f64 = 0.577_350_269_189_625_7;

/// Dominant planetary gravitational body driving radial alignment and `g = -G*M/r^2 * r_hat`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GravitySource {
    /// Planet center in shared `i64` voxel coordinates.
    pub center: WorldPos,
    /// Mean surface radius in SI metres.
    pub surface_radius_m: f64,
    /// Gravitational acceleration magnitude at `surface_radius_m` in SI `m/s^2`.
    pub surface_gravity_mps2: f64,
    /// Sphere-of-influence radius in SI metres; beyond this distance gravity drops to zero-G.
    pub soi_radius_m: f64,
}

impl GravitySource {
    /// Creates a gravity source from a [`PlanetDef`] and surface gravity in SI `m/s^2`.
    #[must_use]
    pub fn from_planet(planet: &PlanetDef, surface_gravity_mps2: f64) -> Self {
        let surface_radius_m = (planet.radius.max(1)) as f64;
        let soi_radius_m = surface_radius_m + (planet.atmosphere_height.max(1) as f64) * 4.0;
        Self {
            center: planet.center,
            surface_radius_m,
            surface_gravity_mps2: surface_gravity_mps2.max(0.0),
            soi_radius_m,
        }
    }

    /// Computes radial outward unit vector `r_hat` and gravitational acceleration magnitude
    /// `g(r) = g_surface * (R / r)^2` at world coordinate `(voxel, offset)`.
    ///
    /// Returns `None` outside the sphere of influence or when the position coincides with the
    /// planet center.
    #[must_use]
    pub fn radial_field(&self, voxel: WorldPos, offset: Vec3) -> Option<(DVec3, f64)> {
        let rel = relative_position_m(voxel, offset, self.center);
        let radius = rel.length();
        if radius <= 1e-6 || radius > self.soi_radius_m {
            return None;
        }
        let r_hat = rel / radius;
        let clamped_r = radius.max(1.0);
        let ratio = self.surface_radius_m / clamped_r;
        let accel_mag = self.surface_gravity_mps2 * ratio * ratio;
        Some((r_hat, accel_mag))
    }

    /// Computes the full radial gravitational acceleration vector `g = -G*M/r^2 * r_hat` in SI
    /// `m/s^2`, or [`DVec3::ZERO`] outside the sphere of influence.
    #[must_use]
    pub fn gravity_vector(&self, voxel: WorldPos, offset: Vec3) -> DVec3 {
        self.radial_field(voxel, offset)
            .map_or(DVec3::ZERO, |(r_hat, mag)| -r_hat * mag)
    }
}

/// Locomotion flags and stamina state matching `specs/04b-vegetation-fauna-and-player-body.md`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct MovementState {
    /// Whether the player's feet rest on solid ground along `-up`.
    pub grounded: bool,
    /// Whether the player is currently buoyed/swimming inside a fluid voxel.
    pub swimming: bool,
    /// Whether the player is climbing an adjacent climbable surface.
    pub climbing: bool,
    /// Whether the player is operating in microgravity / zero-G EVA.
    pub zero_g: bool,
    /// Whether the player is actively sprinting this step.
    pub sprinting: bool,
    /// Whether the player's head/eye point is submerged inside a fluid voxel.
    pub head_submerged: bool,
    /// Current sprint stamina reserve (`0.0..=100.0`).
    pub sprint_stamina: f32,
}

impl Default for MovementState {
    fn default() -> Self {
        Self {
            grounded: false,
            swimming: false,
            climbing: false,
            zero_g: false,
            sprinting: false,
            head_submerged: false,
            sprint_stamina: MAX_SPRINT_STAMINA,
        }
    }
}

/// Per-step player movement and orientation input.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct PlayerMoveInput {
    /// Forward/backward movement along local tangent `forward` (`-1.0..=1.0`).
    pub forward: f32,
    /// Right/left strafe along local tangent `right` (`-1.0..=1.0`).
    pub right: f32,
    /// Jump (surface), swim up (water), climb up, or `+up` EVA thrust (zero-G).
    pub jump: bool,
    /// Crouch, swim down (water), or `-up` EVA thrust (zero-G).
    pub crouch: bool,
    /// Sprint toggle (doubles hunger drain, consumes `sprint_stamina`).
    pub sprint: bool,
    /// Zero-G EVA inertial velocity damping assist (consumes jetpack fuel).
    pub stabilize: bool,
    /// Incremental yaw turn around local `up` in radians (clockwise positive).
    pub yaw_delta_rad: f32,
    /// Incremental pitch turn around local `right` in radians (upward positive).
    pub pitch_delta_rad: f32,
    /// Incremental roll turn around local `forward` in radians (active in zero-G EVA).
    pub roll_delta_rad: f32,
}

/// External capability and equipment modifiers passed into [`PlayerBody::step`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BodyMovementModifiers {
    /// Multiplier on movement speed from leg health and armour weight (`0.0..=2.0`).
    pub speed_multiplier: f32,
    /// Multiplier on jump impulse from leg health (`0.0..=1.0`).
    pub jump_multiplier: f32,
    /// Whether jumping is permitted (`false` when both legs are destroyed).
    pub can_jump: bool,
    /// Optional fall-damage absorption fraction from boots (`0.0..=0.5`).
    pub boot_fall_mitigation: f32,
}

impl Default for BodyMovementModifiers {
    fn default() -> Self {
        Self {
            speed_multiplier: 1.0,
            jump_multiplier: 1.0,
            can_jump: true,
            boot_fall_mitigation: 0.0,
        }
    }
}

/// Physics events produced by a single [`PlayerBody::step`] integration.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct BodyStepOutcome {
    /// Radial landing impact speed in SI `m/s` (`0.0` if no landing occurred).
    pub radial_impact_speed_mps: f32,
    /// Raw leg-first fall damage triggered by landing above [`SAFE_LANDING_SPEED_MPS`].
    pub fall_damage: f32,
    /// Number of 1 m radial ledge auto-steps executed during this step.
    pub auto_steps_performed: u32,
    /// Jetpack fuel consumed during zero-G EVA thrust/stabilisation.
    pub jetpack_fuel_consumed: f32,
    /// Fluid submersion fraction (`0.0..=1.0`).
    pub submersion_fraction: f32,
}

/// Spherical-radial continuous player physics body.
///
/// Stores world position as an exact `i64` [`WorldPos`] plus fractional sub-voxel offset in
/// `[0, 1)^3`, together with a gimbal-lock-free orthonormal local basis `(forward, right, up)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerBody {
    /// Integer world voxel containing the player's feet.
    voxel: WorldPos,
    /// Sub-voxel fractional feet offset in `[0.0, 1.0)^3`.
    offset: Vec3,
    /// World-space linear velocity in SI `m/s`.
    velocity: DVec3,
    /// Local unit vertical axis aligned to planetary radial outward `r_hat` (or free 6-DoF in zero-G).
    up: DVec3,
    /// Local unit forward tangent direction orthogonal to `up`.
    forward: DVec3,
    /// Local unit right tangent direction (`forward × up`).
    right: DVec3,
    /// Camera pitch relative to the local tangent plane in radians (clamped on planets).
    pitch_rad: f32,
    /// Current locomotion flags and sprint stamina.
    movement: MovementState,
    /// Remaining EVA backpack jetpack fuel.
    jetpack_fuel: f32,
    jump_held: bool,
    shore: ShoreClimb,
}

impl PlayerBody {
    /// Creates a new [`PlayerBody`] at `spawn` aligned to the optional planetary gravity field.
    #[must_use]
    pub fn spawn_at(spawn: WorldPos, gravity: Option<&GravitySource>) -> Self {
        let offset = Vec3::new(0.5, 0.0, 0.5);
        let up = gravity
            .and_then(|src| src.radial_field(spawn, offset))
            .map_or(DVec3::Y, |(r_hat, _)| r_hat);
        let (forward, right) = initial_tangent_basis(up);
        let zero_g = gravity
            .and_then(|src| src.radial_field(spawn, offset))
            .is_none_or(|(_, mag)| mag < ZERO_G_GRAVITY_THRESHOLD_MPS2);

        Self {
            voxel: spawn,
            offset,
            velocity: DVec3::ZERO,
            up,
            forward,
            right,
            pitch_rad: 0.0,
            movement: MovementState {
                zero_g,
                ..MovementState::default()
            },
            jetpack_fuel: 0.0,
            jump_held: false,
            shore: ShoreClimb::default(),
        }
    }

    /// Creates a new [`PlayerBody`] at `spawn` and lifts it radially along `+up` until clear of
    /// solid voxels.
    #[must_use]
    pub fn spawn_on_surface(
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        spawn: WorldPos,
        gravity: Option<&GravitySource>,
    ) -> Self {
        let mut body = Self::spawn_at(spawn, gravity);
        body.resolve_penetration(world, materials);
        body
    }

    /// Returns the integer voxel occupied by the player's feet.
    #[must_use]
    pub const fn voxel(&self) -> WorldPos {
        self.voxel
    }

    /// Returns the sub-voxel fractional offset in `[0.0, 1.0)^3`.
    #[must_use]
    pub const fn offset(&self) -> Vec3 {
        self.offset
    }

    /// Returns the player's feet position as a `DVec3` in SI metres.
    #[must_use]
    pub fn world_position(&self) -> DVec3 {
        DVec3::new(
            self.voxel.x as f64 + f64::from(self.offset.x),
            self.voxel.y as f64 + f64::from(self.offset.y),
            self.voxel.z as f64 + f64::from(self.offset.z),
        )
    }

    /// Returns the player's eye position as `(WorldPos, Vec3)` along local radial `+up`.
    #[must_use]
    pub fn eye_position(&self) -> (WorldPos, Vec3) {
        normalise_pos(
            self.voxel,
            self.offset.as_dvec3() + self.up * PLAYER_EYE_HEIGHT_M,
        )
    }

    /// Returns the player's world-space linear velocity in SI `m/s`.
    #[must_use]
    pub const fn velocity(&self) -> DVec3 {
        self.velocity
    }

    /// Sets the player's linear velocity in SI `m/s`.
    pub const fn set_velocity(&mut self, velocity: DVec3) {
        self.velocity = velocity;
    }

    /// Applies an instantaneous velocity impulse in SI `m/s`.
    pub fn apply_velocity_impulse(&mut self, delta_v: DVec3) {
        self.velocity += delta_v;
    }

    /// Returns the local radial unit `up` vector.
    #[must_use]
    pub const fn up(&self) -> DVec3 {
        self.up
    }

    /// Returns the local unit `forward` tangent vector.
    #[must_use]
    pub const fn forward(&self) -> DVec3 {
        self.forward
    }

    /// Returns the local unit `right` tangent vector.
    #[must_use]
    pub const fn right(&self) -> DVec3 {
        self.right
    }

    /// Returns the camera view direction incorporating `pitch_rad` around local `right`.
    #[must_use]
    pub fn look_direction(&self) -> DVec3 {
        let q = DQuat::from_axis_angle(self.right, f64::from(self.pitch_rad));
        (q * self.forward).normalize()
    }

    /// Returns the orientation quaternion mapping canonical `(+X=right, +Y=up, -Z=forward)` into
    /// world space.
    #[must_use]
    pub fn orientation(&self) -> DQuat {
        let mat = glam::DMat3::from_cols(self.right, self.up, -self.forward);
        DQuat::from_mat3(&mat).normalize()
    }

    /// Explicitly sets the tangent forward heading projected onto the current tangent plane.
    pub fn set_forward_tangent(&mut self, desired_forward: DVec3) {
        let projected = desired_forward - self.up * desired_forward.dot(self.up);
        if projected.length_squared() > 1e-12 {
            self.forward = projected.normalize();
            self.right = self.forward.cross(self.up).normalize();
        }
    }

    /// Returns the current [`MovementState`].
    #[must_use]
    pub const fn movement(&self) -> MovementState {
        self.movement
    }

    /// Returns remaining zero-G EVA jetpack fuel.
    #[must_use]
    pub const fn jetpack_fuel(&self) -> f32 {
        self.jetpack_fuel
    }

    /// Sets the remaining zero-G EVA jetpack fuel (clamped non-negative).
    pub const fn set_jetpack_fuel(&mut self, fuel: f32) {
        self.jetpack_fuel = fuel.max(0.0);
    }

    /// Advances the body by `dt_seconds` under the given world, materials, gravity source,
    /// climbable material set, player input, and capability modifiers.
    ///
    /// # Panics
    ///
    /// Panics if `dt_seconds` is negative or non-finite.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        gravity: Option<&GravitySource>,
        climbable_materials: &[MaterialId],
        input: PlayerMoveInput,
        modifiers: BodyMovementModifiers,
        dt_seconds: f32,
    ) -> BodyStepOutcome {
        assert!(
            dt_seconds >= 0.0 && dt_seconds.is_finite(),
            "timestep must be finite and non-negative: {dt_seconds}"
        );
        if dt_seconds == 0.0 {
            return BodyStepOutcome::default();
        }

        let dt = f64::from(dt_seconds);
        let substeps = ((dt / MAX_SUBSTEP_DT_S).ceil() as u32).max(1);
        let sub_dt = dt / f64::from(substeps);
        let sub_input = PlayerMoveInput {
            yaw_delta_rad: input.yaw_delta_rad / (substeps as f32),
            pitch_delta_rad: input.pitch_delta_rad / (substeps as f32),
            roll_delta_rad: input.roll_delta_rad / (substeps as f32),
            ..input
        };

        let mut total = BodyStepOutcome::default();
        for _ in 0..substeps {
            let sub = self.step_substep(
                world,
                materials,
                gravity,
                climbable_materials,
                sub_input,
                modifiers,
                sub_dt,
            );
            total.radial_impact_speed_mps = total
                .radial_impact_speed_mps
                .max(sub.radial_impact_speed_mps);
            total.fall_damage += sub.fall_damage;
            total.auto_steps_performed += sub.auto_steps_performed;
            total.jetpack_fuel_consumed += sub.jetpack_fuel_consumed;
            total.submersion_fraction = sub.submersion_fraction;
        }
        total
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn step_substep(
        &mut self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        gravity: Option<&GravitySource>,
        climbable_materials: &[MaterialId],
        input: PlayerMoveInput,
        modifiers: BodyMovementModifiers,
        dt: f64,
    ) -> BodyStepOutcome {
        let mut outcome = BodyStepOutcome::default();
        let jump_pressed = input.jump && !self.jump_held;
        self.jump_held = input.jump;

        // 1. Sample radial gravity and parallel-transport local basis without gimbal lock.
        let field = gravity.and_then(|src| src.radial_field(self.voxel, self.offset));
        let (gravity_mag, in_zero_g) = match field {
            Some((r_hat, mag)) if mag >= ZERO_G_GRAVITY_THRESHOLD_MPS2 => {
                self.align_to_radial_up(r_hat, input.yaw_delta_rad, input.pitch_delta_rad);
                (mag, false)
            }
            _ => {
                self.apply_six_dof_rotation(
                    input.yaw_delta_rad,
                    input.pitch_delta_rad,
                    input.roll_delta_rad,
                );
                (0.0, true)
            }
        };
        self.movement.zero_g = in_zero_g;

        // 2. Recover cleanly if terrain streamed in or edited around the player.
        self.resolve_penetration(world, materials);

        // 3. Detect fluid immersion and climbing contact.
        let immersion = Immersion::sample(world, materials, self.voxel, self.offset, self.up);
        self.movement.head_submerged = immersion.eye_underwater();
        self.movement.swimming = !in_zero_g && immersion.swimming();
        outcome.submersion_fraction = immersion.fraction as f32;

        let wants_climb = !in_zero_g
            && !self.movement.swimming
            && (input.forward > 0.1 || input.jump)
            && self.is_adjacent_to_climbable(world, climbable_materials);
        self.movement.climbing = wants_climb;

        // 4. Sprint stamina management.
        let moving_horizontally = (input.forward.abs() + input.right.abs()) > 0.05;
        let can_sprint = input.sprint
            && moving_horizontally
            && !in_zero_g
            && !self.movement.swimming
            && self.movement.sprint_stamina > 0.0;
        self.movement.sprinting = can_sprint;
        if can_sprint {
            self.movement.sprint_stamina = (self.movement.sprint_stamina
                - SPRINT_STAMINA_DRAIN_PER_SEC * (dt as f32))
                .max(0.0);
        } else {
            self.movement.sprint_stamina = (self.movement.sprint_stamina
                + SPRINT_STAMINA_REGEN_PER_SEC * (dt as f32))
                .min(MAX_SPRINT_STAMINA);
        }

        // 5. Compute forces and velocities per locomotion mode.
        if in_zero_g {
            self.shore = ShoreClimb::default();
            self.movement.grounded = false;
            let vert =
                (if input.jump { 1.0 } else { 0.0 }) - (if input.crouch { 1.0 } else { 0.0 });
            let thrust_vec = self.forward * f64::from(input.forward)
                + self.right * f64::from(input.right)
                + self.up * vert;
            let thrust_mag = thrust_vec.length();
            if thrust_mag > 1e-6 && self.jetpack_fuel > 0.0 {
                let clamped_mag = thrust_mag.min(1.0);
                let dir = thrust_vec / thrust_mag;
                let desired_fuel = (clamped_mag as f32) * JETPACK_FUEL_BURN_PER_SEC * (dt as f32);
                let actual_fuel = desired_fuel.min(self.jetpack_fuel);
                let scale = if desired_fuel > 0.0 {
                    f64::from(actual_fuel / desired_fuel)
                } else {
                    0.0
                };
                self.jetpack_fuel -= actual_fuel;
                outcome.jetpack_fuel_consumed += actual_fuel;
                self.velocity += dir * (JETPACK_ACCEL_MPS2 * clamped_mag * scale * dt);
            }
            if input.stabilize && self.jetpack_fuel > 0.0 {
                let speed = self.velocity.length();
                if speed > 1e-6 {
                    let max_dv = JETPACK_ACCEL_MPS2 * dt;
                    let dv = speed.min(max_dv);
                    let fraction = dv / max_dv;
                    let desired_fuel = (fraction as f32) * JETPACK_FUEL_BURN_PER_SEC * (dt as f32);
                    let actual_fuel = desired_fuel.min(self.jetpack_fuel);
                    let scale = if desired_fuel > 0.0 {
                        f64::from(actual_fuel / desired_fuel)
                    } else {
                        0.0
                    };
                    self.jetpack_fuel -= actual_fuel;
                    outcome.jetpack_fuel_consumed += actual_fuel;
                    self.velocity -= (self.velocity / speed) * (dv * scale);
                }
            }

            // Translate along all 3 local axes with contact sliding.
            self.translate_axis_with_slide(
                world,
                materials,
                self.forward,
                self.velocity.dot(self.forward) * dt,
            );
            self.translate_axis_with_slide(
                world,
                materials,
                self.right,
                self.velocity.dot(self.right) * dt,
            );
            self.translate_axis_with_slide(
                world,
                materials,
                self.up,
                self.velocity.dot(self.up) * dt,
            );
            return outcome;
        }

        // Planetary locomotion (walking / jumping / swimming / climbing).
        let speed_scale = f64::from(modifiers.speed_multiplier.clamp(0.0, 2.0));
        let sprint_scale = if self.movement.sprinting {
            SPRINT_SPEED_MULTIPLIER
        } else {
            1.0
        };
        let tangent_input =
            self.forward * f64::from(input.forward) + self.right * f64::from(input.right);
        let effort = tangent_input.clamp_length_max(1.0) * speed_scale;

        let vertical = f64::from(input.jump) - f64::from(input.crouch);
        if let Some((v, o)) = self.shore.advance(
            world,
            materials,
            (self.voxel, self.offset),
            immersion,
            (effort, vertical),
            dt,
        ) {
            self.voxel = v;
            self.offset = o;
            self.velocity = DVec3::ZERO;
            self.movement.grounded = false;
            self.movement.climbing = true;
            self.movement.swimming = false;
            return outcome;
        }

        // Decompose velocity into radial and tangent components.
        let mut v_radial = self.velocity.dot(self.up);
        let mut v_tangent = self.velocity - self.up * v_radial;

        let mut jumped_this_step = false;
        if self.movement.swimming {
            self.movement.grounded = false;
            let velocity =
                immersion.swim_velocity(self.velocity, effort, vertical, gravity_mag, dt);
            v_radial = velocity.dot(self.up);
            v_tangent = velocity - self.up * v_radial;
        } else {
            let accel = if self.movement.grounded || self.movement.climbing {
                GROUND_ACCEL_MPS2
            } else {
                AIR_ACCEL_MPS2
            };
            let desired = effort * (BASE_WALK_SPEED_MPS * sprint_scale);
            v_tangent += (desired - v_tangent) * (accel * dt).min(1.0);
            if self.movement.climbing {
                self.movement.grounded = false;
                v_radial = CLIMB_SPEED_MPS * speed_scale.max(0.25);
            } else {
                if jump_pressed && self.movement.grounded && modifiers.can_jump {
                    let jump_scale = f64::from(modifiers.jump_multiplier.clamp(0.0, 1.0));
                    if jump_scale > 0.0 {
                        v_radial = BASE_JUMP_SPEED_MPS * jump_scale;
                        self.movement.grounded = false;
                        jumped_this_step = true;
                    }
                }
                v_radial = (v_radial - gravity_mag * dt).max(-MAX_FALL_SPEED_MPS);
            }
        }

        self.velocity = v_tangent + self.up * v_radial;

        // 6. Integrate tangent displacement with 1 m radial ledge auto-step.
        let tangent_disp = v_tangent * dt;
        if let Some((remaining, normal)) = self.sweep(world, materials, tangent_disp) {
            let support = normal.dot(self.up);
            if support >= SUPPORT_COS {
                // A flat face slopes relative to radial up. Follow the face
                // with exactly the unspent tangent displacement.
                let rise = -normal.dot(remaining) / support + SOLID_EPSILON;
                self.sweep(world, materials, remaining + self.up * rise);
            } else if !self.movement.climbing
                && !self.movement.swimming
                && (self.movement.grounded || self.is_supported_below(world, materials, 0.15))
                && self.try_auto_step(world, materials, remaining, normal)
            {
                outcome.auto_steps_performed += 1;
            } else {
                // Slide along the bank without advancing into its face.
                self.sweep(world, materials, remaining - normal * remaining.dot(normal));
            }
        }

        // 7. Integrate radial displacement and resolve landing + fall impact damage.
        let was_grounded = self.movement.grounded;
        let radial_disp = v_radial * dt;
        let moved_radial_full = self.move_radially(world, materials, radial_disp);

        if !moved_radial_full {
            if radial_disp < 0.0 {
                // Landed on solid surface along -up.
                if !was_grounded && !self.movement.swimming && !self.movement.climbing {
                    let impact_speed = (-v_radial).max(0.0) as f32;
                    outcome.radial_impact_speed_mps = impact_speed;
                    if impact_speed > SAFE_LANDING_SPEED_MPS as f32 {
                        let excess = impact_speed - (SAFE_LANDING_SPEED_MPS as f32);
                        let mitigation = modifiers.boot_fall_mitigation.clamp(0.0, 0.5);
                        outcome.fall_damage = excess * FALL_DAMAGE_PER_MPS * (1.0 - mitigation);
                    }
                }
                self.movement.grounded = true;
            }
            v_radial = 0.0;
        } else if !jumped_this_step && !self.movement.swimming && !self.movement.climbing {
            // Check small curvature ground adhesion so walking on a voxel sphere stays grounded.
            if was_grounded && self.snap_down_to_surface(world, materials, 0.20) {
                self.movement.grounded = true;
                v_radial = v_radial.max(0.0);
            } else {
                self.movement.grounded = self.is_supported_below(world, materials, 0.05);
            }
        }

        // Re-align basis to updated spherical position after translation.
        if let Some((r_hat, mag)) =
            gravity.and_then(|src| src.radial_field(self.voxel, self.offset))
            && mag >= ZERO_G_GRAVITY_THRESHOLD_MPS2
        {
            self.align_to_radial_up(r_hat, 0.0, 0.0);
        }

        // Rebuild velocity in the possibly transported frame preserving tangential momentum.
        let final_tangent = v_tangent - self.up * v_tangent.dot(self.up);
        self.velocity = final_tangent + self.up * v_radial;

        outcome
    }

    /// Parallel-transports `(forward, right, up)` from `self.up` to `new_up` with zero gimbal
    /// lock, then applies incremental yaw around `new_up` and pitch clamping.
    fn align_to_radial_up(&mut self, new_up: DVec3, yaw_delta_rad: f32, pitch_delta_rad: f32) {
        let new_up = new_up.normalize();
        let dot = self.up.dot(new_up).clamp(-1.0, 1.0);
        let transport = if dot < -0.999_999 {
            DQuat::from_axis_angle(self.right, std::f64::consts::PI)
        } else {
            DQuat::from_rotation_arc(self.up, new_up)
        };
        self.up = new_up;
        let transported_fwd = transport * self.forward;
        let ortho_fwd = transported_fwd - self.up * transported_fwd.dot(self.up);
        if ortho_fwd.length_squared() > 1e-12 {
            self.forward = ortho_fwd.normalize();
        } else {
            let (fwd, _) = initial_tangent_basis(self.up);
            self.forward = fwd;
        }
        if yaw_delta_rad.abs() > 0.0 {
            let yaw_q = DQuat::from_axis_angle(self.up, -f64::from(yaw_delta_rad));
            self.forward = (yaw_q * self.forward).normalize();
        }
        self.right = self.forward.cross(self.up).normalize();
        self.forward = self.up.cross(self.right).normalize();
        self.pitch_rad = (self.pitch_rad + pitch_delta_rad).clamp(-1.55, 1.55);
    }

    /// Unlocks full 6-DoF yaw/pitch/roll orientation outside planetary gravity wells.
    fn apply_six_dof_rotation(
        &mut self,
        yaw_delta_rad: f32,
        pitch_delta_rad: f32,
        roll_delta_rad: f32,
    ) {
        if yaw_delta_rad.abs() > 0.0 {
            let q = DQuat::from_axis_angle(self.up, -f64::from(yaw_delta_rad));
            self.forward = (q * self.forward).normalize();
            self.right = (q * self.right).normalize();
        }
        if pitch_delta_rad.abs() > 0.0 {
            let q = DQuat::from_axis_angle(self.right, f64::from(pitch_delta_rad));
            self.forward = (q * self.forward).normalize();
            self.up = (q * self.up).normalize();
        }
        if roll_delta_rad.abs() > 0.0 {
            let q = DQuat::from_axis_angle(self.forward, f64::from(roll_delta_rad));
            self.up = (q * self.up).normalize();
            self.right = (q * self.right).normalize();
        }
        // Re-orthonormalize to prevent floating-point drift.
        self.up = self.up.normalize();
        self.right = self.forward.cross(self.up).normalize();
        self.forward = self.up.cross(self.right).normalize();
        self.pitch_rad = 0.0;
    }

    /// Translates along a zero-G axis and cancels velocity along that axis if blocked.
    fn translate_axis_with_slide(
        &mut self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        axis: DVec3,
        distance: f64,
    ) {
        if !self.move_along_axis(world, materials, axis, distance) {
            let proj = self.velocity.dot(axis);
            self.velocity -= axis * proj;
        }
    }

    /// A change of radial orientation can move the head micrometres into a
    /// bank. Resolve the surface normal before searching for open space above
    /// a player buried in newly streamed terrain.
    fn resolve_penetration(&mut self, world: &VoxelWorld, materials: &MaterialRegistry) {
        let Some(separation) =
            solid_capsule_contact(world, materials, self.voxel, self.offset, self.up)
        else {
            return;
        };
        if let Some(normal) = separation.try_normalize() {
            let shift = normal * (PLAYER_CAPSULE_RADIUS_M + SOLID_EPSILON) - separation;
            let (v, o) = normalise_pos(self.voxel, self.offset.as_dvec3() + shift);
            if !intersects_solid_capsule(world, materials, v, o, self.up) {
                self.voxel = v;
                self.offset = o;
                self.velocity -= normal * self.velocity.dot(normal).min(0.0);
                self.movement.grounded = normal.dot(self.up) >= SUPPORT_COS;
                return;
            }
        }
        for _ in 0..MAX_DEPENETRATION_STEPS {
            let (next_v, next_o) =
                normalise_pos(self.voxel, self.offset.as_dvec3() + self.up * 0.5);
            self.voxel = next_v;
            self.offset = next_o;
            if !intersects_solid_capsule(world, materials, self.voxel, self.offset, self.up) {
                let v_rad = self.velocity.dot(self.up);
                if v_rad < 0.0 {
                    self.velocity -= self.up * v_rad;
                }
                self.movement.grounded = true;
                return;
            }
        }
    }

    /// Moves along `axis` by `distance`, bisecting cleanly to flush contact if blocked.
    ///
    /// Returns `true` if the full distance was traversed without obstruction.
    fn move_along_axis(
        &mut self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        axis: DVec3,
        distance: f64,
    ) -> bool {
        self.sweep(world, materials, axis * distance).is_none()
    }

    /// Project remaining radial travel onto the bank. A side contact must
    /// neither arrest a stroke nor count as a landing. At most two side
    /// planes can constrain the path before a floor or a ceiling stops it.
    fn move_radially(
        &mut self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        distance: f64,
    ) -> bool {
        let mut delta = self.up * distance;
        for _ in 0..3 {
            let Some((remaining, normal)) = self.sweep(world, materials, delta) else {
                return true;
            };
            if normal.dot(self.up).abs() >= SUPPORT_COS {
                return false;
            }
            delta = remaining - normal * (remaining.dot(normal) - SOLID_EPSILON);
        }
        true
    }

    /// Move to the last free pose and return the unused motion and contact normal.
    fn sweep(
        &mut self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        delta: DVec3,
    ) -> Option<(DVec3, DVec3)> {
        if delta == DVec3::ZERO {
            return None;
        }
        let at = |t| normalise_pos(self.voxel, self.offset.as_dvec3() + delta * t);
        let (v, o) = at(1.0);
        let Some(mut contact) = solid_capsule_contact(world, materials, v, o, self.up) else {
            self.voxel = v;
            self.offset = o;
            return None;
        };
        let (mut clear, mut blocked) = (0.0_f64, 1.0);
        for _ in 0..CONTACT_BISECTION_STEPS {
            let mid = f64::midpoint(clear, blocked);
            let (v, o) = at(mid);
            if let Some(hit) = solid_capsule_contact(world, materials, v, o, self.up) {
                blocked = mid;
                contact = hit;
            } else {
                clear = mid;
            }
        }
        (self.voxel, self.offset) = at(clear);
        Some((delta * (1.0 - clear), contact.normalize_or_zero()))
    }

    /// Lift along a one-metre riser and use the remaining tangent travel.
    fn try_auto_step(
        &mut self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        tangent: DVec3,
        normal: DVec3,
    ) -> bool {
        // Test candidate radial lifts from small to AUTO_STEP_MAX_HEIGHT_M.
        const LIFT_PROBES: [f64; 5] = [0.35, 0.70, 1.02, 1.15, AUTO_STEP_MAX_HEIGHT_M];
        // Project the lift along the riser. At mid latitudes a straight
        // radial lift can retreat farther from the lip than a full stride.
        let along_face = self.up.reject_from_normalized(normal).normalize_or_zero();
        let start_voxel = self.voxel;
        let start_offset = self.offset;

        for lift in LIFT_PROBES {
            // Ensure headroom along the face up to `lift`.
            let (lifted_v, lifted_o) =
                normalise_pos(start_voxel, start_offset.as_dvec3() + along_face * lift);
            if intersects_solid_capsule(world, materials, lifted_v, lifted_o, self.up) {
                continue;
            }
            // A thin ceiling can lie between the endpoints.
            let (mid_v, mid_o) = normalise_pos(
                start_voxel,
                start_offset.as_dvec3() + along_face * (lift * 0.5),
            );
            if intersects_solid_capsule(world, materials, mid_v, mid_o, self.up) {
                continue;
            }

            // Probe advancing forward at the lifted altitude.
            let (stepped_v, stepped_o) = normalise_pos(lifted_v, lifted_o.as_dvec3() + tangent);
            if intersects_solid_capsule(world, materials, stepped_v, stepped_o, self.up) {
                continue;
            }

            // Succeeded! Commit the lifted+forward pose and settle gently back onto the ledge.
            self.voxel = stepped_v;
            self.offset = stepped_o;
            let _ = self.snap_down_to_surface(world, materials, lift + 0.05);
            self.movement.grounded = true;
            return true;
        }
        false
    }

    /// Snaps the body downward along `-up` by up to `max_drop` if solid ground sits within range.
    fn snap_down_to_surface(
        &mut self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        max_drop: f64,
    ) -> bool {
        let (probe_v, probe_o) =
            normalise_pos(self.voxel, self.offset.as_dvec3() - self.up * max_drop);
        if !intersects_solid_capsule(world, materials, probe_v, probe_o, self.up) {
            return false;
        }
        let mut clear = 0.0;
        let mut blocked = max_drop;
        for _ in 0..CONTACT_BISECTION_STEPS {
            let mid = f64::midpoint(clear, blocked);
            let (cand_v, cand_o) =
                normalise_pos(self.voxel, self.offset.as_dvec3() - self.up * mid);
            if intersects_solid_capsule(world, materials, cand_v, cand_o, self.up) {
                blocked = mid;
            } else {
                clear = mid;
            }
        }
        let (final_v, final_o) =
            normalise_pos(self.voxel, self.offset.as_dvec3() - self.up * clear);
        self.voxel = final_v;
        self.offset = final_o;
        true
    }

    /// Checks whether solid terrain supports the player within `probe_dist` along `-up`.
    fn is_supported_below(
        &self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        probe_dist: f64,
    ) -> bool {
        let (probe_v, probe_o) =
            normalise_pos(self.voxel, self.offset.as_dvec3() - self.up * probe_dist);
        solid_capsule_contact(world, materials, probe_v, probe_o, self.up)
            .is_some_and(|contact| contact.normalize_or_zero().dot(self.up) >= SUPPORT_COS)
    }

    /// Checks whether a climbable solid surface sits immediately ahead along local `forward`.
    fn is_adjacent_to_climbable(
        &self,
        world: &VoxelWorld,
        climbable_materials: &[MaterialId],
    ) -> bool {
        if climbable_materials.is_empty() {
            return false;
        }
        let reach = PLAYER_CAPSULE_RADIUS_M + 0.35;
        for height in [0.35, 1.1] {
            let (probe, _) = normalise_pos(
                self.voxel,
                self.offset.as_dvec3() + self.up * height + self.forward * reach,
            );
            let mat = world.get_voxel(probe).material;
            if mat != 0 && climbable_materials.contains(&mat) {
                return true;
            }
        }
        false
    }
}

/// Computes the player's position relative to `origin` in SI metres without losing `i64` range.
#[must_use]
pub fn relative_position_m(voxel: WorldPos, offset: Vec3, origin: WorldPos) -> DVec3 {
    DVec3::new(
        (voxel.x - origin.x) as f64 + f64::from(offset.x),
        (voxel.y - origin.y) as f64 + f64::from(offset.y),
        (voxel.z - origin.z) as f64 + f64::from(offset.z),
    )
}

/// Constructs an initial orthonormal tangent pair `(forward, right)` perpendicular to `up`.
fn initial_tangent_basis(up: DVec3) -> (DVec3, DVec3) {
    let ref_axis = if up.y.abs() < 0.9 {
        DVec3::Y
    } else {
        DVec3::NEG_Z
    };
    let forward = (ref_axis - up * ref_axis.dot(up)).normalize();
    let right = forward.cross(up).normalize();
    (forward, right)
}

/// Re-normalizes `(voxel, delta)` so the fractional offset sits strictly in `[0.0, 1.0)^3`.
#[must_use]
pub fn normalise_pos(voxel: WorldPos, offset: DVec3) -> (WorldPos, Vec3) {
    let cx = offset.x.floor();
    let cy = offset.y.floor();
    let cz = offset.z.floor();
    let frac = DVec3::new(offset.x - cx, offset.y - cy, offset.z - cz);
    // Clamp tiny float edge where `x - x.floor()` rounds up to 1.0 for negative subnormals.
    let mut vx = voxel.x + cx as i64;
    let mut vy = voxel.y + cy as i64;
    let mut vz = voxel.z + cz as i64;
    let mut fx = frac.x as f32;
    let mut fy = frac.y as f32;
    let mut fz = frac.z as f32;
    if fx >= 1.0 {
        vx += 1;
        fx = 0.0;
    }
    if fy >= 1.0 {
        vy += 1;
        fy = 0.0;
    }
    if fz >= 1.0 {
        vz += 1;
        fz = 0.0;
    }
    (
        WorldPos {
            x: vx,
            y: vy,
            z: vz,
        },
        Vec3::new(fx, fy, fz),
    )
}

/// Returns whether the radially-oriented player capsule intersects any solid voxel in `world`.
#[must_use]
pub fn intersects_solid_capsule(
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    voxel: WorldPos,
    offset: Vec3,
    up: DVec3,
) -> bool {
    solid_capsule_contact(world, materials, voxel, offset, up).is_some()
}

/// Separation from the first intersected voxel to the closest point on the
/// capsule centreline.
///
/// Its unit direction is the contact normal. A zero
/// vector means that the centreline itself passes through solid material.
#[must_use]
pub fn solid_capsule_contact(
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    voxel: WorldPos,
    offset: Vec3,
    up: DVec3,
) -> Option<DVec3> {
    capsule_hit(world, materials, voxel, offset, up).map(|(_, separation)| separation)
}

fn capsule_hit(
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    voxel: WorldPos,
    offset: Vec3,
    up: DVec3,
) -> Option<(WorldPos, DVec3)> {
    let base = offset.as_dvec3();
    let p0 = base + up * PLAYER_CAPSULE_RADIUS_M;
    let p1 = base + up * (PLAYER_HEIGHT_M - PLAYER_CAPSULE_RADIUS_M);
    let r = PLAYER_CAPSULE_RADIUS_M;
    let r_eff_sq = r * r - 1e-10;

    let min_pt = p0.min(p1) - DVec3::splat(r + SOLID_EPSILON);
    let max_pt = p0.max(p1) + DVec3::splat(r + SOLID_EPSILON);

    let min_x = min_pt.x.floor() as i64;
    let max_x = max_pt.x.floor() as i64;
    let min_y = min_pt.y.floor() as i64;
    let max_y = max_pt.y.floor() as i64;
    let min_z = min_pt.z.floor() as i64;
    let max_z = max_pt.z.floor() as i64;

    for vz in min_z..=max_z {
        for vy in min_y..=max_y {
            for vx in min_x..=max_x {
                let probe = WorldPos {
                    x: voxel.x + vx,
                    y: voxel.y + vy,
                    z: voxel.z + vz,
                };
                if !is_solid_voxel(world, materials, probe) {
                    continue;
                }
                let bmin = DVec3::new(vx as f64, vy as f64, vz as f64);
                let bmax = bmin + DVec3::ONE;
                let separation = segment_aabb_separation(p0, p1, bmin, bmax);
                if separation.length_squared() < r_eff_sq {
                    return Some((probe, separation));
                }
            }
        }
    }
    None
}

/// A frozen species in the structural slot still supports the player.
#[must_use]
pub fn is_solid_voxel(world: &VoxelWorld, materials: &MaterialRegistry, pos: WorldPos) -> bool {
    let voxel = world.get_voxel(pos);
    if voxel.material == 0 {
        return false;
    }
    materials
        .get(voxel.material)
        .is_none_or(|def| match def.phase_at_293k {
            Phase::Solid => true,
            Phase::Liquid => voxel.fluid_level == 0,
            Phase::Gas | Phase::Plasma => false,
        })
}

/// Exact squared Euclidean distance from line segment `[p0, p1]` to axis-aligned box `[bmin, bmax]`.
#[must_use]
pub fn segment_aabb_distance_sq(p0: DVec3, p1: DVec3, bmin: DVec3, bmax: DVec3) -> f64 {
    segment_aabb_separation(p0, p1, bmin, bmax).length_squared()
}

fn segment_aabb_separation(p0: DVec3, p1: DVec3, bmin: DVec3, bmax: DVec3) -> DVec3 {
    let d = p1 - p0;
    let mut ts = [0.0_f64; 8];
    let mut count = 2usize;
    ts[0] = 0.0;
    ts[1] = 1.0;

    let p0_arr = p0.to_array();
    let d_arr = d.to_array();
    let bmin_arr = bmin.to_array();
    let bmax_arr = bmax.to_array();

    for axis in 0..3 {
        let da = d_arr[axis];
        if da.abs() > 1e-12 {
            let t1 = (bmin_arr[axis] - p0_arr[axis]) / da;
            if t1 > 0.0 && t1 < 1.0 {
                ts[count] = t1;
                count += 1;
            }
            let t2 = (bmax_arr[axis] - p0_arr[axis]) / da;
            if t2 > 0.0 && t2 < 1.0 {
                ts[count] = t2;
                count += 1;
            }
        }
    }

    let slice = &mut ts[..count];
    slice.sort_by(f64::total_cmp);

    let separation = |p: DVec3| p - p.clamp(bmin, bmax);
    let mut best = separation(p0);
    let mut consider = |p| {
        let candidate = separation(p);
        if candidate.length_squared() < best.length_squared() {
            best = candidate;
        }
    };
    consider(p1);
    for window in slice.windows(2) {
        let t_lo = window[0];
        let t_hi = window[1];
        if t_hi - t_lo <= 1e-12 {
            continue;
        }
        let t_mid = f64::midpoint(t_lo, t_hi);
        let mid = p0 + d * t_mid;
        let mid_arr = mid.to_array();

        let mut quad_a = 0.0;
        let mut quad_b = 0.0;
        for axis in 0..3 {
            let bound = if mid_arr[axis] < bmin_arr[axis] {
                bmin_arr[axis]
            } else if mid_arr[axis] > bmax_arr[axis] {
                bmax_arr[axis]
            } else {
                continue;
            };
            let c = p0_arr[axis] - bound;
            let da = d_arr[axis];
            quad_a += da * da;
            quad_b += c * da;
        }

        if quad_a > 1e-18 {
            let t_star = (-quad_b / quad_a).clamp(t_lo, t_hi);
            consider(p0 + d * t_star);
        } else {
            // The distance is constant over this interval.
            consider(mid);
        }
    }
    best
}
