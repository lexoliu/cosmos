//! 60 Hz continuous `PlayerBody` client prediction and rollback reconciliation.
//!
//! The authoritative server ticks at 20 Hz (50 ms) executing 3 deterministic 60 Hz physics
//! substeps per server tick. Remote clients predict locally at 60 Hz using the identical
//! radial-gravity `step_player_body` integrator and reconcile server corrections via
//! `rollback_to` + deterministic input replay with smooth visual error decay.

use bitcode::{Decode, Encode};
use cosmos_core::actor::VoxelView;
use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::Tick;
use crate::protocol::Vec3Wire;

/// Client prediction tick frequency in Hz.
pub const CLIENT_PREDICTION_HZ: u64 = 60;

/// Fixed 60 Hz client prediction substep duration in SI seconds (`1/60 s`).
pub const CLIENT_PREDICTION_DT_SECONDS: f64 = 1.0 / 60.0;

/// Number of 60 Hz client prediction ticks per 20 Hz authoritative server tick.
pub const PREDICTION_SUBSTEPS_PER_SERVER_TICK: u64 = 3;

/// Maximum buffered 60 Hz prediction history length (3 seconds = 180 substeps).
pub const MAX_PREDICTION_HISTORY_TICKS: usize = 180;

/// Default position reconciliation threshold in SI metres before triggering rollback+replay.
pub const DEFAULT_RECONCILE_EPSILON_M: f64 = 0.02;

/// Legacy discrete directional movement input kept for compatibility with discrete ticks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredictedInput {
    /// Prediction tick.
    pub tick: Tick,
    /// Cardinal direction step.
    pub direction: Direction,
}

/// Legacy discrete predicted voxel state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredictedState {
    /// Prediction tick.
    pub tick: Tick,
    /// Predicted integer voxel coordinate.
    pub player_pos: WorldPos,
}

/// History buffer storing predicted inputs and states with `rollback_to` support.
#[derive(Debug, Default)]
pub struct PredictionHistory {
    inputs: Vec<PredictedInput>,
    states: Vec<PredictedState>,
}

impl PredictionHistory {
    /// Creates an empty [`PredictionHistory`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a predicted discrete input.
    pub fn push_input(&mut self, input: PredictedInput) {
        self.inputs.push(input);
    }

    /// Appends a predicted discrete state.
    pub fn push_state(&mut self, state: PredictedState) {
        self.states.push(state);
    }

    /// Looks up the predicted state recorded for `tick`.
    #[must_use]
    pub fn predicted_state(&self, tick: Tick) -> Option<&PredictedState> {
        self.states.iter().find(|state| state.tick == tick)
    }

    /// Returns all buffered inputs strictly newer than `tick`.
    #[must_use]
    pub fn inputs_after(&self, tick: Tick) -> Vec<PredictedInput> {
        self.inputs
            .iter()
            .filter(|input| input.tick.0 > tick.0)
            .cloned()
            .collect()
    }

    /// Discards all confirmed inputs and states with `entry.tick <= tick`.
    pub fn discard_through(&mut self, tick: Tick) {
        self.inputs.retain(|input| input.tick.0 > tick.0);
        self.states.retain(|state| state.tick.0 > tick.0);
    }

    /// Retains the checkpoint at `tick` and all newer buffered entries for replay.
    pub fn rollback_to(&mut self, tick: Tick) {
        self.inputs.retain(|input| input.tick.0 >= tick.0);
        self.states.retain(|state| state.tick.0 >= tick.0);
    }
}

/// Continuous 60 Hz player movement input frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct PlayerBodyInput {
    /// Monotonic 60 Hz prediction tick (`server_tick * 3 + substep`).
    pub tick: Tick,
    /// Desired movement direction vector in world space (projected onto the local tangent plane
    /// perpendicular to `radial_up` and clamped to magnitude `<= 1.0`).
    pub move_dir: Vec3Wire,
    /// Horizontal look yaw in radians.
    pub yaw: f32,
    /// Vertical look pitch in radians.
    pub pitch: f32,
    /// Jump button held on this 60 Hz tick.
    pub jump: bool,
    /// Sprint modifier held on this 60 Hz tick.
    pub sprint: bool,
    /// Crouch modifier held on this 60 Hz tick.
    pub crouch: bool,
}

impl PlayerBodyInput {
    /// Creates an idle input frame for `tick`.
    #[must_use]
    pub const fn idle(tick: Tick) -> Self {
        Self {
            tick,
            move_dir: Vec3Wire::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            jump: false,
            sprint: false,
            crouch: false,
        }
    }
}

/// Continuous SI state of a `PlayerBody` at a 60 Hz prediction tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerBodyState {
    /// 60 Hz tick index corresponding to this state.
    pub tick: Tick,
    /// Continuous world-space feet position in SI metres.
    pub position: DVec3,
    /// Continuous world-space velocity in SI m/s.
    pub velocity: DVec3,
    /// Horizontal facing yaw in radians.
    pub yaw: f32,
    /// Vertical look pitch in radians.
    pub pitch: f32,
    /// Whether the body is supported by solid ground along `-radial_up`.
    pub grounded: bool,
    /// Jump button state retained across prediction, rollback and replay.
    pub jump_held: bool,
    /// Leg mobility multiplier (`1.0` both intact, `0.5` one destroyed, `0.0` both destroyed).
    pub leg_health_factor: f32,
}

impl PlayerBodyState {
    /// Creates a stationary grounded `PlayerBodyState` at `position`.
    #[must_use]
    pub const fn new_grounded(tick: Tick, position: DVec3) -> Self {
        Self {
            tick,
            position,
            velocity: DVec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            grounded: true,
            jump_held: false,
            leg_health_factor: 1.0,
        }
    }
}

/// Physical SI parameters governing deterministic 60 Hz `PlayerBody` integration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerMotionParams {
    /// Base walking speed along the local tangent plane in m/s.
    pub walk_speed_mps: f64,
    /// Sprint speed along the local tangent plane in m/s.
    pub sprint_speed_mps: f64,
    /// Crouch speed along the local tangent plane in m/s.
    pub crouch_speed_mps: f64,
    /// Radial outward jump impulse speed along `+radial_up` in m/s.
    pub jump_speed_mps: f64,
    /// Local gravitational acceleration magnitude in m/s².
    pub gravity_mps2: f64,
    /// Local radial unit normal `r_hat = normalize(pos - planet_center)`.
    pub radial_up: DVec3,
    /// Tangent-plane ground acceleration in m/s².
    pub ground_accel_mps2: f64,
    /// Tangent-plane air-control acceleration in m/s².
    pub air_accel_mps2: f64,
    /// Exponential ground friction damping rate in 1/s.
    pub ground_friction: f64,
    /// Player body vertical height in SI metres (default `2.0 m`).
    pub body_height_m: f64,
}

impl Default for PlayerMotionParams {
    fn default() -> Self {
        Self {
            walk_speed_mps: 4.5,
            sprint_speed_mps: 7.0,
            crouch_speed_mps: 2.2,
            jump_speed_mps: 6.5,
            gravity_mps2: 9.81,
            radial_up: DVec3::Y,
            ground_accel_mps2: 35.0,
            air_accel_mps2: 10.0,
            ground_friction: 8.0,
            body_height_m: 2.0,
        }
    }
}

impl PlayerMotionParams {
    /// Derives radial `r_hat` from the player position and dominant planet center in shared
    /// universe coordinates, never hardcoding a Cartesian axis.
    #[must_use]
    pub fn for_planet_center(player_pos: DVec3, planet_center: DVec3, gravity_mps2: f64) -> Self {
        let delta = player_pos - planet_center;
        let radial_up = if delta.length_squared() > 1e-12 {
            delta.normalize()
        } else {
            DVec3::Y
        };
        Self {
            gravity_mps2: gravity_mps2.max(0.0),
            radial_up,
            ..Self::default()
        }
    }
}

/// Collision query interface used identically by client prediction and server authority.
pub trait PlayerWorldCollider {
    /// Returns `true` when the voxel at `pos` is solid and blocks player traversal.
    fn is_solid_voxel(&self, pos: WorldPos) -> bool;

    /// Optional analytical radial surface radius / height support for smooth spherical tests.
    fn support_altitude_along_up(&self, _pos: DVec3, _radial_up: DVec3) -> Option<f64> {
        None
    }
}

/// Adapter letting any [`VoxelView`] serve as a [`PlayerWorldCollider`].
#[derive(Debug)]
pub struct VoxelViewCollider<'a, W: VoxelView> {
    world: &'a W,
}

impl<'a, W: VoxelView> VoxelViewCollider<'a, W> {
    /// Wraps a [`VoxelView`] reference.
    #[must_use]
    pub const fn new(world: &'a W) -> Self {
        Self { world }
    }
}

impl<W: VoxelView> PlayerWorldCollider for VoxelViewCollider<'_, W> {
    fn is_solid_voxel(&self, pos: WorldPos) -> bool {
        // Material 0 (vacuum) and 1 (air) are non-solid traversable space.
        self.world.voxel_at(pos).material > 1
    }
}

/// Simple flat-plane collider orthogonal to `radial_up` at signed altitude `ground_altitude_m`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaneCollider {
    /// Signed projection `pos.dot(radial_up)` of the solid ground plane in SI metres.
    pub ground_altitude_m: f64,
}

impl PlayerWorldCollider for PlaneCollider {
    fn is_solid_voxel(&self, _pos: WorldPos) -> bool {
        false
    }

    fn support_altitude_along_up(&self, _pos: DVec3, _radial_up: DVec3) -> Option<f64> {
        Some(self.ground_altitude_m)
    }
}

/// Advances a [`PlayerBodyState`] by one deterministic 60 Hz substep (`dt = 1/60 s`).
///
/// Identical math executes on both client prediction (at 60 Hz) and server authority
/// (3 substeps per 20 Hz tick), guaranteeing zero drift when inputs match.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn step_player_body(
    prev: &PlayerBodyState,
    input: &PlayerBodyInput,
    params: &PlayerMotionParams,
    collider: &impl PlayerWorldCollider,
) -> PlayerBodyState {
    let dt = CLIENT_PREDICTION_DT_SECONDS;
    let up = if params.radial_up.length_squared() > 1e-12 {
        params.radial_up.normalize()
    } else {
        DVec3::Y
    };

    let wish_vel = compute_wish_velocity(prev, input, params, up);
    let mut radial_speed = prev.velocity.dot(up);
    let mut tangent_vel = prev.velocity - up * radial_speed;

    if prev.grounded {
        tangent_vel *= (-params.ground_friction * dt).exp();
        tangent_vel = accelerate_tangent(tangent_vel, wish_vel, params.ground_accel_mps2 * dt);
        let leg_scale = f64::from(prev.leg_health_factor.clamp(0.0, 1.0));
        if input.jump && !prev.jump_held && leg_scale > 0.0 {
            radial_speed = params.jump_speed_mps * leg_scale;
        }
    } else {
        tangent_vel = accelerate_tangent(tangent_vel, wish_vel, params.air_accel_mps2 * dt);
    }

    // Apply radial gravity `-g * r_hat`.
    radial_speed = params.gravity_mps2.mul_add(-dt, radial_speed);
    let velocity = tangent_vel + up * radial_speed;
    let candidate_pos = prev.position + velocity * dt;
    let (position, velocity, grounded) =
        resolve_body_collisions(prev, candidate_pos, velocity, up, params, collider);

    PlayerBodyState {
        tick: input.tick,
        position,
        velocity,
        yaw: if input.yaw.is_finite() {
            input.yaw
        } else {
            prev.yaw
        },
        pitch: if input.pitch.is_finite() {
            input
                .pitch
                .clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2)
        } else {
            prev.pitch
        },
        grounded,
        jump_held: input.jump,
        leg_health_factor: prev.leg_health_factor,
    }
}

fn compute_wish_velocity(
    prev: &PlayerBodyState,
    input: &PlayerBodyInput,
    params: &PlayerMotionParams,
    up: DVec3,
) -> DVec3 {
    let raw_move = if input.move_dir.is_finite() {
        input.move_dir.to_dvec3()
    } else {
        DVec3::ZERO
    };
    let tangent_raw = raw_move - up * raw_move.dot(up);
    let tangent_len = tangent_raw.length();
    let wish_dir = if tangent_len > 1.0 {
        tangent_raw / tangent_len
    } else {
        tangent_raw
    };
    let leg_scale = f64::from(prev.leg_health_factor.clamp(0.0, 1.0));
    let base_speed = if input.crouch {
        params.crouch_speed_mps
    } else if input.sprint {
        params.sprint_speed_mps
    } else {
        params.walk_speed_mps
    };
    wish_dir * (base_speed * leg_scale)
}

fn accelerate_tangent(current: DVec3, target: DVec3, max_change: f64) -> DVec3 {
    let delta = target - current;
    let delta_len = delta.length();
    if delta_len > max_change && delta_len > 1e-12 {
        current + delta * (max_change / delta_len)
    } else {
        target
    }
}

#[allow(clippy::cast_possible_truncation)]
fn resolve_body_collisions(
    prev: &PlayerBodyState,
    mut position: DVec3,
    mut velocity: DVec3,
    up: DVec3,
    params: &PlayerMotionParams,
    collider: &impl PlayerWorldCollider,
) -> (DVec3, DVec3, bool) {
    let mut grounded = false;

    if let Some(ground_alt) = collider.support_altitude_along_up(position, up) {
        let alt = position.dot(up);
        if alt <= ground_alt {
            position += up * (ground_alt - alt);
            let v_radial = velocity.dot(up);
            if v_radial < 0.0 {
                velocity -= up * v_radial;
            }
            grounded = true;
        }
    }

    let feet_voxel = WorldPos {
        x: position.x.floor() as i64,
        y: position.y.floor() as i64,
        z: position.z.floor() as i64,
    };
    let head_pos = position + up * (params.body_height_m - 0.1).max(0.5);
    let head_voxel = WorldPos {
        x: head_pos.x.floor() as i64,
        y: head_pos.y.floor() as i64,
        z: head_pos.z.floor() as i64,
    };
    if collider.is_solid_voxel(feet_voxel) || collider.is_solid_voxel(head_voxel) {
        let stepped = position + up;
        let stepped_feet = WorldPos {
            x: stepped.x.floor() as i64,
            y: stepped.y.floor() as i64,
            z: stepped.z.floor() as i64,
        };
        if prev.grounded && !collider.is_solid_voxel(stepped_feet) {
            position = stepped;
            grounded = true;
        } else {
            position = prev.position;
            let v_radial = velocity.dot(up);
            if v_radial < 0.0 {
                velocity -= up * v_radial;
                grounded = true;
            } else {
                velocity = up * v_radial;
            }
        }
    }

    (position, velocity, grounded)
}

/// Runs one 20 Hz authoritative server tick by executing 3 deterministic 60 Hz substeps.
#[must_use]
pub fn step_player_body_server_tick(
    prev: &PlayerBodyState,
    substep_inputs: &[PlayerBodyInput; 3],
    params: &PlayerMotionParams,
    collider: &impl PlayerWorldCollider,
) -> PlayerBodyState {
    let s1 = step_player_body(prev, &substep_inputs[0], params, collider);
    let s2 = step_player_body(&s1, &substep_inputs[1], params, collider);
    step_player_body(&s2, &substep_inputs[2], params, collider)
}

/// Outcome of reconciling an authoritative server [`PlayerBodyState`] against client prediction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReconciliationOutcome {
    /// Predicted state at `authoritative.tick` matched within `epsilon_m`; no rollback needed.
    Matched {
        /// Euclidean prediction error in SI metres.
        error_m: f64,
    },
    /// Divergence exceeded `epsilon_m`; history was rolled back via `rollback_to` and replayed.
    RolledBack {
        /// Pre-correction Euclidean prediction error in SI metres.
        error_m: f64,
        /// Number of buffered 60 Hz inputs replayed after the authoritative checkpoint.
        replayed_inputs: usize,
        /// Reconciled continuous `PlayerBodyState` at the client's current prediction tick.
        corrected_state: PlayerBodyState,
    },
}

/// Bounded 60 Hz client prediction buffer with `rollback_to` reconciliation and smooth visual decay.
#[derive(Debug, Clone)]
pub struct PlayerPredictionHistory {
    inputs: Vec<PlayerBodyInput>,
    states: Vec<PlayerBodyState>,
    latest_state: PlayerBodyState,
    visual_error_offset: DVec3,
    max_history: usize,
}

impl PlayerPredictionHistory {
    /// Initializes a 60 Hz prediction buffer from an initial authoritative `PlayerBodyState`.
    #[must_use]
    pub fn new(initial: PlayerBodyState) -> Self {
        Self {
            inputs: Vec::with_capacity(MAX_PREDICTION_HISTORY_TICKS),
            states: vec![initial],
            latest_state: initial,
            visual_error_offset: DVec3::ZERO,
            max_history: MAX_PREDICTION_HISTORY_TICKS,
        }
    }

    /// Returns the most recently predicted (or reconciled) [`PlayerBodyState`].
    #[must_use]
    pub const fn latest_state(&self) -> &PlayerBodyState {
        &self.latest_state
    }

    /// Returns the smoothed render-space position (logical position + decaying visual offset).
    #[must_use]
    pub fn smoothed_render_position(&self) -> DVec3 {
        self.latest_state.position + self.visual_error_offset
    }

    /// Decays the visual correction offset over `dt_seconds` so rollbacks converge without snapping.
    pub fn decay_visual_offset(&mut self, dt_seconds: f64, decay_rate_per_sec: f64) {
        let factor = (-decay_rate_per_sec.max(0.0) * dt_seconds.max(0.0)).exp();
        self.visual_error_offset *= factor;
        if self.visual_error_offset.length_squared() < 1e-8 {
            self.visual_error_offset = DVec3::ZERO;
        }
    }

    /// Returns the predicted state recorded at `tick`, if still buffered.
    #[must_use]
    pub fn predicted_state(&self, tick: Tick) -> Option<&PlayerBodyState> {
        self.states.iter().find(|state| state.tick == tick)
    }

    /// Returns the number of currently buffered unconfirmed 60 Hz inputs.
    #[must_use]
    pub const fn buffered_input_count(&self) -> usize {
        self.inputs.len()
    }

    /// Predicts one 60 Hz substep locally and buffers the input and resulting state.
    pub fn predict_step(
        &mut self,
        input: PlayerBodyInput,
        params: &PlayerMotionParams,
        collider: &impl PlayerWorldCollider,
    ) -> PlayerBodyState {
        let next = step_player_body(&self.latest_state, &input, params, collider);
        self.inputs.push(input);
        self.states.push(next);
        self.latest_state = next;
        self.trim_to_capacity();
        next
    }

    /// Discards confirmed entries with `entry.tick <= tick`.
    pub fn discard_through(&mut self, tick: Tick) {
        self.inputs.retain(|input| input.tick.0 > tick.0);
        self.states.retain(|state| state.tick.0 > tick.0);
    }

    /// Retains entries at or after `tick` (mirroring [`PredictionHistory::rollback_to`]).
    pub fn rollback_to(&mut self, tick: Tick) {
        self.inputs.retain(|input| input.tick.0 >= tick.0);
        self.states.retain(|state| state.tick.0 >= tick.0);
    }

    /// Reconciles an authoritative server snapshot at `authoritative.tick`.
    ///
    /// When predicted position diverges by more than `epsilon_m`, calls [`Self::rollback_to`],
    /// installs `authoritative` as the checkpoint, deterministically replays every buffered
    /// 60 Hz input with `input.tick > authoritative.tick`, accumulates visual smoothing offset,
    /// and discards confirmed ticks `<= authoritative.tick`.
    pub fn reconcile(
        &mut self,
        authoritative: &PlayerBodyState,
        params: &PlayerMotionParams,
        collider: &impl PlayerWorldCollider,
        epsilon_m: f64,
    ) -> ReconciliationOutcome {
        let error_m = self.predicted_state(authoritative.tick).map_or_else(
            || (self.latest_state.position - authoritative.position).length(),
            |predicted| (predicted.position - authoritative.position).length(),
        );

        if error_m <= epsilon_m && self.predicted_state(authoritative.tick).is_some() {
            self.discard_through(authoritative.tick);
            return ReconciliationOutcome::Matched { error_m };
        }

        let pre_correction_pos = self.latest_state.position;
        self.rollback_to(authoritative.tick);

        let replay_inputs: Vec<PlayerBodyInput> = self
            .inputs
            .iter()
            .filter(|input| input.tick.0 > authoritative.tick.0)
            .copied()
            .collect();

        let mut cursor = *authoritative;
        self.states.clear();
        self.states.push(cursor);
        for input in &replay_inputs {
            cursor = step_player_body(&cursor, input, params, collider);
            self.states.push(cursor);
        }

        self.latest_state = cursor;
        self.visual_error_offset += pre_correction_pos - cursor.position;
        self.discard_through(authoritative.tick);

        ReconciliationOutcome::RolledBack {
            error_m,
            replayed_inputs: replay_inputs.len(),
            corrected_state: cursor,
        }
    }

    fn trim_to_capacity(&mut self) {
        if self.inputs.len() > self.max_history {
            let excess = self.inputs.len() - self.max_history;
            self.inputs.drain(..excess);
        }
        if self.states.len() > self.max_history + 1 {
            let excess = self.states.len() - (self.max_history + 1);
            self.states.drain(..excess);
        }
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;
    use cosmos_core::direction::Direction;
    use glam::DVec3;

    use super::{
        DEFAULT_RECONCILE_EPSILON_M, PlaneCollider, PlayerBodyInput, PlayerBodyState,
        PlayerMotionParams, PlayerPredictionHistory, PredictedInput, PredictedState,
        PredictionHistory, ReconciliationOutcome, step_player_body,
    };
    use crate::Tick;
    use crate::protocol::Vec3Wire;

    fn predicted_state(tick: u64, x: i64) -> PredictedState {
        PredictedState {
            tick: Tick(tick),
            player_pos: WorldPos { x, y: 0, z: 0 },
        }
    }

    #[test]
    fn rollback_keeps_checkpoint_tick_and_newer_history() {
        let mut history = PredictionHistory::new();
        for tick in 1..=4 {
            history.push_input(PredictedInput {
                tick: Tick(tick),
                direction: Direction::PosX,
            });
            history.push_state(predicted_state(tick, tick.cast_signed()));
        }

        history.rollback_to(Tick(3));

        assert_eq!(history.inputs.len(), 2);
        assert_eq!(history.inputs[0].tick, Tick(3));
        assert_eq!(history.inputs[0].direction, Direction::PosX);
        assert_eq!(history.inputs[1].tick, Tick(4));
        assert_eq!(history.states.len(), 2);
        assert_eq!(history.states[0], predicted_state(3, 3));
        assert_eq!(history.states[1], predicted_state(4, 4));
    }

    #[test]
    fn rollback_before_history_is_noop() {
        let mut history = PredictionHistory::new();
        history.push_input(PredictedInput {
            tick: Tick(5),
            direction: Direction::NegZ,
        });
        history.push_state(predicted_state(5, 8));

        history.rollback_to(Tick(2));

        assert_eq!(
            history.inputs,
            vec![PredictedInput {
                tick: Tick(5),
                direction: Direction::NegZ,
            }]
        );
        assert_eq!(history.states, vec![predicted_state(5, 8)]);
    }

    #[test]
    fn rollback_after_latest_tick_clears_prediction_history() {
        let mut history = PredictionHistory::new();
        history.push_input(PredictedInput {
            tick: Tick(1),
            direction: Direction::PosY,
        });
        history.push_input(PredictedInput {
            tick: Tick(2),
            direction: Direction::NegY,
        });
        history.push_state(predicted_state(1, 1));
        history.push_state(predicted_state(2, 2));

        history.rollback_to(Tick(3));

        assert_eq!(history.inputs, Vec::<PredictedInput>::new());
        assert_eq!(history.states, Vec::<PredictedState>::new());
    }

    #[test]
    fn predicted_state_returns_exact_tick_match() {
        let mut history = PredictionHistory::new();
        history.push_state(predicted_state(4, 9));
        history.push_state(predicted_state(5, 10));

        assert_eq!(
            history.predicted_state(Tick(5)),
            Some(&predicted_state(5, 10))
        );
        assert_eq!(history.predicted_state(Tick(6)), None);
    }

    #[test]
    fn discard_through_removes_confirmed_inputs_and_states() {
        let mut history = PredictionHistory::new();
        for tick in 1..=4 {
            history.push_input(PredictedInput {
                tick: Tick(tick),
                direction: Direction::PosX,
            });
            history.push_state(predicted_state(tick, tick.cast_signed()));
        }

        history.discard_through(Tick(2));

        assert_eq!(
            history.inputs_after(Tick(0)),
            vec![
                PredictedInput {
                    tick: Tick(3),
                    direction: Direction::PosX,
                },
                PredictedInput {
                    tick: Tick(4),
                    direction: Direction::PosX,
                },
            ]
        );
        assert_eq!(history.predicted_state(Tick(1)), None);
        assert_eq!(history.predicted_state(Tick(2)), None);
        assert_eq!(
            history.predicted_state(Tick(3)),
            Some(&predicted_state(3, 3))
        );
    }

    #[test]
    fn continuous_60hz_prediction_rolls_back_and_replays_smoothly() {
        let collider = PlaneCollider {
            ground_altitude_m: 0.0,
        };
        let params = PlayerMotionParams::default();
        let initial = PlayerBodyState::new_grounded(Tick(0), DVec3::ZERO);
        let mut client = PlayerPredictionHistory::new(initial);

        let mut inputs = Vec::new();
        for tick in 1..=12_u64 {
            let input = PlayerBodyInput {
                tick: Tick(tick),
                move_dir: Vec3Wire::new(1.0, 0.0, 0.0),
                yaw: 0.0,
                pitch: 0.0,
                jump: false,
                sprint: false,
                crouch: false,
            };
            inputs.push(input);
            client.predict_step(input, &params, &collider);
        }

        // Simulate server knockback at tick 6 by shifting authoritative x by -0.5 m.
        let mut server_state = initial;
        for input in &inputs[..6] {
            server_state = step_player_body(&server_state, input, &params, &collider);
        }
        server_state.position.x -= 0.5;

        let outcome = client.reconcile(
            &server_state,
            &params,
            &collider,
            DEFAULT_RECONCILE_EPSILON_M,
        );
        match outcome {
            ReconciliationOutcome::RolledBack {
                error_m,
                replayed_inputs,
                corrected_state,
            } => {
                assert!((error_m - 0.5).abs() < 1e-6);
                assert_eq!(replayed_inputs, 6);
                // Replaying ticks 7..=12 on top of shifted tick 6 must equal server stepping 7..=12.
                let mut expected = server_state;
                for input in &inputs[6..] {
                    expected = step_player_body(&expected, input, &params, &collider);
                }
                assert!((corrected_state.position - expected.position).length() < 1e-9);
            }
            ReconciliationOutcome::Matched { .. } => {
                panic!("expected rollback on 0.5 m divergence")
            }
        }
    }

    #[test]
    fn spherical_radial_gravity_aligns_with_planet_center_not_cartesian_y() {
        // Player standing on the +X equator of a planet centered at the origin.
        let planet_center = DVec3::ZERO;
        let start = DVec3::new(1000.0, 0.0, 0.0);
        let params = PlayerMotionParams::for_planet_center(start, planet_center, 9.81);
        assert!((params.radial_up - DVec3::X).length() < 1e-12);

        let collider = PlaneCollider {
            ground_altitude_m: 1000.0,
        };
        let state = PlayerBodyState::new_grounded(Tick(0), start);
        let jumped = step_player_body(
            &state,
            &PlayerBodyInput {
                jump: true,
                ..PlayerBodyInput::idle(Tick(1))
            },
            &params,
            &collider,
        );
        // Jump impulse goes along +X (radial up), not +Y.
        assert!(jumped.velocity.x > 5.0);
        assert!(jumped.velocity.y.abs() < 1e-9);
        assert!(jumped.position.x > 1000.0);
        let mut state = jumped;
        for tick in 2..180 {
            let input = PlayerBodyInput {
                jump: true,
                ..PlayerBodyInput::idle(Tick(tick))
            };
            state = step_player_body(&state, &input, &params, &collider);
            if tick > 100 {
                assert!(state.grounded);
            }
        }
        state = step_player_body(
            &state,
            &PlayerBodyInput::idle(Tick(180)),
            &params,
            &collider,
        );
        let press = PlayerBodyInput {
            jump: true,
            ..PlayerBodyInput::idle(Tick(181))
        };
        assert!(!step_player_body(&state, &press, &params, &collider).grounded);
    }
}
