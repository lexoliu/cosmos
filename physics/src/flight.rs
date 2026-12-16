//! Voxel ship boarding, control seats, thruster/RCS wrenches, dynamic fuel mass,
//! wing-voxel aerodynamics with stall, and 6-DoF atmosphere-to-orbit flight control.

use std::collections::VecDeque;
use std::f64::consts::{FRAC_PI_2, TAU};

use glam::{DMat3, DQuat, DVec3};
use rustc_hash::{FxHashMap, FxHashSet};
use thiserror::Error;

use cosmos_core::coord::WorldPos;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_voxel::VoxelWorld;

use crate::body::{FACE_NORMALS, FACE_OFFSETS, SurfaceVoxel, VoxelBody};
use crate::gravity::{DEFAULT_DRAG_COEFFICIENT, GravityField, MediumSample, MediumSampler};
use crate::mass::{
    MassProperties, VOXEL_VOLUME_M3, point_mass_inertia, symmetrize, voxel_self_inertia,
};
use crate::morton::world_morton_key;

/// Standard gravitational acceleration `g₀` used for specific impulse fuel consumption (`m/s²`).
pub const STANDARD_GRAVITY_M_S2: f64 = 9.806_65;

/// Universal ideal-gas constant `R` in `J/(mol·K)`.
pub const IDEAL_GAS_CONSTANT_J_MOL_K: f64 = 8.314_462_6;

/// Reference sea-level air density on Earth-like starter worlds (`kg/m³`).
pub const DEFAULT_SEA_LEVEL_DENSITY_KG_M3: f64 = 1.225;

/// Minimum dynamic pressure (`Pa`) below which wing lift stalls smoothly to zero.
pub const DEFAULT_MIN_DYNAMIC_PRESSURE_PA: f64 = 2.0;

/// Default upper bound on connected voxels included when assembling a world ship.
pub const DEFAULT_MAX_SHIP_VOXELS: usize = 4096;

/// Default propellant mass capacity per assembled [`FuelTank`] voxel (`kg`).
pub const DEFAULT_FUEL_CAPACITY_PER_TANK_KG: f64 = 10_000.0;

/// Default specific impulse `I_sp` of assembled main thrusters (`s`).
pub const DEFAULT_ASSEMBLED_THRUSTER_ISP_S: f64 = 450.0;

/// Minimum surface thrust-to-weight ratio (at 1g) guaranteed for assembled fueled ships.
pub const DEFAULT_ASSEMBLED_MIN_TWR: f64 = 2.5;

/// Minimum base thrust magnitude per assembled main thruster voxel (`N`).
pub const DEFAULT_ASSEMBLED_BASE_THRUST_N: f64 = 150_000.0;

/// Default lifting planform area per assembled [`WingVoxel`] (`m²`).
pub const DEFAULT_ASSEMBLED_WING_AREA_M2: f64 = 4.0;

/// Active player input focus switched upon boarding or exiting a control seat.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InputFocus {
    /// Standard on-foot or EVA character movement.
    #[default]
    PlayerMovement,
    /// Piloting a voxel ship from a boarded control seat.
    FlightControl,
}

/// Errors produced by control seat boarding, ship assembly setup, or flight control.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum FlightError {
    /// No control seat exists at the requested body-local voxel coordinate.
    #[error("no control seat at body-local voxel {0:?}")]
    SeatNotFound(WorldPos),
    /// The control seat is already occupied by another player.
    #[error("control seat at {seat_voxel:?} is already occupied by player {occupant_id}")]
    SeatOccupied {
        /// Body-local voxel coordinate of the occupied seat.
        seat_voxel: WorldPos,
        /// Occupying player identifier.
        occupant_id: u64,
    },
    /// The control seat voxel is no longer solid on the [`VoxelBody`].
    #[error("control seat voxel {0:?} is missing from VoxelBody")]
    SeatVoxelMissing(WorldPos),
    /// The player is already seated in a control seat.
    #[error("player {player_id} is already seated on body {body_id}")]
    AlreadySeated {
        /// Player identifier.
        player_id: u64,
        /// Ship body identifier.
        body_id: u64,
    },
    /// Attempted to unboard a player who is not seated on this ship.
    #[error("player {0} is not seated in any control seat on this ship")]
    NotSeated(u64),
    /// Seat or ship basis vectors were degenerate or collinear.
    #[error("invalid orthogonal local basis vectors")]
    InvalidBasis,
    /// Provided [`VoxelBody`] ID does not match [`ShipAssembly::body_id`].
    #[error("ship assembly belongs to body {expected}, got {actual}")]
    BodyMismatch {
        /// Expected body ID stored on the ship assembly.
        expected: u64,
        /// Actual [`VoxelBody::id`] passed by the caller.
        actual: u64,
    },
    /// No control seat voxel exists at the requested assembly origin.
    #[error("no control seat material at world voxel {0:?}")]
    NoControlSeat(WorldPos),
    /// Assembly did not find any ship voxels to detach.
    #[error("ship assembly contains no voxels")]
    EmptyShip,
    /// Connected ship component exceeded the configured maximum voxel count.
    #[error("connected ship exceeds maximum size of {max_voxels} voxels")]
    ShipTooLarge {
        /// Configured upper bound on connected ship voxels.
        max_voxels: usize,
    },
    /// Landed ship did not satisfy velocity, clearance, or ground-support criteria for anchoring.
    #[error("ship cannot be re-anchored to the static voxel world in its current state")]
    NotAnchorable,
}

/// A pilot control seat placed on a [`VoxelBody`] at a body-local voxel coordinate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ControlSeat {
    /// Body-local integer voxel coordinate containing the seat block.
    pub local_voxel: WorldPos,
    /// Body-local offset from the voxel center `(x + 0.5, y + 0.5, z + 0.5)` to the player root/eye.
    pub seat_offset: DVec3,
    /// Unit forward direction in body-local space when seated.
    pub local_forward: DVec3,
    /// Unit upward direction in body-local space when seated.
    pub local_up: DVec3,
    /// Currently seated player ID, if occupied.
    pub occupant_player_id: Option<u64>,
}

impl ControlSeat {
    /// Creates an unoccupied control seat at `local_voxel` with the given orthogonal local
    /// `forward` and `up` directions.
    ///
    /// # Errors
    ///
    /// Returns [`FlightError::InvalidBasis`] if `forward` or `up` is zero-length or collinear.
    pub fn new(local_voxel: WorldPos, forward: DVec3, up: DVec3) -> Result<Self, FlightError> {
        let (_, f, u) = orthonormal_basis(forward, up)?;
        Ok(Self {
            local_voxel,
            seat_offset: DVec3::new(0.0, 0.5, 0.0),
            local_forward: f,
            local_up: u,
            occupant_player_id: None,
        })
    }

    /// Body-local attachment position in metres.
    #[must_use]
    pub fn seat_local_position(&self) -> DVec3 {
        voxel_center_dvec3(self.local_voxel) + self.seat_offset
    }

    /// Body-local orientation quaternion mapping canonical `-Z` forward and `+Y` up onto
    /// `self.local_forward` and `self.local_up`.
    #[must_use]
    pub fn seat_local_orientation(&self) -> DQuat {
        orientation_from_forward_up(self.local_forward, self.local_up)
    }

    /// Computes the attached player pose in both body-local and world coordinates.
    #[must_use]
    pub fn attachment_pose(&self, body: &VoxelBody, player_id: u64) -> PlayerAttachment {
        let local_position = self.seat_local_position();
        let local_rotation = self.seat_local_orientation();
        let world_position = body.local_to_world(local_position);
        let world_rotation = (body.rotation.normalize() * local_rotation).normalize();
        let world_velocity = body.velocity_at_world_point(world_position);

        PlayerAttachment {
            player_id,
            body_id: body.id,
            seat_voxel: self.local_voxel,
            local_position,
            local_rotation,
            world_position,
            world_rotation,
            world_velocity,
        }
    }
}

/// World- and local-space player pose attached to a boarded [`ControlSeat`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerAttachment {
    /// Player identifier.
    pub player_id: u64,
    /// Boarded [`VoxelBody::id`].
    pub body_id: u64,
    /// Body-local voxel coordinate of the occupied control seat.
    pub seat_voxel: WorldPos,
    /// Attached position in body-local coordinates (`m`).
    pub local_position: DVec3,
    /// Attached orientation in body-local coordinates.
    pub local_rotation: DQuat,
    /// Attached position in world coordinates (`m`).
    pub world_position: DVec3,
    /// Attached orientation in world coordinates.
    pub world_rotation: DQuat,
    /// Linear velocity of the seat attachment point in world space (`m/s`).
    pub world_velocity: DVec3,
}

/// Boarding state for a player interacting with ships.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum BoardingState {
    /// Player is on foot or in EVA, using character movement controls.
    #[default]
    OnFoot,
    /// Player is seated in a ship control seat, attached in body-local coordinates.
    Seated {
        /// Occupied [`VoxelBody::id`].
        body_id: u64,
        /// Body-local voxel coordinate of the occupied control seat.
        seat_voxel: WorldPos,
        /// Seat attachment offset in body-local coordinates (`m`).
        local_position: DVec3,
        /// Seat orientation in body-local coordinates.
        local_rotation: DQuat,
    },
}

impl BoardingState {
    /// Returns the active [`InputFocus`] corresponding to this boarding state.
    #[must_use]
    pub const fn input_focus(&self) -> InputFocus {
        match self {
            Self::OnFoot => InputFocus::PlayerMovement,
            Self::Seated { .. } => InputFocus::FlightControl,
        }
    }

    /// Returns whether the player is currently seated in a vehicle.
    #[must_use]
    pub const fn is_seated(&self) -> bool {
        matches!(self, Self::Seated { .. })
    }

    /// Returns the boarded [`VoxelBody::id`] when seated.
    #[must_use]
    pub const fn seated_body_id(&self) -> Option<u64> {
        match self {
            Self::OnFoot => None,
            Self::Seated { body_id, .. } => Some(*body_id),
        }
    }

    /// Evaluates the current world-space attachment pose against `body`, if seated on it.
    #[must_use]
    pub fn world_pose(&self, body: &VoxelBody, player_id: u64) -> Option<PlayerAttachment> {
        let Self::Seated {
            body_id,
            seat_voxel,
            local_position,
            local_rotation,
        } = *self
        else {
            return None;
        };
        if body.id != body_id {
            return None;
        }
        let world_position = body.local_to_world(local_position);
        Some(PlayerAttachment {
            player_id,
            body_id,
            seat_voxel,
            local_position,
            local_rotation,
            world_position,
            world_rotation: (body.rotation.normalize() * local_rotation).normalize(),
            world_velocity: body.velocity_at_world_point(world_position),
        })
    }
}

/// Computes ideal-gas mass density `ρ = P · M / (R · T)` in `kg/m³`.
#[must_use]
pub fn ideal_gas_density_kg_m3(
    pressure_pa: f64,
    molar_mass_kg_mol: f64,
    temperature_k: f64,
) -> f64 {
    if pressure_pa <= 0.0 || molar_mass_kg_mol <= 0.0 || temperature_k <= 0.0 {
        return 0.0;
    }
    (pressure_pa * molar_mass_kg_mol) / (IDEAL_GAS_CONSTANT_J_MOL_K * temperature_k)
}

/// Analytic radial barometric atmosphere model for a spherical planet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanetaryAtmosphere {
    /// Identifier matching the parent [`crate::gravity::GravitySource::id`].
    pub planet_id: u64,
    /// Planet center in world coordinates (`m`).
    pub center: DVec3,
    /// Mean solid surface radius (`m`).
    pub surface_radius_m: f64,
    /// Top of sensible atmosphere above `surface_radius_m` (`m`).
    pub atmosphere_height_m: f64,
    /// Barometric scale height `H` (`m`), e.g. `1_200.0 m`.
    pub scale_height_m: f64,
    /// Surface pressure `P₀` in pascals (`Pa`), e.g. `101_325.0 Pa`.
    pub surface_pressure_pa: f64,
    /// Surface temperature `T₀` in kelvin (`K`), e.g. `288.15 K`.
    pub surface_temperature_k: f64,
    /// Tropospheric lapse rate (`K/m`), e.g. `0.0065 K/m`.
    pub lapse_rate_k_per_m: f64,
    /// Mean molar mass of atmospheric gas (`kg/mol`), e.g. `0.028_964_7 kg/mol` for dry air.
    pub molar_mass_kg_mol: f64,
    /// Uniform background wind velocity (`m/s`).
    pub wind_velocity_m_s: DVec3,
}

impl PlanetaryAtmosphere {
    /// Creates an Earth-like nitrogen/oxygen atmosphere centered at `center`.
    #[must_use]
    pub const fn earth_like(
        planet_id: u64,
        center: DVec3,
        surface_radius_m: f64,
        atmosphere_height_m: f64,
    ) -> Self {
        Self {
            planet_id,
            center,
            surface_radius_m,
            atmosphere_height_m,
            scale_height_m: 1_200.0,
            surface_pressure_pa: 101_325.0,
            surface_temperature_k: 288.15,
            lapse_rate_k_per_m: 0.0065,
            molar_mass_kg_mol: 0.028_964_7,
            wind_velocity_m_s: DVec3::ZERO,
        }
    }

    /// Barometric pressure `P(h) = P₀ · exp(-max(h, 0) / H)` in pascals (`Pa`).
    ///
    /// Returns `0.0` at or above `atmosphere_height_m`, with a smooth `C¹` taper over the top
    /// 5% of the atmosphere so aerodynamic forces vanish smoothly into space.
    #[must_use]
    pub fn pressure_at_altitude(&self, altitude_m: f64) -> f64 {
        if self.atmosphere_height_m <= 0.0
            || self.scale_height_m <= 0.0
            || altitude_m >= self.atmosphere_height_m
        {
            return 0.0;
        }
        let h = altitude_m.max(0.0);
        let raw = self.surface_pressure_pa * (-h / self.scale_height_m).exp();
        let taper_start = self.atmosphere_height_m * 0.95;
        if h <= taper_start {
            raw
        } else {
            let t = (h - taper_start) / (self.atmosphere_height_m - taper_start);
            raw * (1.0 - smoothstep(0.0, 1.0, t))
        }
    }

    /// Atmospheric temperature `T(h)` in kelvin (`K`).
    #[must_use]
    pub fn temperature_at_altitude(&self, altitude_m: f64) -> f64 {
        let h = altitude_m.max(0.0);
        self.lapse_rate_k_per_m
            .mul_add(-h, self.surface_temperature_k)
            .max(180.0)
    }

    /// Local barometric density `ρ(h) = P(h) · M / (R · T(h))` in `kg/m³`.
    #[must_use]
    pub fn density_at_altitude(&self, altitude_m: f64) -> f64 {
        let p = self.pressure_at_altitude(altitude_m);
        if p <= 0.0 {
            return 0.0;
        }
        let t = self.temperature_at_altitude(altitude_m);
        ideal_gas_density_kg_m3(p, self.molar_mass_kg_mol, t)
    }

    /// Samples medium density and wind velocity at `world_pos`.
    #[must_use]
    pub fn sample_at_world_pos(&self, world_pos: DVec3) -> MediumSample {
        let altitude_m = (world_pos - self.center).length() - self.surface_radius_m;
        let density_kg_m3 = self.density_at_altitude(altitude_m);
        if density_kg_m3 <= 0.0 {
            MediumSample::VACUUM
        } else {
            MediumSample {
                density_kg_m3,
                velocity_m_s: self.wind_velocity_m_s,
            }
        }
    }
}

impl MediumSampler for PlanetaryAtmosphere {
    fn sample_medium(&self, world_pos: DVec3) -> MediumSample {
        self.sample_at_world_pos(world_pos)
    }
}

/// Multi-planet [`MediumSampler`] evaluating radial barometric atmospheres deterministically.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AtmosphereField {
    atmospheres: Vec<PlanetaryAtmosphere>,
}

impl AtmosphereField {
    /// Creates an empty atmosphere field (vacuum everywhere).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            atmospheres: Vec::new(),
        }
    }

    /// Inserts or replaces a planetary atmosphere, sorted deterministically by `planet_id`.
    pub fn insert(&mut self, atmosphere: PlanetaryAtmosphere) {
        if let Some(existing) = self
            .atmospheres
            .iter_mut()
            .find(|a| a.planet_id == atmosphere.planet_id)
        {
            *existing = atmosphere;
        } else {
            self.atmospheres.push(atmosphere);
            self.atmospheres.sort_by_key(|a| a.planet_id);
        }
    }

    /// Returns all registered atmospheres in deterministic `planet_id` order.
    #[must_use]
    pub fn atmospheres(&self) -> &[PlanetaryAtmosphere] {
        &self.atmospheres
    }

    /// Looks up the atmosphere for `planet_id`.
    #[must_use]
    pub fn get(&self, planet_id: u64) -> Option<&PlanetaryAtmosphere> {
        self.atmospheres
            .binary_search_by_key(&planet_id, |a| a.planet_id)
            .ok()
            .map(|idx| &self.atmospheres[idx])
    }
}

impl MediumSampler for AtmosphereField {
    fn sample_medium(&self, world_pos: DVec3) -> MediumSample {
        let mut best = MediumSample::VACUUM;
        for atm in &self.atmospheres {
            let sample = atm.sample_at_world_pos(world_pos);
            if sample.density_kg_m3 > best.density_kg_m3 {
                best = sample;
            }
        }
        best
    }
}

/// Functional role of an individual thruster voxel on a ship.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ThrusterKind {
    /// Main forward propulsion engine driven by throttle (or script `thruster.set_power`).
    Main,
    /// Vertical takeoff/landing engine supporting hover assist.
    Vtol,
    /// Reaction Control System nozzle providing 6-DoF rotation and translation.
    Rcs,
    /// Retrograde / reverse-thrust engine.
    Retro,
}

/// Individual thruster voxel mounted on a [`VoxelBody`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThrusterBlock {
    /// Body-local voxel coordinate of the thruster block.
    pub local_voxel: WorldPos,
    /// Body-local force application point in metres (defaults to voxel center).
    pub local_position: DVec3,
    /// Unit direction in body-local coordinates along which thrust pushes the ship.
    pub thrust_direction_local: DVec3,
    /// Maximum thrust magnitude in newtons (`N`).
    pub max_thrust_n: f64,
    /// Specific impulse `I_sp` in seconds (`s`). Mass flow is `F / (I_sp · g₀)`.
    pub specific_impulse_s: f64,
    /// Thruster functional category.
    pub kind: ThrusterKind,
    /// Current instantaneous power fraction in `[0.0, 1.0]`.
    pub current_power: f64,
    /// Optional script-driven power override (used by `thruster.set_power`).
    pub script_power_override: Option<f64>,
}

impl ThrusterBlock {
    /// Constructs a thruster at `local_voxel` pushing the ship along `thrust_direction_local`.
    ///
    /// # Errors
    ///
    /// Returns [`FlightError::InvalidBasis`] if `thrust_direction_local` is zero-length.
    pub fn new(
        local_voxel: WorldPos,
        thrust_direction_local: DVec3,
        max_thrust_n: f64,
        specific_impulse_s: f64,
        kind: ThrusterKind,
    ) -> Result<Self, FlightError> {
        let dir = thrust_direction_local.normalize_or_zero();
        if dir.length_squared() < 0.5 {
            return Err(FlightError::InvalidBasis);
        }
        Ok(Self {
            local_voxel,
            local_position: voxel_center_dvec3(local_voxel),
            thrust_direction_local: dir,
            max_thrust_n: max_thrust_n.max(0.0),
            specific_impulse_s: specific_impulse_s.max(1.0),
            kind,
            current_power: 0.0,
            script_power_override: None,
        })
    }

    /// Torque per unit thrust (`N·m / N = m`) exerted about `center_of_mass` in body-local space.
    #[must_use]
    pub fn unit_torque_local(&self, center_of_mass: DVec3) -> DVec3 {
        (self.local_position - center_of_mass).cross(self.thrust_direction_local)
    }
}

/// Propellant tank voxel carrying consumable fuel mass in kilograms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FuelTank {
    /// Body-local voxel coordinate of the tank block.
    pub local_voxel: WorldPos,
    /// Maximum propellant mass capacity in kilograms (`kg`).
    pub capacity_kg: f64,
    /// Current remaining propellant mass in kilograms (`kg`).
    pub propellant_kg: f64,
}

impl FuelTank {
    /// Creates a fuel tank at `local_voxel` filled to `propellant_kg` (clamped to `[0, capacity_kg]`).
    #[must_use]
    pub const fn new(local_voxel: WorldPos, capacity_kg: f64, propellant_kg: f64) -> Self {
        let cap = capacity_kg.max(0.0);
        Self {
            local_voxel,
            capacity_kg: cap,
            propellant_kg: propellant_kg.clamp(0.0, cap),
        }
    }

    /// Body-local center position of this tank voxel in metres.
    #[must_use]
    pub fn local_position(&self) -> DVec3 {
        voxel_center_dvec3(self.local_voxel)
    }
}

/// Aerodynamic lifting wing voxel mounted on a [`VoxelBody`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WingVoxel {
    /// Body-local voxel coordinate of the wing block.
    pub local_voxel: WorldPos,
    /// Unit forward chord direction in body-local space.
    pub chord_dir_local: DVec3,
    /// Unit surface normal (positive lift direction at positive angle of attack) in body-local space.
    pub lift_normal_local: DVec3,
    /// Effective planform area of this wing voxel (`m²`).
    pub area_m2: f64,
    /// Zero-lift angle of attack offset (`rad`, `0.0` for symmetric airfoils).
    pub zero_lift_aoa_rad: f64,
    /// Pre-stall lift curve slope `dC_L/dα` (`rad⁻¹`, e.g. `5.0`).
    pub lift_slope: f64,
    /// Critical angle of attack (`rad`) beyond which flow separates and lift stalls.
    pub critical_aoa_rad: f64,
    /// Maximum pre-stall lift coefficient magnitude.
    pub max_cl: f64,
    /// Induced drag factor `k` in `C_D,i = k · C_L²`.
    pub induced_drag_factor: f64,
    /// Minimum dynamic pressure (`Pa`) required for attached lift generation.
    pub min_dynamic_pressure_pa: f64,
}

impl WingVoxel {
    /// Creates a wing voxel with realistic aerodynamic stall parameters.
    ///
    /// # Errors
    ///
    /// Returns [`FlightError::InvalidBasis`] if `chord_dir_local` or `lift_normal_local` is
    /// degenerate or collinear.
    pub fn new(
        local_voxel: WorldPos,
        chord_dir_local: DVec3,
        lift_normal_local: DVec3,
        area_m2: f64,
    ) -> Result<Self, FlightError> {
        let (_, chord, normal) = orthonormal_basis(chord_dir_local, lift_normal_local)?;
        Ok(Self {
            local_voxel,
            chord_dir_local: chord,
            lift_normal_local: normal,
            area_m2: area_m2.max(0.0),
            zero_lift_aoa_rad: 0.0,
            lift_slope: 5.0,
            critical_aoa_rad: 15.0_f64.to_radians(),
            max_cl: 1.3,
            induced_drag_factor: 0.06,
            min_dynamic_pressure_pa: DEFAULT_MIN_DYNAMIC_PRESSURE_PA,
        })
    }
}

/// Evaluates the lift coefficient `C_L(α)` and stall fraction for `wing` at angle of attack
/// `alpha_rad` and dynamic pressure `dynamic_pressure_pa`.
///
/// Returns `(c_l, is_stalled)`. Beyond `critical_aoa_rad`, attached-flow lift drops smoothly into
/// a separated post-stall `0.75 · sin(2α)` flat-plate curve; below `min_dynamic_pressure_pa`, lift
/// fades smoothly to zero.
#[must_use]
pub fn wing_lift_coefficient(
    alpha_rad: f64,
    dynamic_pressure_pa: f64,
    wing: &WingVoxel,
) -> (f64, bool) {
    if dynamic_pressure_pa <= 0.0 || wing.area_m2 <= 0.0 {
        return (0.0, true);
    }

    let min_q = wing.min_dynamic_pressure_pa.max(1e-6);
    let q_factor = smoothstep(0.0, min_q, dynamic_pressure_pa);
    if q_factor <= 0.0 {
        return (0.0, true);
    }

    let eff_alpha = alpha_rad - wing.zero_lift_aoa_rad;
    let abs_alpha = eff_alpha.abs();
    let crit = wing.critical_aoa_rad.max(0.05);

    // Smooth pre-stall curve clamped gently near `max_cl`.
    let raw_linear = wing.lift_slope * eff_alpha;
    let attached_cl = if wing.max_cl > 0.0 {
        wing.max_cl * (raw_linear / wing.max_cl).tanh()
    } else {
        0.0
    };

    // Smooth stall transition across `[crit, crit + 0.14 rad (~8 deg)]`.
    let stall_blend = smoothstep(crit, crit + 0.14, abs_alpha);
    let post_stall_cl = 0.75 * (2.0 * eff_alpha).sin();
    let combined_cl = post_stall_cl.mul_add(stall_blend, attached_cl * (1.0 - stall_blend));

    let is_stalled = abs_alpha > crit || dynamic_pressure_pa < min_q;
    (combined_cl * q_factor, is_stalled)
}

/// Instantaneous aerodynamic forces and torques evaluated over a ship's wing voxels and hull.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AerodynamicResult {
    /// Total wing lift force in world space (`N`).
    pub lift_force_world: DVec3,
    /// Total wing induced + profile drag force in world space (`N`).
    pub wing_drag_force_world: DVec3,
    /// Total wing aerodynamic torque about `world_center_of_mass` (`N·m`).
    pub wing_torque_world: DVec3,
    /// Hull surface-voxel quadratic drag force in world space (`N`).
    pub hull_drag_force_world: DVec3,
    /// Hull surface-voxel drag torque about `world_center_of_mass` (`N·m`).
    pub hull_drag_torque_world: DVec3,
    /// Mean angle of attack across active wings (`rad`).
    pub mean_alpha_rad: f64,
    /// Number of wing voxels currently stalled (`|α| > α_crit` or low dynamic pressure).
    pub stalled_wing_count: usize,
}

/// Flight control regime blending smoothly with atmospheric density.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlightRegime {
    /// Dense atmosphere dominated by aerodynamic lift and control surfaces.
    Atmospheric,
    /// Upper atmosphere blending aerodynamic forces into Newtonian flight.
    Transition,
    /// Vacuum / near-vacuum 6-DoF Newtonian space flight.
    #[default]
    Space,
}

/// Configuration for the deterministic SAS rotational damping PID controller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SasPidConfig {
    /// Proportional angular-rate damping gain (`s⁻¹`).
    pub kp: f64,
    /// Integral angular-rate damping gain (`s⁻²`).
    pub ki: f64,
    /// Derivative angular-acceleration damping gain (dimensionless).
    pub kd: f64,
    /// Anti-windup clamp on integrated angular velocity error (`rad`).
    pub integral_limit: f64,
}

impl Default for SasPidConfig {
    fn default() -> Self {
        Self {
            kp: 3.5,
            ki: 0.25,
            kd: 0.15,
            integral_limit: 1.0,
        }
    }
}

/// Persistent deterministic state of the SAS PID controller in body-local coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SasPidState {
    /// Accumulated angular velocity error integral (`rad`).
    pub integral_error: DVec3,
    /// Previous body-local angular velocity error (`rad/s`) for derivative damping.
    pub prev_error: DVec3,
    /// Whether `prev_error` has been initialized by a prior step.
    pub initialized: bool,
}

impl SasPidState {
    /// Resets accumulated PID state (e.g. when SAS is toggled off or manual rotation is applied).
    pub const fn reset(&mut self) {
        self.integral_error = DVec3::ZERO;
        self.prev_error = DVec3::ZERO;
        self.initialized = false;
    }

    /// Evaluates desired body-local angular acceleration (`rad/s²`) to damp `omega_local`.
    pub fn update(
        &mut self,
        target_omega_local: DVec3,
        current_omega_local: DVec3,
        config: SasPidConfig,
        dt_seconds: f64,
    ) -> DVec3 {
        if dt_seconds <= 0.0 {
            return DVec3::ZERO;
        }
        let error = target_omega_local - current_omega_local;
        let limit = config.integral_limit.max(0.0);
        self.integral_error = (self.integral_error + error * dt_seconds)
            .clamp(DVec3::splat(-limit), DVec3::splat(limit));
        let deriv = if self.initialized {
            (error - self.prev_error) / dt_seconds
        } else {
            self.initialized = true;
            DVec3::ZERO
        };
        self.prev_error = error;
        error * config.kp + self.integral_error * config.ki + deriv * config.kd
    }
}

/// Pilot and autopilot flight inputs for one simulation step.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct FlightControlInput {
    /// Pitch command in `[-1.0, 1.0]` (`+1` nose up, `-1` nose down).
    pub pitch: f64,
    /// Yaw command in `[-1.0, 1.0]` (`+1` yaw left, `-1` yaw right).
    pub yaw: f64,
    /// Roll command in `[-1.0, 1.0]` (`+1` roll right, `-1` roll left).
    pub roll: f64,
    /// Forward/backward RCS/engine surge in `[-1.0, 1.0]` (`+1` forward, `-1` backward).
    pub surge: f64,
    /// Left/right RCS strafe in `[-1.0, 1.0]` (`+1` right, `-1` left).
    pub strafe: f64,
    /// Up/down RCS heave or VTOL vertical velocity bias in `[-1.0, 1.0]` (`+1` up, `-1` down).
    pub heave: f64,
    /// Incremental throttle change rate (`fraction/s`), e.g. `+0.5` for Shift, `-0.5` for Ctrl.
    pub throttle_delta: f64,
    /// Optional explicit throttle override in `[0.0, 1.0]`.
    pub throttle_override: Option<f64>,
    /// Boost toggle (`Shift` in space flight), driving main engines to full power while held.
    pub boost: bool,
    /// Kill rotation (`Z` in space flight), engaging maximum SAS rate damping.
    pub kill_rotation: bool,
    /// Kill relative velocity (`X` in space flight), engaging retrograde translational braking.
    pub kill_relative_velocity: bool,
    /// Toggle VTOL hover assist (`Space` in atmosphere).
    pub toggle_hover: bool,
    /// Toggle SAS stability assist.
    pub toggle_sas: bool,
    /// Toggle RCS rotation/translation thrusters.
    pub toggle_rcs: bool,
    /// Toggle landing gear state.
    pub toggle_gear: bool,
    /// Optional explicit world-space reference velocity (`m/s`) for relative braking (`X`).
    /// When `None`, brakes relative to the dominant gravity source's velocity.
    pub reference_velocity_world: Option<DVec3>,
}

/// Summary of thruster and RCS actuation for one physics step.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ThrusterActuationReport {
    /// Net world-space thruster force applied (`N`).
    pub force_world: DVec3,
    /// Net world-space thruster torque about `world_center_of_mass` (`N·m`).
    pub torque_world: DVec3,
    /// Sum of active thruster force magnitudes (`N`).
    pub total_thrust_n: f64,
    /// Propellant consumed during this step (`kg`).
    pub fuel_consumed_kg: f64,
}

/// Complete telemetry output of one [`ShipAssembly::step_flight`] call.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FlightStepReport {
    /// Timestep integrated (`s`).
    pub dt_seconds: f64,
    /// Active flight regime derived from local atmospheric density.
    pub flight_regime: FlightRegime,
    /// Local barometric atmospheric density (`kg/m³`).
    pub atmosphere_density_kg_m3: f64,
    /// Normalized atmospheric blend in `[0.0, 1.0]`.
    pub atmosphere_blend: f64,
    /// Sum of active thruster magnitudes (`N`).
    pub total_thrust_n: f64,
    /// Net thruster force in world space (`N`).
    pub thruster_force_world: DVec3,
    /// Net thruster torque about `world_center_of_mass` (`N·m`).
    pub thruster_torque_world: DVec3,
    /// Net aerodynamic wing lift force in world space (`N`).
    pub aero_lift_world: DVec3,
    /// Net aerodynamic drag (wings + hull) in world space (`N`).
    pub aero_drag_world: DVec3,
    /// Net aerodynamic torque about `world_center_of_mass` (`N·m`).
    pub aero_torque_world: DVec3,
    /// Propellant mass consumed in this step (`kg`).
    pub fuel_consumed_kg: f64,
    /// Remaining propellant mass across all fuel tanks (`kg`).
    pub fuel_remaining_kg: f64,
    /// Non-gravitational velocity impulse magnitude `|a_nongrav| · dt` (`m/s`) for rails logic.
    pub non_gravitational_dv_m_s: f64,
    /// Number of wing voxels currently in stall.
    pub stalled_wing_count: usize,
}

/// Flight systems, control seats, thrusters, fuel tanks, and aerodynamic wings bound to a [`VoxelBody`].
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct ShipAssembly {
    /// Identifier of the backing [`VoxelBody`].
    pub body_id: u64,
    /// Canonical ship nose forward unit direction in body-local space (default `-Z`).
    pub forward_axis_local: DVec3,
    /// Canonical ship dorsal up unit direction in body-local space (default `+Y`).
    pub up_axis_local: DVec3,
    /// Control seats mounted on the ship, sorted deterministically by Morton key.
    pub seats: Vec<ControlSeat>,
    /// Thruster blocks mounted on the ship, sorted deterministically by Morton key.
    pub thrusters: Vec<ThrusterBlock>,
    /// Fuel tank blocks mounted on the ship, sorted deterministically by Morton key.
    pub fuel_tanks: Vec<FuelTank>,
    /// Aerodynamic wing voxels mounted on the ship, sorted deterministically by Morton key.
    pub wings: Vec<WingVoxel>,
    /// Current main engine throttle in `[0.0, 1.0]`.
    pub throttle: f64,
    /// Stability Assist System (SAS) PID rotational damping enabled flag.
    pub sas_enabled: bool,
    /// Reaction Control System (RCS) enabled flag.
    pub rcs_enabled: bool,
    /// Landing gear deployed indicator.
    pub gear_deployed: bool,
    /// VTOL hover assist active flag.
    pub hover_enabled: bool,
    /// Hull drag coefficient passed to [`VoxelBody::compute_drag_force_and_torque`].
    pub drag_coefficient: f64,
    /// Aerodynamic control surface torque coefficient (`N·m` per `Pa` of dynamic pressure at
    /// full deflection), scaling with `0.5 · ρ · v²`.
    pub aero_control_torque_per_q_nm_pa: f64,
    /// Optional reaction-wheel torque authority (`N·m`, defaults to `0.0` so pure thruster/RCS
    /// physics is strictly observed unless explicitly equipped).
    pub reaction_wheel_torque_nm: f64,
    /// SAS PID gains.
    pub sas_pid: SasPidConfig,
    /// SAS PID controller state.
    pub sas_state: SasPidState,
    /// Cached dry structural mass properties of the backing [`VoxelBody`].
    dry_mass_cache: Option<MassProperties>,
    /// Cached occupied local voxels of the backing [`VoxelBody`] for fast buoyancy/drag.
    occupied_voxels_cache: Option<Vec<WorldPos>>,
    /// Cached surface voxels of the backing [`VoxelBody`] for fast aerodynamic drag.
    surface_voxels_cache: Option<Vec<SurfaceVoxel>>,
}

impl ShipAssembly {
    /// Creates a new [`ShipAssembly`] bound to `body_id` with standard `-Z` forward and `+Y` up.
    #[must_use]
    pub fn new(body_id: u64) -> Self {
        Self {
            body_id,
            forward_axis_local: DVec3::NEG_Z,
            up_axis_local: DVec3::Y,
            seats: Vec::new(),
            thrusters: Vec::new(),
            fuel_tanks: Vec::new(),
            wings: Vec::new(),
            throttle: 0.0,
            sas_enabled: true,
            rcs_enabled: true,
            gear_deployed: true,
            hover_enabled: false,
            drag_coefficient: DEFAULT_DRAG_COEFFICIENT,
            aero_control_torque_per_q_nm_pa: 0.0,
            reaction_wheel_torque_nm: 0.0,
            sas_pid: SasPidConfig::default(),
            sas_state: SasPidState::default(),
            dry_mass_cache: None,
            occupied_voxels_cache: None,
            surface_voxels_cache: None,
        }
    }

    /// Creates a [`ShipAssembly`] with custom orthogonal ship-local `forward` and `up` axes.
    ///
    /// # Errors
    ///
    /// Returns [`FlightError::InvalidBasis`] if `forward` or `up` is zero-length or collinear.
    pub fn with_axes(body_id: u64, forward: DVec3, up: DVec3) -> Result<Self, FlightError> {
        let (_, f, u) = orthonormal_basis(forward, up)?;
        let mut ship = Self::new(body_id);
        ship.forward_axis_local = f;
        ship.up_axis_local = u;
        Ok(ship)
    }

    /// Canonical ship-local starboard (`+right`) unit axis `forward × up`.
    #[must_use]
    pub fn right_axis_local(&self) -> DVec3 {
        self.forward_axis_local
            .cross(self.up_axis_local)
            .normalize_or_zero()
    }

    /// Adds or replaces a [`ControlSeat`], maintaining deterministic Morton order.
    pub fn add_seat(&mut self, seat: ControlSeat) {
        if let Some(existing) = self
            .seats
            .iter_mut()
            .find(|s| s.local_voxel == seat.local_voxel)
        {
            *existing = seat;
        } else {
            self.seats.push(seat);
            self.seats.sort_by_key(|s| world_morton_key(s.local_voxel));
        }
    }

    /// Adds or replaces a [`ThrusterBlock`] matching the same voxel, kind, and thrust direction,
    /// maintaining deterministic Morton order.
    pub fn add_thruster(&mut self, thruster: ThrusterBlock) {
        if let Some(existing) = self.thrusters.iter_mut().find(|t| {
            t.local_voxel == thruster.local_voxel
                && t.kind == thruster.kind
                && t.thrust_direction_local
                    .dot(thruster.thrust_direction_local)
                    > 0.999
        }) {
            *existing = thruster;
        } else {
            self.thrusters.push(thruster);
            self.thrusters
                .sort_by_key(|t| world_morton_key(t.local_voxel));
        }
    }

    /// Adds or replaces a [`FuelTank`], maintaining deterministic Morton order.
    pub fn add_fuel_tank(&mut self, tank: FuelTank) {
        if let Some(existing) = self
            .fuel_tanks
            .iter_mut()
            .find(|t| t.local_voxel == tank.local_voxel)
        {
            *existing = tank;
        } else {
            self.fuel_tanks.push(tank);
            self.fuel_tanks
                .sort_by_key(|t| world_morton_key(t.local_voxel));
        }
    }

    /// Adds or replaces a [`WingVoxel`], maintaining deterministic Morton order.
    pub fn add_wing(&mut self, wing: WingVoxel) {
        if let Some(existing) = self
            .wings
            .iter_mut()
            .find(|w| w.local_voxel == wing.local_voxel)
        {
            *existing = wing;
        } else {
            self.wings.push(wing);
            self.wings.sort_by_key(|w| world_morton_key(w.local_voxel));
        }
    }

    /// Total remaining propellant mass across all fuel tanks in kilograms (`kg`).
    #[must_use]
    pub fn total_fuel_kg(&self) -> f64 {
        self.fuel_tanks.iter().map(|t| t.propellant_kg).sum()
    }

    /// Total propellant storage capacity across all fuel tanks in kilograms (`kg`).
    #[must_use]
    pub fn total_fuel_capacity_kg(&self) -> f64 {
        self.fuel_tanks.iter().map(|t| t.capacity_kg).sum()
    }

    /// Remaining fuel fraction in `[0.0, 1.0]` (`0.0` when there are no tanks).
    #[must_use]
    pub fn fuel_fraction(&self) -> f64 {
        let cap = self.total_fuel_capacity_kg();
        if cap <= 0.0 {
            0.0
        } else {
            (self.total_fuel_kg() / cap).clamp(0.0, 1.0)
        }
    }

    /// Sum of currently active thruster force magnitudes in newtons (`N`).
    #[must_use]
    pub fn active_thrust_n(&self) -> f64 {
        self.thrusters
            .iter()
            .map(|t| t.max_thrust_n * t.current_power.clamp(0.0, 1.0))
            .sum()
    }

    /// Sets or clears a script-driven power override (`0.0..=1.0`) on all [`ThrusterKind::Main`]
    /// thrusters (matching `assets/scripts/examples/autopilot.py` `thruster.set_power`).
    pub fn set_script_thruster_power(&mut self, power: Option<f64>) {
        let clamped = power.map(|p| p.clamp(0.0, 1.0));
        if let Some(p) = clamped {
            self.throttle = p;
        }
        for thruster in &mut self.thrusters {
            if thruster.kind == ThrusterKind::Main {
                thruster.script_power_override = clamped;
            }
        }
    }

    /// Boards `player_id` into the [`ControlSeat`] at `seat_voxel` on `body`.
    ///
    /// Attaches the player's pose in body-local coordinates and returns [`BoardingState::Seated`]
    /// together with the initial [`PlayerAttachment`].
    ///
    /// # Errors
    ///
    /// Returns [`FlightError`] if `body` does not match, the seat does not exist or is missing
    /// from the `VoxelBody`, the seat is already occupied, or the player is already seated.
    pub fn board_seat(
        &mut self,
        body: &VoxelBody,
        player_id: u64,
        seat_voxel: WorldPos,
        current_state: BoardingState,
    ) -> Result<(BoardingState, PlayerAttachment), FlightError> {
        if body.id != self.body_id {
            return Err(FlightError::BodyMismatch {
                expected: self.body_id,
                actual: body.id,
            });
        }
        if let BoardingState::Seated { body_id, .. } = current_state {
            return Err(FlightError::AlreadySeated { player_id, body_id });
        }
        if !body.has_solid_voxel(seat_voxel) {
            return Err(FlightError::SeatVoxelMissing(seat_voxel));
        }
        let Some(seat) = self.seats.iter_mut().find(|s| s.local_voxel == seat_voxel) else {
            return Err(FlightError::SeatNotFound(seat_voxel));
        };
        if let Some(occupant_id) = seat.occupant_player_id {
            return Err(FlightError::SeatOccupied {
                seat_voxel,
                occupant_id,
            });
        }
        seat.occupant_player_id = Some(player_id);
        let attachment = seat.attachment_pose(body, player_id);
        let state = BoardingState::Seated {
            body_id: body.id,
            seat_voxel,
            local_position: attachment.local_position,
            local_rotation: attachment.local_rotation,
        };
        Ok((state, attachment))
    }

    /// Unboards `player_id` from their occupied [`ControlSeat`], returning [`BoardingState::OnFoot`]
    /// and their current world-space exit position (`m`).
    ///
    /// # Errors
    ///
    /// Returns [`FlightError`] if `body` does not match or `player_id` is not seated on this ship.
    pub fn unboard_seat(
        &mut self,
        body: &VoxelBody,
        player_id: u64,
    ) -> Result<(BoardingState, DVec3), FlightError> {
        if body.id != self.body_id {
            return Err(FlightError::BodyMismatch {
                expected: self.body_id,
                actual: body.id,
            });
        }
        let Some(seat) = self
            .seats
            .iter_mut()
            .find(|s| s.occupant_player_id == Some(player_id))
        else {
            return Err(FlightError::NotSeated(player_id));
        };
        let exit_world_pos = body.local_to_world(seat.seat_local_position());
        seat.occupant_player_id = None;
        Ok((BoardingState::OnFoot, exit_world_pos))
    }

    /// Invalidates cached dry-hull mass and surface geometry (call if `body.chunks` were edited).
    pub fn invalidate_dry_mass_cache(&mut self) {
        self.dry_mass_cache = None;
        self.occupied_voxels_cache = None;
        self.surface_voxels_cache = None;
    }

    /// Recomputes and applies exact total mass, center of mass, and inertia tensor onto `body`,
    /// combining dry structural voxel mass with remaining propellant mass inside [`FuelTank`]s.
    ///
    /// Preserves world-space positions of all unedited ship voxels across `center_of_mass` shifts.
    ///
    /// # Errors
    ///
    /// Returns [`FlightError::BodyMismatch`] if `body.id != self.body_id`.
    pub fn sync_mass_properties(
        &mut self,
        body: &mut VoxelBody,
        materials: &MaterialRegistry,
    ) -> Result<MassProperties, FlightError> {
        if body.id != self.body_id {
            return Err(FlightError::BodyMismatch {
                expected: self.body_id,
                actual: body.id,
            });
        }

        let needs_rebuild = body.is_mass_dirty()
            || self.dry_mass_cache.is_none()
            || self.occupied_voxels_cache.is_none()
            || self.surface_voxels_cache.is_none();

        let dry = if needs_rebuild {
            self.occupied_voxels_cache = Some(body.occupied_voxels_morton());
            self.surface_voxels_cache = Some(body.surface_voxels());
            let computed = body.recompute_mass_properties(materials);
            self.dry_mass_cache = Some(computed);
            computed
        } else {
            self.dry_mass_cache.unwrap_or_default()
        };

        let mut total_mass = dry.mass;
        let mut weighted_com = dry.center_of_mass * dry.mass;

        for tank in &self.fuel_tanks {
            if tank.propellant_kg > 0.0 {
                total_mass += tank.propellant_kg;
                weighted_com += tank.local_position() * tank.propellant_kg;
            }
        }

        let combined = if total_mass <= 0.0 {
            MassProperties::default()
        } else {
            let com = weighted_com / total_mass;
            let mut inertia = DMat3::ZERO;
            if dry.mass > 0.0 {
                inertia +=
                    dry.inertia_tensor + point_mass_inertia(dry.mass, dry.center_of_mass - com);
            }
            for tank in &self.fuel_tanks {
                if tank.propellant_kg > 0.0 {
                    let offset = tank.local_position() - com;
                    inertia += voxel_self_inertia(tank.propellant_kg)
                        + point_mass_inertia(tank.propellant_kg, offset);
                }
            }
            MassProperties {
                mass: total_mass,
                center_of_mass: com,
                inertia_tensor: symmetrize(inertia),
            }
        };

        let had_mass = body.mass > 0.0;
        let old_com = body.center_of_mass;
        let old_world_com = body.world_center_of_mass();

        body.mass = combined.mass;
        body.center_of_mass = combined.center_of_mass;
        body.inertia_tensor = combined.inertia_tensor;

        if had_mass && combined.mass > 0.0 {
            let new_world_com =
                old_world_com + body.rotation.normalize() * (combined.center_of_mass - old_com);
            body.position = new_world_com - combined.center_of_mass;
        }

        Ok(combined)
    }

    /// Computes instantaneous wing-voxel lift, stall, wing drag, and hull drag forces/torques.
    #[must_use]
    pub fn compute_wing_aerodynamics(
        &self,
        body: &VoxelBody,
        medium: &dyn MediumSampler,
    ) -> AerodynamicResult {
        let mut result = AerodynamicResult::default();
        if body.mass <= 0.0 {
            return result;
        }

        let rot = body.rotation.normalize();
        let world_com = body.world_center_of_mass();
        let mut alpha_sum = 0.0_f64;
        let mut active_wing_count = 0usize;

        for wing in &self.wings {
            if wing.area_m2 <= 0.0 {
                continue;
            }
            let local_pos = voxel_center_dvec3(wing.local_voxel);
            let world_pos = body.local_to_world(local_pos);
            let sample = medium.sample_medium(world_pos);
            if sample.density_kg_m3 <= 0.0 {
                continue;
            }

            let v_rel = body.velocity_at_world_point(world_pos) - sample.velocity_m_s;
            let v_rel_local = rot.conjugate() * v_rel;
            let v_fwd = v_rel_local.dot(wing.chord_dir_local);
            let v_up = v_rel_local.dot(wing.lift_normal_local);
            let v_in_plane_sq = v_fwd.mul_add(v_fwd, v_up * v_up);
            if v_in_plane_sq <= 1e-18 {
                continue;
            }

            let alpha_rad = (-v_up).atan2(v_fwd);
            let dynamic_pressure_pa = 0.5 * sample.density_kg_m3 * v_in_plane_sq;
            let (c_l, is_stalled) = wing_lift_coefficient(alpha_rad, dynamic_pressure_pa, wing);
            if is_stalled {
                result.stalled_wing_count += 1;
            }
            alpha_sum += alpha_rad;
            active_wing_count += 1;

            let v_in_plane = v_in_plane_sq.sqrt();
            let v_plane_world =
                rot * (wing.chord_dir_local * v_fwd + wing.lift_normal_local * v_up);
            let v_dir = v_plane_world / v_in_plane;
            let world_lift_normal = rot * wing.lift_normal_local;
            let lift_dir =
                (world_lift_normal - v_dir * world_lift_normal.dot(v_dir)).normalize_or_zero();

            let f_lift = lift_dir * (dynamic_pressure_pa * c_l * wing.area_m2);
            let eff_alpha = alpha_rad - wing.zero_lift_aoa_rad;
            let stall_factor = smoothstep(
                wing.critical_aoa_rad,
                wing.critical_aoa_rad + 0.14,
                eff_alpha.abs(),
            );
            let sin_a = eff_alpha.sin();
            let c_d = (1.2 * sin_a * sin_a).mul_add(
                stall_factor,
                (wing.induced_drag_factor * c_l).mul_add(c_l, 0.02),
            );
            let f_drag = -v_dir * (dynamic_pressure_pa * c_d * wing.area_m2);

            let f_total = f_lift + f_drag;
            result.lift_force_world += f_lift;
            result.wing_drag_force_world += f_drag;
            result.wing_torque_world += (world_pos - world_com).cross(f_total);
        }

        if active_wing_count > 0 {
            #[allow(clippy::cast_precision_loss)]
            {
                result.mean_alpha_rad = alpha_sum / active_wing_count as f64;
            }
        }

        let (hull_drag, hull_torque) = if !body.is_mass_dirty()
            && let Some(surface) = self.surface_voxels_cache.as_deref()
        {
            compute_hull_drag_from_surface(body, surface, medium, self.drag_coefficient)
        } else {
            body.compute_drag_force_and_torque(medium, self.drag_coefficient)
        };
        result.hull_drag_force_world = hull_drag;
        result.hull_drag_torque_world = hull_torque;
        result
    }

    /// Evaluates thruster/RCS power allocation, sums individual `(r_i - com) × F_i` wrenches,
    /// and optionally consumes propellant mass from fuel tanks.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn compute_thruster_and_rcs_wrenches(
        &mut self,
        body: &VoxelBody,
        input: &FlightControlInput,
        gravity: &GravityField,
        medium: Option<&dyn MediumSampler>,
        dt_seconds: f64,
        consume_fuel: bool,
    ) -> ThrusterActuationReport {
        let mut report = ThrusterActuationReport::default();
        if self.thrusters.is_empty() || body.mass <= 0.0 || dt_seconds <= 0.0 {
            for t in &mut self.thrusters {
                t.current_power = 0.0;
            }
            return report;
        }

        let rot = body.rotation.normalize();
        let world_com = body.world_center_of_mass();
        let right_local = self.right_axis_local();
        let forward_local = self.forward_axis_local;
        let up_local = self.up_axis_local;

        // 1. Update toggle flags and throttle.
        if input.toggle_hover {
            self.hover_enabled = !self.hover_enabled;
        }
        if input.toggle_sas {
            self.sas_enabled = !self.sas_enabled;
            if !self.sas_enabled {
                self.sas_state.reset();
            }
        }
        if input.toggle_rcs {
            self.rcs_enabled = !self.rcs_enabled;
        }
        if input.toggle_gear {
            self.gear_deployed = !self.gear_deployed;
        }

        if let Some(override_throttle) = input.throttle_override {
            self.throttle = override_throttle.clamp(0.0, 1.0);
        } else if input.throttle_delta.abs() > 0.0 {
            self.throttle = input
                .throttle_delta
                .mul_add(dt_seconds, self.throttle)
                .clamp(0.0, 1.0);
        }
        let main_power_cmd = if input.boost { 1.0 } else { self.throttle };

        // 2. Desired local rotation command from pilot + SAS PID rate damping.
        let manual_rot_local = right_local * input.pitch.clamp(-1.0, 1.0)
            + up_local * input.yaw.clamp(-1.0, 1.0)
            + (-forward_local) * input.roll.clamp(-1.0, 1.0);
        let manual_rot_active = manual_rot_local.length_squared() > 1e-6;

        let sas_active = self.sas_enabled || input.kill_rotation;
        let omega_local = rot.conjugate() * body.angular_velocity;
        let sas_alpha_des = if sas_active {
            let target_omega = if manual_rot_active && !input.kill_rotation {
                // While pilot steers manually, SAS still damps uncommanded off-axis rotation.
                let steer_dir = manual_rot_local.normalize();
                steer_dir * omega_local.dot(steer_dir)
            } else {
                DVec3::ZERO
            };
            self.sas_state
                .update(target_omega, omega_local, self.sas_pid, dt_seconds)
        } else {
            self.sas_state.reset();
            DVec3::ZERO
        };

        // Compute maximum available RCS torque capacity along local axes for normalized scaling.
        let mut max_rcs_torque_pos = DVec3::ZERO;
        let mut max_rcs_torque_neg = DVec3::ZERO;
        if self.rcs_enabled {
            for thruster in &self.thrusters {
                if thruster.kind == ThrusterKind::Rcs && thruster.max_thrust_n > 0.0 {
                    let tau =
                        thruster.unit_torque_local(body.center_of_mass) * thruster.max_thrust_n;
                    max_rcs_torque_pos += tau.max(DVec3::ZERO);
                    max_rcs_torque_neg += (-tau).max(DVec3::ZERO);
                }
            }
        }

        let sas_torque_des = body.inertia_tensor * sas_alpha_des;
        let sas_cmd_local = DVec3::new(
            normalize_axis_torque(
                sas_torque_des.x,
                max_rcs_torque_pos.x,
                max_rcs_torque_neg.x,
                self.reaction_wheel_torque_nm,
            ),
            normalize_axis_torque(
                sas_torque_des.y,
                max_rcs_torque_pos.y,
                max_rcs_torque_neg.y,
                self.reaction_wheel_torque_nm,
            ),
            normalize_axis_torque(
                sas_torque_des.z,
                max_rcs_torque_pos.z,
                max_rcs_torque_neg.z,
                self.reaction_wheel_torque_nm,
            ),
        );

        let rot_cmd_local = if input.kill_rotation {
            sas_cmd_local
        } else {
            (manual_rot_local + sas_cmd_local).clamp(DVec3::splat(-1.0), DVec3::splat(1.0))
        };

        // 3. Desired local translation command (space strafe/surge/heave + retrograde braking).
        let mut trans_cmd_local = forward_local * input.surge.clamp(-1.0, 1.0)
            + right_local * input.strafe.clamp(-1.0, 1.0)
            + up_local * input.heave.clamp(-1.0, 1.0);

        if input.kill_relative_velocity {
            let ref_vel = input.reference_velocity_world.unwrap_or_else(|| {
                gravity
                    .dominant_source(world_com)
                    .map_or(DVec3::ZERO, |s| s.velocity)
            });
            let v_rel = body.velocity - ref_vel;
            let speed = v_rel.length();
            if speed > 1e-4 {
                // Smooth proportional gain saturating at 1.0 when speed >= 5 m/s.
                let gain = (speed / 5.0).clamp(0.0, 1.0);
                let brake_local = rot.conjugate() * (-v_rel / speed) * gain;
                trans_cmd_local =
                    (trans_cmd_local + brake_local).clamp(DVec3::splat(-1.0), DVec3::splat(1.0));
            }
        }

        // 4. VTOL hover assist power calculation against local radial gravity.
        let mut vtol_hover_power = 0.0_f64;
        if self.hover_enabled {
            let g_vec = gravity.acceleration_at(world_com);
            let g_mag = g_vec.length();
            if g_mag > 0.0 {
                let radial_up = -g_vec / g_mag;
                let max_upward_vtol_n: f64 = self
                    .thrusters
                    .iter()
                    .filter(|t| t.kind == ThrusterKind::Vtol)
                    .map(|t| {
                        let f_world = rot * t.thrust_direction_local;
                        (f_world.dot(radial_up) * t.max_thrust_n).max(0.0)
                    })
                    .sum();
                if max_upward_vtol_n > 0.0 {
                    let v_radial = body.velocity.dot(radial_up);
                    let target_v_radial = input.heave.clamp(-1.0, 1.0) * 10.0;
                    let required_up_n =
                        body.mass * 2.0_f64.mul_add(target_v_radial - v_radial, g_mag);
                    vtol_hover_power = (required_up_n / max_upward_vtol_n).clamp(0.0, 1.0);
                }
            }
        }

        // 5. Evaluate requested power and fuel burn for every thruster in Morton order.
        let mut requested_powers = Vec::with_capacity(self.thrusters.len());
        let mut requested_fuel_kg = 0.0_f64;

        for thruster in &self.thrusters {
            let power = match thruster.kind {
                ThrusterKind::Main => thruster
                    .script_power_override
                    .unwrap_or(main_power_cmd)
                    .clamp(0.0, 1.0),
                ThrusterKind::Vtol => {
                    if self.hover_enabled {
                        vtol_hover_power
                    } else {
                        thruster
                            .thrust_direction_local
                            .dot(trans_cmd_local)
                            .clamp(0.0, 1.0)
                    }
                }
                ThrusterKind::Rcs => {
                    if self.rcs_enabled {
                        let tau_u = thruster
                            .unit_torque_local(body.center_of_mass)
                            .normalize_or_zero();
                        let rot_p = tau_u.dot(rot_cmd_local).max(0.0);
                        let trans_p = thruster
                            .thrust_direction_local
                            .dot(trans_cmd_local)
                            .max(0.0);
                        (rot_p + trans_p).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                }
                ThrusterKind::Retro => thruster
                    .thrust_direction_local
                    .dot(trans_cmd_local)
                    .clamp(0.0, 1.0),
            };
            let force_mag = thruster.max_thrust_n * power;
            let dm = force_mag * dt_seconds / (thruster.specific_impulse_s * STANDARD_GRAVITY_M_S2);
            requested_fuel_kg += dm;
            requested_powers.push(power);
        }

        // Scale thrust uniformly if remaining propellant is smaller than requested burn.
        let available_fuel = self.total_fuel_kg();
        let fuel_scale = if !self.fuel_tanks.is_empty() && requested_fuel_kg > 0.0 {
            if available_fuel <= 0.0 {
                0.0
            } else if available_fuel < requested_fuel_kg {
                (available_fuel / requested_fuel_kg).clamp(0.0, 1.0)
            } else {
                1.0
            }
        } else {
            1.0
        };

        if consume_fuel && !self.fuel_tanks.is_empty() && requested_fuel_kg > 0.0 {
            let to_burn = (requested_fuel_kg * fuel_scale).min(available_fuel);
            report.fuel_consumed_kg = self.consume_fuel_proportionally(to_burn);
        }

        // 6. Sum exact forces and torques `(r_i - com) × F_i` relative to `body.center_of_mass`.
        let mut local_force_sum = DVec3::ZERO;
        let mut local_torque_sum = DVec3::ZERO;

        for (thruster, req_power) in self.thrusters.iter_mut().zip(requested_powers) {
            let eff_power = req_power * fuel_scale;
            thruster.current_power = eff_power;
            if eff_power <= 0.0 || thruster.max_thrust_n <= 0.0 {
                continue;
            }
            let f_mag = thruster.max_thrust_n * eff_power;
            let f_local = thruster.thrust_direction_local * f_mag;
            let r_local = thruster.local_position - body.center_of_mass;
            let tau_local = r_local.cross(f_local);

            local_force_sum += f_local;
            local_torque_sum += tau_local;
            report.total_thrust_n += f_mag;
        }

        // Optional reaction-wheel SAS assist (zero by default).
        if sas_active && self.reaction_wheel_torque_nm > 0.0 {
            let rw_torque = sas_torque_des.clamp(
                DVec3::splat(-self.reaction_wheel_torque_nm),
                DVec3::splat(self.reaction_wheel_torque_nm),
            );
            local_torque_sum += rw_torque;
        }

        // Optional aerodynamic control-surface authority proportional to dynamic pressure `q`.
        if self.aero_control_torque_per_q_nm_pa > 0.0
            && let Some(sampler) = medium
        {
            let sample = sampler.sample_medium(world_com);
            if sample.density_kg_m3 > 0.0 {
                let v_rel = body.velocity - sample.velocity_m_s;
                let q_pa = 0.5 * sample.density_kg_m3 * v_rel.length_squared();
                let aero_scale = q_pa * self.aero_control_torque_per_q_nm_pa;
                local_torque_sum += rot_cmd_local * aero_scale;
            }
        }

        report.force_world = rot * local_force_sum;
        report.torque_world = rot * local_torque_sum;
        report
    }

    /// Executes one complete flight simulation step:
    /// 1. Synchronizes dynamic propellant mass properties onto `body`,
    /// 2. Computes thruster + RCS wrenches and consumes propellant,
    /// 3. Computes wing-voxel aerodynamic lift/stall/drag + hull drag,
    /// 4. Integrates rigid-body dynamics in radial SOI gravity, and
    /// 5. Resynchronizes updated fuel mass properties onto `body`.
    ///
    /// # Errors
    ///
    /// Returns [`FlightError::BodyMismatch`] if `body.id != self.body_id`.
    pub fn step_flight(
        &mut self,
        body: &mut VoxelBody,
        materials: &MaterialRegistry,
        gravity: &GravityField,
        medium: Option<&dyn MediumSampler>,
        input: &FlightControlInput,
        dt_seconds: f64,
    ) -> Result<FlightStepReport, FlightError> {
        if body.id != self.body_id {
            return Err(FlightError::BodyMismatch {
                expected: self.body_id,
                actual: body.id,
            });
        }

        self.sync_mass_properties(body, materials)?;
        if body.mass <= 0.0 || dt_seconds <= 0.0 {
            return Ok(FlightStepReport {
                dt_seconds,
                fuel_remaining_kg: self.total_fuel_kg(),
                ..FlightStepReport::default()
            });
        }

        let world_com = body.world_center_of_mass();
        let medium_sample = medium.map_or(MediumSample::VACUUM, |m| m.sample_medium(world_com));
        let rho = medium_sample.density_kg_m3;
        let atmosphere_blend = (rho / DEFAULT_SEA_LEVEL_DENSITY_KG_M3).clamp(0.0, 1.0);
        let flight_regime = classify_flight_regime(rho);

        let thrust_report =
            self.compute_thruster_and_rcs_wrenches(body, input, gravity, medium, dt_seconds, true);

        let aero = if rho > 0.0
            && let Some(sampler) = medium
        {
            self.compute_wing_aerodynamics(body, sampler)
        } else {
            AerodynamicResult::default()
        };

        let (buoy_force, buoy_torque) = if rho > 0.0
            && let Some(sampler) = medium
        {
            if !body.is_mass_dirty()
                && let Some(occupied) = self.occupied_voxels_cache.as_deref()
            {
                compute_buoyancy_from_occupied(body, occupied, gravity, sampler)
            } else {
                body.compute_buoyancy_force_and_torque(gravity, sampler)
            }
        } else {
            (DVec3::ZERO, DVec3::ZERO)
        };

        // Clamp combined aerodynamic drag against relative flow velocity so large steps never reverse flow.
        let v_rel = body.velocity - medium_sample.velocity_m_s;
        let max_drag_n = v_rel.length() * body.mass / dt_seconds;
        let raw_total_drag = aero.wing_drag_force_world + aero.hull_drag_force_world;
        let total_aero_drag = if raw_total_drag.length() > max_drag_n {
            if max_drag_n > 0.0 {
                raw_total_drag.normalize() * max_drag_n
            } else {
                DVec3::ZERO
            }
        } else {
            raw_total_drag
        };

        let non_grav_force =
            thrust_report.force_world + aero.lift_force_world + total_aero_drag + buoy_force;
        let non_grav_torque = thrust_report.torque_world
            + aero.wing_torque_world
            + aero.hull_drag_torque_world
            + buoy_torque;

        let grav_force = gravity.acceleration_at(world_com) * body.mass;
        body.integrate_with_forces(dt_seconds, grav_force + non_grav_force, non_grav_torque);

        // Reflect burned propellant mass onto `body.mass`, `center_of_mass`, and `inertia_tensor`.
        if thrust_report.fuel_consumed_kg > 0.0 {
            self.sync_mass_properties(body, materials)?;
        }

        let non_gravitational_dv_m_s = if body.mass > 0.0 {
            (non_grav_force.length() / body.mass) * dt_seconds
        } else {
            0.0
        };

        Ok(FlightStepReport {
            dt_seconds,
            flight_regime,
            atmosphere_density_kg_m3: rho,
            atmosphere_blend,
            total_thrust_n: thrust_report.total_thrust_n,
            thruster_force_world: thrust_report.force_world,
            thruster_torque_world: thrust_report.torque_world,
            aero_lift_world: aero.lift_force_world,
            aero_drag_world: total_aero_drag,
            aero_torque_world: aero.wing_torque_world + aero.hull_drag_torque_world,
            fuel_consumed_kg: thrust_report.fuel_consumed_kg,
            fuel_remaining_kg: self.total_fuel_kg(),
            non_gravitational_dv_m_s,
            stalled_wing_count: aero.stalled_wing_count,
        })
    }

    fn consume_fuel_proportionally(&mut self, requested_kg: f64) -> f64 {
        if requested_kg <= 0.0 || self.fuel_tanks.is_empty() {
            return 0.0;
        }
        let total = self.total_fuel_kg();
        if total <= 0.0 {
            return 0.0;
        }
        let target_burn = requested_kg.min(total);
        let fraction = (target_burn / total).clamp(0.0, 1.0);
        let mut burned = 0.0_f64;

        for tank in &mut self.fuel_tanks {
            if tank.propellant_kg <= 0.0 {
                continue;
            }
            let delta = (tank.propellant_kg * fraction).min(tank.propellant_kg);
            tank.propellant_kg -= delta;
            if tank.propellant_kg < 1e-12 {
                burned += tank.propellant_kg;
                tank.propellant_kg = 0.0;
            }
            burned += delta;
        }
        burned
    }
}

/// Classifies local flight regime from atmospheric density (`kg/m³`).
#[must_use]
pub fn classify_flight_regime(density_kg_m3: f64) -> FlightRegime {
    if density_kg_m3 >= 0.05 {
        FlightRegime::Atmospheric
    } else if density_kg_m3 > 1e-5 {
        FlightRegime::Transition
    } else {
        FlightRegime::Space
    }
}

/// Builds a smooth Hermite step in `[0, 1]` over `[edge0, edge1]`.
#[inline]
#[must_use]
pub fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * 2.0_f64.mul_add(-t, 3.0)
}

/// Computes an orthonormal `(right, forward, up)` basis from `(forward, up)`.
fn orthonormal_basis(forward: DVec3, up: DVec3) -> Result<(DVec3, DVec3, DVec3), FlightError> {
    let f = forward.normalize_or_zero();
    if f.length_squared() < 0.5 {
        return Err(FlightError::InvalidBasis);
    }
    let u_proj = up - f * up.dot(f);
    let u = u_proj.normalize_or_zero();
    if u.length_squared() < 0.5 {
        return Err(FlightError::InvalidBasis);
    }
    let r = f.cross(u).normalize();
    Ok((r, f, u))
}

/// Constructs a unit quaternion rotating canonical `(-Z forward, +Y up, +X right)` into
/// `(forward, up, forward × up)`.
#[must_use]
pub fn orientation_from_forward_up(forward: DVec3, up: DVec3) -> DQuat {
    let Ok((r, f, u)) = orthonormal_basis(forward, up) else {
        return DQuat::IDENTITY;
    };
    let basis = DMat3::from_cols(r, u, -f);
    DQuat::from_mat3(&basis).normalize()
}

/// Wraps an angle in radians into `[0, 2π)`.
#[inline]
#[must_use]
pub fn wrap_angle_tau(angle_rad: f64) -> f64 {
    angle_rad.rem_euclid(TAU)
}

/// Clamps pitch angle to `[-π/2, π/2]`.
#[inline]
#[must_use]
pub const fn clamp_pitch(pitch_rad: f64) -> f64 {
    pitch_rad.clamp(-FRAC_PI_2, FRAC_PI_2)
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn voxel_center_dvec3(wp: WorldPos) -> DVec3 {
    DVec3::new(wp.x as f64 + 0.5, wp.y as f64 + 0.5, wp.z as f64 + 0.5)
}

#[inline]
fn normalize_axis_torque(
    desired_torque_nm: f64,
    max_pos_nm: f64,
    max_neg_nm: f64,
    reaction_wheel_nm: f64,
) -> f64 {
    if desired_torque_nm > 0.0 {
        let cap = (max_pos_nm + reaction_wheel_nm).max(1e-9);
        (desired_torque_nm / cap).clamp(0.0, 1.0)
    } else if desired_torque_nm < 0.0 {
        let cap = (max_neg_nm + reaction_wheel_nm).max(1e-9);
        (desired_torque_nm / cap).clamp(-1.0, 0.0)
    } else {
        0.0
    }
}

fn compute_hull_drag_from_surface(
    body: &VoxelBody,
    surface: &[SurfaceVoxel],
    medium: &dyn MediumSampler,
    drag_coefficient: f64,
) -> (DVec3, DVec3) {
    if body.mass <= 0.0 || drag_coefficient <= 0.0 || surface.is_empty() {
        return (DVec3::ZERO, DVec3::ZERO);
    }
    let world_com = body.world_center_of_mass();
    let rot = body.rotation.normalize();
    let mut total_force = DVec3::ZERO;
    let mut total_torque = DVec3::ZERO;

    for sv in surface {
        let voxel_center = voxel_center_dvec3(sv.local_pos);
        for (bit, &local_normal) in FACE_NORMALS.iter().enumerate() {
            if (sv.exposed_faces & (1u8 << bit)) == 0 {
                continue;
            }
            let face_local = voxel_center + local_normal * 0.5;
            let sample_local = voxel_center + local_normal;
            let face_world = body.local_to_world(face_local);
            let sample_world = body.local_to_world(sample_local);

            let sample = medium.sample_medium(sample_world);
            if sample.density_kg_m3 <= 0.0 {
                continue;
            }

            let v_rel = body.velocity_at_world_point(face_world) - sample.velocity_m_s;
            let speed_sq = v_rel.length_squared();
            if speed_sq <= 1e-24 {
                continue;
            }
            let speed = speed_sq.sqrt();
            let world_normal = rot * local_normal;
            let cos_theta = world_normal.dot(v_rel / speed);
            if cos_theta <= 0.0 {
                continue;
            }

            let f_face =
                -v_rel * (0.5 * sample.density_kg_m3 * drag_coefficient * cos_theta * speed);
            total_force += f_face;
            total_torque += (face_world - world_com).cross(f_face);
        }
    }

    (total_force, total_torque)
}

fn compute_buoyancy_from_occupied(
    body: &VoxelBody,
    occupied: &[WorldPos],
    gravity: &GravityField,
    medium: &dyn MediumSampler,
) -> (DVec3, DVec3) {
    if body.mass <= 0.0 || occupied.is_empty() {
        return (DVec3::ZERO, DVec3::ZERO);
    }
    let world_com = body.world_center_of_mass();
    let mut total_force = DVec3::ZERO;
    let mut total_torque = DVec3::ZERO;

    for &local_wp in occupied {
        let world_pos = body.local_to_world(voxel_center_dvec3(local_wp));
        let sample = medium.sample_medium(world_pos);
        if sample.density_kg_m3 <= 0.0 {
            continue;
        }
        let g_vec = gravity.acceleration_at(world_pos);
        let g_mag = g_vec.length();
        if g_mag <= 0.0 {
            continue;
        }
        let radial_up = -g_vec / g_mag;
        let f_i = radial_up * (sample.density_kg_m3 * g_mag * VOXEL_VOLUME_M3);
        total_force += f_i;
        total_torque += (world_pos - world_com).cross(f_i);
    }

    (total_force, total_torque)
}

/// Functional role of a placed voxel block during world-to-ship assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShipBlockRole {
    /// Pilot [`ControlSeat`] voxel serving as boarding and assembly origin.
    ControlSeat,
    /// Propulsion [`ThrusterBlock`] engine voxel.
    Thruster,
    /// Propellant [`FuelTank`] voxel.
    FuelTank,
    /// Aerodynamic lifting [`WingVoxel`] block.
    Wing,
    /// Structural hull voxel (non-terrain man-made building material).
    Hull,
}

/// Classifies a voxel [`MaterialId`] into a ship component role, or `None` for air,
/// fluids, and natural planetary terrain that must terminate flood-fill traversal.
pub trait ShipBlockClassifier {
    /// Returns the functional [`ShipBlockRole`] for `material`, or `None` if non-ship.
    fn classify(&self, material: MaterialId) -> Option<ShipBlockRole>;
}

/// Material-ID configuration mapping placed world voxels to ship component roles.
///
/// Asset material IDs are supplied by callers (e.g. from `assets/materials.toml`)
/// rather than hardcoded in `cosmos-physics`, keeping physics decoupled from content IDs.
#[derive(Debug, Clone, PartialEq)]
pub struct ShipMaterialConfig {
    /// Material IDs recognized as pilot [`ControlSeat`] blocks.
    pub control_seat_materials: Vec<MaterialId>,
    /// Material IDs recognized as main propulsion [`ThrusterBlock`]s.
    pub thruster_materials: Vec<MaterialId>,
    /// Material IDs recognized as [`FuelTank`] blocks.
    pub fuel_tank_materials: Vec<MaterialId>,
    /// Material IDs recognized as aerodynamic [`WingVoxel`] blocks.
    pub wing_materials: Vec<MaterialId>,
    /// Material IDs recognized as structural hull blocks (never natural terrain).
    pub hull_materials: Vec<MaterialId>,
    /// Maximum connected voxel count allowed in a single assembled ship.
    pub max_voxels: usize,
    /// Propellant storage capacity per fuel tank voxel in kilograms (`kg`).
    pub fuel_capacity_per_tank_kg: f64,
    /// Initial propellant fill fraction in `[0.0, 1.0]` on assembly.
    pub initial_fuel_fraction: f64,
    /// Specific impulse `I_sp` of assembled main thrusters in seconds (`s`).
    pub thruster_isp_s: f64,
    /// Minimum target surface thrust-to-weight ratio (at 1g) for assembled fueled ships.
    pub min_surface_twr: f64,
    /// Minimum thrust per main thruster voxel in newtons (`N`).
    pub base_thrust_per_thruster_n: f64,
    /// Effective aerodynamic lifting area per wing voxel in square metres (`m²`).
    pub wing_area_per_voxel_m2: f64,
    /// Whether to equip balanced symmetric RCS nozzles around the hull for 6-DoF control.
    pub auto_equip_rcs: bool,
}

impl ShipMaterialConfig {
    /// Creates a configuration from single material IDs for each ship role.
    ///
    /// Pass `0` for any optional role (such as `wing`) to leave that role empty.
    #[must_use]
    pub fn new(
        control_seat: MaterialId,
        thruster: MaterialId,
        fuel_tank: MaterialId,
        wing: MaterialId,
        hull: MaterialId,
    ) -> Self {
        let non_zero = |id: MaterialId| if id == 0 { Vec::new() } else { vec![id] };
        Self {
            control_seat_materials: non_zero(control_seat),
            thruster_materials: non_zero(thruster),
            fuel_tank_materials: non_zero(fuel_tank),
            wing_materials: non_zero(wing),
            hull_materials: non_zero(hull),
            max_voxels: DEFAULT_MAX_SHIP_VOXELS,
            fuel_capacity_per_tank_kg: DEFAULT_FUEL_CAPACITY_PER_TANK_KG,
            initial_fuel_fraction: 1.0,
            thruster_isp_s: DEFAULT_ASSEMBLED_THRUSTER_ISP_S,
            min_surface_twr: DEFAULT_ASSEMBLED_MIN_TWR,
            base_thrust_per_thruster_n: DEFAULT_ASSEMBLED_BASE_THRUST_N,
            wing_area_per_voxel_m2: DEFAULT_ASSEMBLED_WING_AREA_M2,
            auto_equip_rcs: true,
        }
    }

    /// Appends additional structural hull material IDs (ignoring `0`).
    #[must_use]
    pub fn with_hull_materials(mut self, extra: impl IntoIterator<Item = MaterialId>) -> Self {
        for id in extra {
            if id != 0 && !self.hull_materials.contains(&id) {
                self.hull_materials.push(id);
            }
        }
        self
    }

    /// Appends additional thruster material IDs (ignoring `0`).
    #[must_use]
    pub fn with_thruster_materials(mut self, extra: impl IntoIterator<Item = MaterialId>) -> Self {
        for id in extra {
            if id != 0 && !self.thruster_materials.contains(&id) {
                self.thruster_materials.push(id);
            }
        }
        self
    }

    /// Appends additional fuel tank material IDs (ignoring `0`).
    #[must_use]
    pub fn with_fuel_tank_materials(mut self, extra: impl IntoIterator<Item = MaterialId>) -> Self {
        for id in extra {
            if id != 0 && !self.fuel_tank_materials.contains(&id) {
                self.fuel_tank_materials.push(id);
            }
        }
        self
    }

    /// Appends additional wing material IDs (ignoring `0`).
    #[must_use]
    pub fn with_wing_materials(mut self, extra: impl IntoIterator<Item = MaterialId>) -> Self {
        for id in extra {
            if id != 0 && !self.wing_materials.contains(&id) {
                self.wing_materials.push(id);
            }
        }
        self
    }

    /// Sets the maximum connected voxel count allowed during assembly.
    #[must_use]
    pub const fn with_max_voxels(mut self, max_voxels: usize) -> Self {
        self.max_voxels = max_voxels;
        self
    }

    /// Sets the propellant capacity per fuel tank voxel in kilograms (`kg`).
    #[must_use]
    pub const fn with_fuel_capacity_per_tank_kg(mut self, capacity_kg: f64) -> Self {
        self.fuel_capacity_per_tank_kg = capacity_kg.max(0.0);
        self
    }

    /// Sets the initial fuel fill fraction in `[0.0, 1.0]` when assembling fuel tanks.
    #[must_use]
    pub const fn with_initial_fuel_fraction(mut self, fraction: f64) -> Self {
        self.initial_fuel_fraction = fraction.clamp(0.0, 1.0);
        self
    }

    /// Sets the minimum surface thrust-to-weight ratio guaranteed at 1g.
    #[must_use]
    pub const fn with_min_surface_twr(mut self, min_twr: f64) -> Self {
        self.min_surface_twr = min_twr.max(0.0);
        self
    }
}

impl ShipBlockClassifier for ShipMaterialConfig {
    fn classify(&self, material: MaterialId) -> Option<ShipBlockRole> {
        if material == 0 {
            return None;
        }
        if self.control_seat_materials.contains(&material) {
            Some(ShipBlockRole::ControlSeat)
        } else if self.thruster_materials.contains(&material) {
            Some(ShipBlockRole::Thruster)
        } else if self.fuel_tank_materials.contains(&material) {
            Some(ShipBlockRole::FuelTank)
        } else if self.wing_materials.contains(&material) {
            Some(ShipBlockRole::Wing)
        } else if self.hull_materials.contains(&material) {
            Some(ShipBlockRole::Hull)
        } else {
            None
        }
    }
}

/// Collects the 6-connected ship voxel component rooted at `seat_world_pos` using a bounded
/// deterministic breadth-first search.
///
/// Stops immediately at any voxel whose material is classified as `None` (air, fluids, or
/// natural planetary terrain such as stone, dirt, grass, sand, or wood) so assembly can never
/// detach planetary terrain.
///
/// # Errors
///
/// Returns [`FlightError::NoControlSeat`] if `seat_world_pos` does not contain a control seat,
/// or [`FlightError::ShipTooLarge`] if the connected ship exceeds `max_voxels`.
pub fn collect_connected_ship_voxels<F>(
    seat_world_pos: WorldPos,
    max_voxels: usize,
    classifier: &dyn ShipBlockClassifier,
    mut get_material: F,
) -> Result<Vec<(WorldPos, MaterialId)>, FlightError>
where
    F: FnMut(WorldPos) -> Option<MaterialId>,
{
    let Some(seat_mat) = get_material(seat_world_pos) else {
        return Err(FlightError::NoControlSeat(seat_world_pos));
    };
    if classifier.classify(seat_mat) != Some(ShipBlockRole::ControlSeat) {
        return Err(FlightError::NoControlSeat(seat_world_pos));
    }

    let limit = max_voxels.max(1);
    let mut visited = FxHashSet::default();
    let mut queue = VecDeque::new();
    let mut collected = Vec::new();

    visited.insert(seat_world_pos);
    queue.push_back((seat_world_pos, seat_mat));

    while let Some((wp, mat)) = queue.pop_front() {
        if collected.len() >= limit {
            return Err(FlightError::ShipTooLarge { max_voxels: limit });
        }
        collected.push((wp, mat));

        for &(dx, dy, dz) in &FACE_OFFSETS {
            let next = WorldPos {
                x: wp.x + dx,
                y: wp.y + dy,
                z: wp.z + dz,
            };
            if !visited.insert(next) {
                continue;
            }
            if let Some(next_mat) = get_material(next)
                && classifier.classify(next_mat).is_some()
            {
                queue.push_back((next, next_mat));
            }
        }
    }

    collected.sort_by_key(|(wp, _)| world_morton_key(*wp));
    Ok(collected)
}

/// Assembles a live [`VoxelBody`] and [`ShipAssembly`] from a set of placed world voxels
/// rooted at `seat_world_pos`.
///
/// Runs a bounded connected-component BFS from `seat_world_pos` using `config` so only
/// connected ship materials are included (ignoring natural terrain and disconnected voxels),
/// auto-detects control seats, fuel tanks, wings, and main thrusters, orients thrust along
/// the natural thruster-to-seat axis (e.g. `+Y` for vertical rockets, `-Z` for spaceplanes),
/// and scales main thrust to reliably exceed `config.min_surface_twr` (default `2.5 > 2.0`)
/// on Terra when fueled.
///
/// # Errors
///
/// Returns [`FlightError`] if `seat_world_pos` is not a control seat, the connected ship
/// exceeds `config.max_voxels`, or no voxels are present.
#[allow(clippy::cast_precision_loss)]
pub fn assemble_ship_from_voxels(
    seat_world_pos: WorldPos,
    voxels: &[(WorldPos, MaterialId)],
    config: &ShipMaterialConfig,
    materials: &MaterialRegistry,
    body_id: u64,
) -> Result<(VoxelBody, ShipAssembly), FlightError> {
    let mut grid: FxHashMap<WorldPos, MaterialId> = FxHashMap::default();
    for &(wp, mat) in voxels {
        if mat != 0 {
            grid.insert(wp, mat);
        }
    }

    let connected =
        collect_connected_ship_voxels(seat_world_pos, config.max_voxels, config, |wp| {
            grid.get(&wp).copied()
        })?;
    if connected.is_empty() {
        return Err(FlightError::EmptyShip);
    }

    let mut body = VoxelBody::new(body_id);
    body.position = DVec3::new(
        seat_world_pos.x as f64,
        seat_world_pos.y as f64,
        seat_world_pos.z as f64,
    );
    body.rotation = DQuat::IDENTITY;

    let mut seat_locals = Vec::new();
    let mut thruster_locals = Vec::new();
    let mut tank_locals = Vec::new();
    let mut wing_locals = Vec::new();
    let mut centroid_sum = DVec3::ZERO;

    for &(world_wp, mat) in &connected {
        let local_wp = WorldPos {
            x: world_wp.x - seat_world_pos.x,
            y: world_wp.y - seat_world_pos.y,
            z: world_wp.z - seat_world_pos.z,
        };
        body.set_voxel_material(local_wp, mat);
        centroid_sum += voxel_center_dvec3(local_wp);

        match config.classify(mat) {
            Some(ShipBlockRole::ControlSeat) => seat_locals.push(local_wp),
            Some(ShipBlockRole::Thruster) => thruster_locals.push(local_wp),
            Some(ShipBlockRole::FuelTank) => tank_locals.push(local_wp),
            Some(ShipBlockRole::Wing) => wing_locals.push(local_wp),
            Some(ShipBlockRole::Hull) | None => {}
        }
    }

    let centroid = centroid_sum / connected.len() as f64;
    let (forward_local, up_local) = infer_ship_axes(&thruster_locals, centroid);

    let mut ship = ShipAssembly::with_axes(body_id, forward_local, up_local)?;
    for local_wp in seat_locals {
        ship.add_seat(ControlSeat::new(local_wp, forward_local, up_local)?);
    }

    let initial_fuel = config.fuel_capacity_per_tank_kg * config.initial_fuel_fraction;
    for local_wp in tank_locals {
        ship.add_fuel_tank(FuelTank::new(
            local_wp,
            config.fuel_capacity_per_tank_kg,
            initial_fuel,
        ));
    }

    for local_wp in wing_locals {
        ship.add_wing(WingVoxel::new(
            local_wp,
            forward_local,
            up_local,
            config.wing_area_per_voxel_m2,
        )?);
    }

    // Synchronize wet mass (dry hull + initial propellant) to scale thruster authority for 1g liftoff.
    let wet_props = ship.sync_mass_properties(&mut body, materials)?;
    let wet_weight_n = wet_props.mass * STANDARD_GRAVITY_M_S2;

    if !thruster_locals.is_empty() {
        let count = thruster_locals.len() as f64;
        let required_per_thruster = (wet_weight_n * config.min_surface_twr) / count;
        let thrust_n = config.base_thrust_per_thruster_n.max(required_per_thruster);
        for local_wp in thruster_locals {
            ship.add_thruster(ThrusterBlock::new(
                local_wp,
                forward_local,
                thrust_n,
                config.thruster_isp_s,
                ThrusterKind::Main,
            )?);
        }
    }

    if config.auto_equip_rcs {
        equip_balanced_rcs_and_reaction_wheel(&mut ship, &body);
    }

    ship.sync_mass_properties(&mut body, materials)?;
    Ok((body, ship))
}

/// Assembles a live [`VoxelBody`] and [`ShipAssembly`] directly from a [`VoxelWorld`],
/// returning `(body, ship, detached_world_voxels)` so the caller can clear those voxels
/// from the static world upon liftoff.
///
/// # Errors
///
/// Returns [`FlightError`] if `seat_world_pos` is not a control seat or the connected ship
/// exceeds `config.max_voxels`.
pub fn assemble_ship_from_world(
    world: &VoxelWorld,
    seat_world_pos: WorldPos,
    config: &ShipMaterialConfig,
    materials: &MaterialRegistry,
    body_id: u64,
) -> Result<(VoxelBody, ShipAssembly, Vec<WorldPos>), FlightError> {
    let connected =
        collect_connected_ship_voxels(seat_world_pos, config.max_voxels, config, |wp| {
            let mat = world.get_voxel(wp).material;
            (mat != 0).then_some(mat)
        })?;
    let source_positions = connected.iter().map(|&(wp, _)| wp).collect();
    let (body, ship) =
        assemble_ship_from_voxels(seat_world_pos, &connected, config, materials, body_id)?;
    Ok((body, ship, source_positions))
}

/// Velocity and ground-support thresholds required before re-anchoring a landed ship
/// back into the static [`VoxelWorld`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchorCriteria {
    /// Maximum allowed linear speed in `m/s` (default `2.0 m/s`).
    pub max_linear_speed_m_s: f64,
    /// Maximum allowed angular speed in `rad/s` (default `0.35 rad/s`).
    pub max_angular_speed_rad_s: f64,
    /// When `true`, at least one snapped ship voxel must be 6-adjacent to solid world terrain.
    pub require_adjacent_support: bool,
}

impl Default for AnchorCriteria {
    fn default() -> Self {
        Self {
            max_linear_speed_m_s: 2.0,
            max_angular_speed_rad_s: 0.35,
            require_adjacent_support: true,
        }
    }
}

/// Projects all occupied voxels of `body` into snapped integer world voxel coordinates
/// in deterministic Morton order.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn disassemble_ship_to_world_voxels(body: &VoxelBody) -> Vec<(WorldPos, MaterialId)> {
    let mut occupied = FxHashMap::default();
    for local_wp in body.occupied_voxels_morton() {
        let mat = body.get_voxel_material(local_wp);
        if mat == 0 {
            continue;
        }
        let world_center = body.local_to_world(voxel_center_dvec3(local_wp));
        let snapped = WorldPos {
            x: world_center.x.floor() as i64,
            y: world_center.y.floor() as i64,
            z: world_center.z.floor() as i64,
        };
        occupied.entry(snapped).or_insert(mat);
    }
    let mut result: Vec<(WorldPos, MaterialId)> = occupied.into_iter().collect();
    result.sort_by_key(|(wp, _)| world_morton_key(*wp));
    result
}

/// Checks whether a landed [`VoxelBody`] satisfies speed, non-overlap, and optional
/// ground-support criteria to be re-anchored into `world`.
#[must_use]
pub fn can_anchor_to_world(body: &VoxelBody, world: &VoxelWorld, criteria: AnchorCriteria) -> bool {
    if body.velocity.length() > criteria.max_linear_speed_m_s
        || body.angular_velocity.length() > criteria.max_angular_speed_rad_s
    {
        return false;
    }
    let snapped = disassemble_ship_to_world_voxels(body);
    if snapped.is_empty() {
        return false;
    }
    let mut has_support = !criteria.require_adjacent_support;
    for &(wp, _) in &snapped {
        if world.get_voxel(wp).material != 0 {
            return false;
        }
        if !has_support {
            for &(dx, dy, dz) in &FACE_OFFSETS {
                let neighbor = WorldPos {
                    x: wp.x + dx,
                    y: wp.y + dy,
                    z: wp.z + dz,
                };
                if world.get_voxel(neighbor).material != 0 {
                    has_support = true;
                    break;
                }
            }
        }
    }
    has_support
}

/// Re-anchors a landed [`VoxelBody`] back into static [`VoxelWorld`] voxels when it
/// satisfies `criteria`, returning the placed `(WorldPos, MaterialId)` pairs.
///
/// # Errors
///
/// Returns [`FlightError::NotAnchorable`] if `can_anchor_to_world` evaluates to `false`.
pub fn anchor_ship_to_world(
    body: &VoxelBody,
    world: &mut VoxelWorld,
    criteria: AnchorCriteria,
) -> Result<Vec<(WorldPos, MaterialId)>, FlightError> {
    if !can_anchor_to_world(body, world, criteria) {
        return Err(FlightError::NotAnchorable);
    }
    let placed = disassemble_ship_to_world_voxels(body);
    for &(wp, mat) in &placed {
        world.set_voxel(wp, Voxel::solid(mat));
    }
    Ok(placed)
}

/// Infers canonical `(forward, up)` ship-local axes from thruster positions relative to the
/// seat/hull centroid, snapping to the dominant cardinal axis so vertical rockets thrust
/// straight up (`+Y`) and horizontal craft thrust along their nose axis (e.g. `-Z`).
#[allow(clippy::cast_precision_loss)]
fn infer_ship_axes(thruster_locals: &[WorldPos], centroid: DVec3) -> (DVec3, DVec3) {
    let forward = if thruster_locals.is_empty() {
        DVec3::Y
    } else {
        let mean_thruster = thruster_locals
            .iter()
            .fold(DVec3::ZERO, |acc, &wp| acc + voxel_center_dvec3(wp))
            / thruster_locals.len() as f64;
        // Seat sits at local `(0, 0, 0)` -> center `(0.5, 0.5, 0.5)`.
        let seat_center = DVec3::splat(0.5);
        let delta = seat_center - mean_thruster;
        let dir = if delta.length_squared() > 0.0625 {
            delta
        } else {
            centroid - mean_thruster
        };
        if dir.length_squared() <= 0.0625 {
            DVec3::Y
        } else {
            snap_to_cardinal_axis(dir)
        }
    };

    let up = if forward.y.abs() < 0.9 {
        DVec3::Y
    } else {
        DVec3::Z
    };
    (forward, up)
}

fn snap_to_cardinal_axis(v: DVec3) -> DVec3 {
    let ax = v.x.abs();
    let ay = v.y.abs();
    let az = v.z.abs();
    if ay >= ax && ay >= az {
        if v.y >= 0.0 { DVec3::Y } else { DVec3::NEG_Y }
    } else if az >= ax {
        if v.z >= 0.0 { DVec3::Z } else { DVec3::NEG_Z }
    } else if v.x >= 0.0 {
        DVec3::X
    } else {
        DVec3::NEG_X
    }
}

/// Equips balanced symmetric RCS thrusters and proportional SAS reaction-wheel torque
/// around `body.center_of_mass` so any assembled voxel ship has crisp 6-DoF attitude and
/// translation authority in atmosphere and deep space.
fn equip_balanced_rcs_and_reaction_wheel(ship: &mut ShipAssembly, body: &VoxelBody) {
    let mass = body.mass.max(100.0);
    // Scale RCS nozzles to yield ~1.0 rad/s² attitude authority without excessive propellant burn.
    let rcs_thrust_n = (mass * 0.25).max(1_500.0);
    let isp = 400.0;
    let forward = ship.forward_axis_local;
    let up = ship.up_axis_local;
    let right = ship.right_axis_local();

    let (min_b, max_b) = body
        .local_bounds()
        .unwrap_or((DVec3::splat(-1.0), DVec3::splat(1.0)));
    let span = (max_b - min_b).max(DVec3::splat(2.0));
    let arm_fwd = (span.dot(forward.abs()) * 0.5).max(1.5);
    let arm_right = (span.dot(right.abs()) * 0.5).max(1.5);
    let com = body.center_of_mass;

    let mut push_rcs = |local_pos: DVec3, dir: DVec3| {
        #[allow(clippy::cast_possible_truncation)]
        let wp = WorldPos {
            x: local_pos.x.floor() as i64,
            y: local_pos.y.floor() as i64,
            z: local_pos.z.floor() as i64,
        };
        if let Ok(mut block) = ThrusterBlock::new(wp, dir, rcs_thrust_n, isp, ThrusterKind::Rcs) {
            block.local_position = local_pos;
            ship.thrusters.push(block);
        }
    };

    // Nose and tail quads for pitch, yaw, and heave/strafe translation.
    let nose = com + forward * arm_fwd;
    let tail = com - forward * arm_fwd;
    for dir in [up, -up, right, -right] {
        push_rcs(nose, dir);
        push_rcs(tail, dir);
    }
    // Port and starboard quads for roll and forward/retrograde translation.
    let port = com - right * arm_right;
    let stbd = com + right * arm_right;
    for dir in [up, -up, forward, -forward] {
        push_rcs(port, dir);
        push_rcs(stbd, dir);
    }

    ship.thrusters
        .sort_by_key(|t| world_morton_key(t.local_voxel));

    // Proportional SAS reaction-wheel torque for smooth pitch/yaw/roll stabilization.
    let max_inertia = body
        .inertia_tensor
        .x_axis
        .x
        .max(body.inertia_tensor.y_axis.y)
        .max(body.inertia_tensor.z_axis.z)
        .max(100.0);
    ship.reaction_wheel_torque_nm = max_inertia * 2.0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gravity::GravitySource;
    use crate::pilot_hud::PilotHudViewModel;

    fn load_materials() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!("../../assets/materials.toml"))
            .expect("load assets/materials.toml")
    }

    fn test_ship_config() -> ShipMaterialConfig {
        // Use existing non-terrain metal/alloy material IDs from assets/materials.toml
        // (4=iron, 8=copper, 9=aluminum, 10=steel, 12=titanium) without touching natural
        // terrain (2=stone, 3=dirt, 5=water, 6=grass, 7=sand).
        ShipMaterialConfig::new(12, 8, 9, 10, 4)
            .with_fuel_capacity_per_tank_kg(12_000.0)
            .with_min_surface_twr(2.5)
    }

    #[test]
    fn world_voxel_assembly_stops_at_natural_terrain_and_guarantees_terra_twr() {
        let materials = load_materials();
        let config = test_ship_config();
        let mut world = VoxelWorld::new();

        // Natural Terra ground pad at y = 5000 (stone=2, dirt=3, grass=6).
        for x in -4..=4 {
            for z in -4..=4 {
                world.set_voxel(WorldPos { x, y: 4999, z }, Voxel::solid(2));
                world.set_voxel(WorldPos { x, y: 5000, z }, Voxel::solid(6));
            }
        }

        // Build a small vertical rocket resting directly on the grass pad:
        // thruster (8) at y=5001, fuel tank (9) at y=5002, hull (4) + wings (10) at y=5002, seat (12) at y=5003.
        let thruster_wp = WorldPos {
            x: 0,
            y: 5001,
            z: 0,
        };
        let tank_wp = WorldPos {
            x: 0,
            y: 5002,
            z: 0,
        };
        let wing_l = WorldPos {
            x: -1,
            y: 5002,
            z: 0,
        };
        let wing_r = WorldPos {
            x: 1,
            y: 5002,
            z: 0,
        };
        let seat_wp = WorldPos {
            x: 0,
            y: 5003,
            z: 0,
        };
        world.set_voxel(thruster_wp, Voxel::solid(8));
        world.set_voxel(tank_wp, Voxel::solid(9));
        world.set_voxel(wing_l, Voxel::solid(10));
        world.set_voxel(wing_r, Voxel::solid(10));
        world.set_voxel(seat_wp, Voxel::solid(12));

        let (body, ship, detached) =
            assemble_ship_from_world(&world, seat_wp, &config, &materials, 101)
                .expect("assemble ship from world");

        assert_eq!(
            detached.len(),
            5,
            "BFS must detach only the 5 ship voxels and stop at natural terrain"
        );
        assert_eq!(ship.seats.len(), 1);
        assert_eq!(ship.fuel_tanks.len(), 1);
        assert_eq!(ship.wings.len(), 2);
        let main_thrusters: Vec<&ThrusterBlock> = ship
            .thrusters
            .iter()
            .filter(|t| t.kind == ThrusterKind::Main)
            .collect();
        assert_eq!(main_thrusters.len(), 1);
        assert!(
            (ship.forward_axis_local - DVec3::Y).length() < 1e-6,
            "vertical rocket must auto-orient thrust upward (+Y), got {:?}",
            ship.forward_axis_local
        );

        let total_main_thrust_n: f64 = main_thrusters.iter().map(|t| t.max_thrust_n).sum();
        let terra_weight_n = body.mass * STANDARD_GRAVITY_M_S2;
        let twr = total_main_thrust_n / terra_weight_n;
        assert!(
            twr >= 2.0,
            "assembled fueled rocket must achieve TWR > 2.0 on Terra, got {twr:.2}"
        );

        // Exceeding max_voxels must fail cleanly with ShipTooLarge.
        let tiny_cfg = config.with_max_voxels(3);
        let err = assemble_ship_from_world(&world, seat_wp, &tiny_cfg, &materials, 102)
            .expect_err("ship exceeding max_voxels must fail");
        assert_eq!(err, FlightError::ShipTooLarge { max_voxels: 3 });

        // Clear the detached voxels and verify landing re-anchor roundtrip.
        for wp in &detached {
            world.set_voxel(*wp, Voxel::VACUUM);
        }
        assert!(
            can_anchor_to_world(&body, &world, AnchorCriteria::default()),
            "stationary ship resting directly on terrain pad must be anchorable"
        );

        // Moving too fast must block anchoring.
        let mut fast_body = body.clone();
        fast_body.velocity = DVec3::new(0.0, -5.0, 0.0);
        assert!(!can_anchor_to_world(
            &fast_body,
            &world,
            AnchorCriteria::default()
        ));

        // Anchoring writes all 5 voxels back into the world cleanly.
        let reanchored = anchor_ship_to_world(&body, &mut world, AnchorCriteria::default())
            .expect("anchor landed ship");
        assert_eq!(reanchored.len(), 5);
        assert_eq!(world.get_voxel(seat_wp).material, 12);
        assert_eq!(world.get_voxel(thruster_wp).material, 8);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn assembled_voxel_rocket_launches_from_terra_to_space_and_touches_down_on_desert() {
        let materials = load_materials();
        let config = test_ship_config();

        // Build a compact symmetric radial rocket on Terra's +X surface (r = 5000 m),
        // pointing radially outward along +X directly toward Desert at (60000, 0, 0).
        let seat_wp = WorldPos {
            x: 5006,
            y: 0,
            z: 0,
        };
        let ship_voxels = vec![
            (
                WorldPos {
                    x: 5003,
                    y: 0,
                    z: 0,
                },
                8,
            ), // Main thruster (aft, -X)
            (
                WorldPos {
                    x: 5004,
                    y: 0,
                    z: 0,
                },
                9,
            ), // Fuel tank 1
            (
                WorldPos {
                    x: 5005,
                    y: 0,
                    z: 0,
                },
                9,
            ), // Fuel tank 2
            (
                WorldPos {
                    x: 5005,
                    y: 1,
                    z: 0,
                },
                4,
            ), // Dorsal hull
            (
                WorldPos {
                    x: 5005,
                    y: -1,
                    z: 0,
                },
                4,
            ), // Ventral hull
            (
                WorldPos {
                    x: 5005,
                    y: 0,
                    z: 1,
                },
                10,
            ), // Starboard wing
            (
                WorldPos {
                    x: 5005,
                    y: 0,
                    z: -1,
                },
                10,
            ), // Port wing
            (seat_wp, 12), // Control seat (nose, +X)
        ];

        let (mut body, mut ship) =
            assemble_ship_from_voxels(seat_wp, &ship_voxels, &config, &materials, 77)
                .expect("assemble Terra-to-Desert rocket");
        assert!(
            (ship.forward_axis_local - DVec3::X).length() < 1e-6,
            "rocket built along +X must auto-orient main thrust along +X, got {:?}",
            ship.forward_axis_local
        );

        let (boarding, _) = ship
            .board_seat(
                &body,
                1,
                WorldPos { x: 0, y: 0, z: 0 },
                BoardingState::OnFoot,
            )
            .expect("board pilot seat");

        // Exact assets/planets.toml parameters for Terra (`start`) and Desert (`desert`).
        let terra = GravitySource {
            id: 1,
            center: DVec3::ZERO,
            velocity: DVec3::ZERO,
            mass_kg: 3.6745e18,
            surface_radius_m: 5_000.0,
            soi_radius_m: 30_000.0,
            parent_id: None,
        };
        let desert = GravitySource {
            id: 2,
            center: DVec3::new(60_000.0, 0.0, 0.0),
            velocity: DVec3::ZERO,
            mass_kg: 1.995e18,
            surface_radius_m: 4_300.0,
            soi_radius_m: 30_000.0,
            parent_id: None,
        };
        let mut gravity = GravityField::new();
        gravity.insert(terra);
        gravity.insert(desert);

        let terra_atmo = PlanetaryAtmosphere::earth_like(1, terra.center, 5_000.0, 8_000.0);
        let desert_atmo = PlanetaryAtmosphere {
            planet_id: 2,
            center: desert.center,
            surface_radius_m: 4_300.0,
            atmosphere_height_m: 6_900.0,
            scale_height_m: 1_050.0,
            surface_pressure_pa: 68_000.0,
            surface_temperature_k: 318.0,
            lapse_rate_k_per_m: 0.0065,
            molar_mass_kg_mol: 0.028_964_7,
            wind_velocity_m_s: DVec3::ZERO,
        };
        let mut atmospheres = AtmosphereField::new();
        atmospheres.insert(terra_atmo);
        atmospheres.insert(desert_atmo);

        // Verify initial PilotHudViewModel::from_ship_and_planet telemetry on Terra pad.
        let pad_hud = PilotHudViewModel::from_ship_and_planet(
            &boarding,
            &body,
            &ship,
            &terra,
            Some(&terra_atmo),
            Some(&desert),
        );
        assert!(pad_hud.visible);
        assert!(pad_hud.telemetry.terrain_altitude_m < 10.0);
        assert!(pad_hud.telemetry.atmosphere_density_kg_m3 > 1.0);
        assert!((pad_hud.telemetry.fuel_fraction - 1.0).abs() < 1e-6);
        let initial_target_dist = pad_hud
            .telemetry
            .target_planet_distance_m
            .expect("target planet distance must be populated");
        assert!(initial_target_dist > 50_000.0);

        let dt = 0.05_f64;

        // Phase 1: Full-throttle launch through Terra's 8000 m atmosphere into space.
        let mut reached_space = false;
        for _ in 0..2_000 {
            let terra_alt = body.world_center_of_mass().x - terra.surface_radius_m;
            let throttle = if terra_alt < 8_500.0 || body.velocity.x < 420.0 {
                1.0
            } else {
                0.0
            };
            let input = FlightControlInput {
                throttle_override: Some(throttle),
                ..FlightControlInput::default()
            };
            let report = ship
                .step_flight(
                    &mut body,
                    &materials,
                    &gravity,
                    Some(&atmospheres),
                    &input,
                    dt,
                )
                .expect("step ascent");
            if terra_alt > 8_050.0 && report.flight_regime == FlightRegime::Space {
                reached_space = true;
                if body.velocity.x >= 420.0 {
                    break;
                }
            }
        }
        assert!(
            reached_space,
            "rocket never cleared Terra's 8000 m atmosphere into space (pos={:?}, vel={:?})",
            body.world_center_of_mass(),
            body.velocity
        );
        assert!(
            ship.total_fuel_kg() > 0.0,
            "rocket ran out of fuel on ascent"
        );

        // Phase 2: In space, slew 180 degrees retrograde using real RCS/SAS proportional-derivative
        // yaw steering so main engine faces forward along +X (braking along -X) for Desert descent.
        let mut flipped_retrograde = false;
        for _ in 0..1_200 {
            let rot = body.rotation.normalize();
            let ship_fwd_world = rot * ship.forward_axis_local;
            let ship_up_world = rot * ship.up_axis_local;
            let align = ship_fwd_world.dot(DVec3::NEG_X);
            // Signed yaw error around ship_up_world toward DVec3::NEG_X.
            let cross = ship_fwd_world.cross(DVec3::NEG_X);
            let sin_err = cross.dot(ship_up_world);
            let angle_err = if align < -0.999 && sin_err.abs() < 1e-6 {
                std::f64::consts::PI
            } else {
                sin_err.atan2(align)
            };
            let yaw_rate = body.angular_velocity.dot(ship_up_world);
            let input = if align > 0.995 && body.angular_velocity.length() < 0.15 {
                FlightControlInput {
                    throttle_override: Some(0.0),
                    kill_rotation: true,
                    ..FlightControlInput::default()
                }
            } else {
                // PD rate controller: target angular velocity proportional to remaining angle.
                let desired_rate = (angle_err * 0.8).clamp(-0.6, 0.6);
                let yaw_cmd = ((desired_rate - yaw_rate) * 2.5).clamp(-1.0, 1.0);
                FlightControlInput {
                    throttle_override: Some(0.0),
                    yaw: yaw_cmd,
                    ..FlightControlInput::default()
                }
            };
            ship.step_flight(
                &mut body,
                &materials,
                &gravity,
                Some(&atmospheres),
                &input,
                dt,
            )
            .expect("step retrograde flip");
            if align > 0.995 && body.angular_velocity.length() < 0.02 {
                flipped_retrograde = true;
                break;
            }
        }
        assert!(
            flipped_retrograde,
            "RCS/SAS failed to align ship retrograde in space (fwd={:?}, omega={:?})",
            body.rotation.normalize() * ship.forward_axis_local,
            body.angular_velocity
        );

        // Snap residual sub-degree alignment jitter off before long interplanetary coast.
        body.angular_velocity = DVec3::ZERO;
        body.rotation = DQuat::from_rotation_arc(ship.forward_axis_local, DVec3::NEG_X);

        // Phase 3: Coast to Desert and execute powered retrograde descent to touchdown!
        let mut touched_down = false;
        let mut touchdown_speed = f64::INFINITY;
        let max_main_thrust_n: f64 = ship
            .thrusters
            .iter()
            .filter(|t| t.kind == ThrusterKind::Main)
            .map(|t| t.max_thrust_n)
            .sum();

        for _ in 0..8_000 {
            let pos = body.world_center_of_mass();
            let to_desert = desert.center - pos;
            let desert_alt = to_desert.length() - desert.surface_radius_m;
            let radial_up = (-to_desert).normalize_or_zero();
            if desert_alt < 12_000.0 && radial_up.length_squared() > 0.5 {
                // Surface-retrograde landing guidance: burn strictly retrograde while fast to
                // cancel both horizontal and vertical velocity with zero wing angle-of-attack,
                // then align radially outward for final vertical touchdown.
                let desired_fwd = if body.velocity.length() > 3.0 && desert_alt > 60.0 {
                    -body.velocity.normalize()
                } else {
                    radial_up
                };
                body.rotation = DQuat::from_rotation_arc(ship.forward_axis_local, desired_fwd);
                body.angular_velocity = DVec3::ZERO;
            }
            let closing_speed = body.velocity.dot(to_desert.normalize_or_zero());

            let a_thrust = max_main_thrust_n / body.mass.max(1.0);
            let g_local = desert.acceleration_at(pos).length();
            let a_net = (a_thrust - g_local).max(1.0);
            let target_closing = (2.0 * a_net * 0.35 * (desert_alt - 25.0).max(0.0))
                .sqrt()
                .max(1.2);

            let throttle = if desert_alt < 12_000.0
                && (desert_alt < 1_000.0 || closing_speed > target_closing * 0.85)
            {
                let hover_throttle = g_local / a_thrust.max(1.0);
                let err = closing_speed - target_closing;
                (hover_throttle + err / 3.0).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let input = FlightControlInput {
                throttle_override: Some(throttle),
                kill_rotation: true,
                kill_relative_velocity: desert_alt < 8_000.0,
                ..FlightControlInput::default()
            };
            ship.step_flight(
                &mut body,
                &materials,
                &gravity,
                Some(&atmospheres),
                &input,
                dt,
            )
            .expect("step interplanetary descent");

            let new_alt =
                (desert.center - body.world_center_of_mass()).length() - desert.surface_radius_m;
            if new_alt <= 6.0 {
                touched_down = true;
                touchdown_speed = body.velocity.length();
                body.velocity = DVec3::ZERO;
                body.angular_velocity = DVec3::ZERO;
                break;
            }
        }

        assert!(
            touched_down,
            "rocket failed to reach Desert surface (pos={:?}, vel={:?}, fuel={:.1} kg)",
            body.world_center_of_mass(),
            body.velocity,
            ship.total_fuel_kg()
        );
        assert!(
            touchdown_speed < 4.0,
            "Desert touchdown speed was too hard: {touchdown_speed:.2} m/s (pos={:?}, vel={:?})",
            body.world_center_of_mass(),
            body.velocity
        );
        assert!(
            ship.total_fuel_kg() > 0.0,
            "rocket ran out of propellant before Desert touchdown"
        );

        let landing_hud = PilotHudViewModel::from_ship_and_planet(
            &boarding,
            &body,
            &ship,
            &desert,
            Some(&desert_atmo),
            Some(&terra),
        );
        assert!(landing_hud.telemetry.terrain_altitude_m <= 6.0);
        assert!(landing_hud.telemetry.atmosphere_density_kg_m3 > 0.4);
        assert!(
            landing_hud
                .telemetry
                .target_planet_distance_m
                .expect("distance back to Terra")
                > 50_000.0
        );
    }
}
