//! Keplerian orbital elements, elliptic and hyperbolic two-body propagation,
//! on-rails state transitions, Hohmann transfers, and patched-conics SOI handoffs.

use std::f64::consts::{PI, TAU};

use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::body::VoxelBody;
use crate::gravity::{GravityField, GravitySource};

/// Tolerance around `e = 1.0` treated as near-parabolic (unsupported by elliptic/hyperbolic
/// Kepler anomaly equations without a separate parabolic branch).
const PARABOLIC_ECCENTRICITY_EPS: f64 = 1e-7;

/// Convergence tolerance for solving Kepler's equation (radians).
const KEPLER_SOLVER_TOL: f64 = 1e-13;

/// Number of bisection steps used to pinpoint SOI boundary crossings.
const SOI_BISECTION_STEPS: usize = 48;

/// Maximum patched-conics SOI transitions permitted within a single step.
const MAX_SOI_TRANSITIONS_PER_STEP: usize = 8;

/// Errors returned by orbital element conversion, propagation, or SOI handoff routines.
#[derive(Debug, Error, Clone, Copy, PartialEq)]
pub enum OrbitError {
    /// Gravitational parameter `μ = G · M` was non-positive or non-finite.
    #[error("gravitational parameter mu must be finite and positive, got {0}")]
    InvalidMu(f64),
    /// State vector is degenerate (zero position radius or zero specific angular momentum).
    #[error("degenerate orbital state vector (zero radius or radial rectilinear trajectory)")]
    DegenerateState,
    /// Orbit parameters are invalid (non-finite, negative eccentricity, or incompatible `a` sign).
    #[error("invalid Keplerian orbital elements (a={semi_major_axis}, e={eccentricity})")]
    InvalidElements {
        /// Semi-major axis in metres.
        semi_major_axis: f64,
        /// Orbital eccentricity.
        eccentricity: f64,
    },
    /// Near-parabolic trajectory (`|e - 1| < 1e-7`) cannot be represented with finite `a`.
    #[error("near-parabolic orbit (e={0}) has singular semi-major axis")]
    NearParabolic(f64),
    /// Referenced gravitating body ID was not found in the [`GravityField`].
    #[error("unknown gravity reference body id {0}")]
    UnknownReferenceBody(u64),
}

/// Classical six-element Keplerian orbit in SI units (metres and radians).
///
/// Supports both bound elliptic orbits (`0 <= eccentricity < 1`, `semi_major_axis > 0`)
/// and unbound hyperbolic trajectories (`eccentricity > 1`, `semi_major_axis < 0`),
/// enabling continuous patched-conics SOI flybys and captures.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KeplerOrbit {
    /// Semi-major axis in metres (`> 0` for elliptic, `< 0` for hyperbolic).
    pub semi_major_axis: f64,
    /// Orbital eccentricity (`0` circular, `0..1` elliptic, `> 1` hyperbolic).
    pub eccentricity: f64,
    /// Orbital inclination relative to the reference XY plane in radians `[0, π]`.
    pub inclination: f64,
    /// Longitude of the ascending node `Ω` in radians `[0, 2π)`.
    pub longitude_ascending: f64,
    /// Argument of periapsis `ω` in radians `[0, 2π)`.
    pub argument_periapsis: f64,
    /// Mean anomaly `M₀` at epoch `t = 0` in radians (hyperbolic mean anomaly when `e > 1`).
    pub mean_anomaly_epoch: f64,
}

/// Two-impulse Hohmann transfer parameters between coplanar circular orbits.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HohmannTransfer {
    /// First burn delta-v magnitude in `m/s`.
    pub burn1_dv: f64,
    /// Second burn delta-v magnitude in `m/s`.
    pub burn2_dv: f64,
    /// Half-period coast transfer duration in seconds.
    pub transfer_time_seconds: f64,
}

/// Thresholds governing automatic switching between active N-body integration and on-rails
/// analytic Kepler propagation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OnRailsConfig {
    /// Minimum altitude above the nearest gravitating body's surface in metres.
    pub surface_altitude_threshold_m: f64,
    /// Maximum non-gravitational delta-v per tick (`m/s`) considered "engines off".
    pub dv_epsilon_m_s: f64,
    /// Consecutive calm ticks above `surface_altitude_threshold_m` required before entering rails.
    pub settle_ticks: u32,
}

impl Default for OnRailsConfig {
    fn default() -> Self {
        Self {
            surface_altitude_threshold_m: 1_000.0,
            dv_epsilon_m_s: 1e-4,
            settle_ticks: 60,
        }
    }
}

/// Propagation mode of an orbital [`VoxelBody`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum OrbitalMode {
    /// Active rigid-body / N-body integration.
    Active {
        /// Consecutive ticks spent above altitude threshold with `|Δv| < epsilon`.
        calm_ticks: u32,
    },
    /// Zero-cost analytic Keplerian propagation relative to `reference_body_id`.
    OnRails {
        /// Dominant gravitating body ID from the [`GravityField`].
        reference_body_id: u64,
        /// Osculating Keplerian orbit in the reference body's frame.
        orbit: KeplerOrbit,
        /// Elapsed seconds since `orbit.mean_anomaly_epoch`.
        elapsed_seconds: f64,
    },
}

impl Default for OrbitalMode {
    fn default() -> Self {
        Self::Active { calm_ticks: 0 }
    }
}

/// Record of a patched-conics Sphere of Influence (SOI) handoff applied at the SOI boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoiTransition {
    /// Previous gravitational reference body ID.
    pub from_body_id: u64,
    /// New gravitational reference body ID.
    pub to_body_id: u64,
    /// Time offset within the step (seconds) at which the SOI boundary was crossed.
    pub crossing_time_offset_s: f64,
    /// Osculating Keplerian orbit in the new reference body's frame (epoch at crossing).
    pub new_orbit: KeplerOrbit,
    /// Continuous world-space position (`m`) at the handoff instant.
    pub handoff_world_pos: DVec3,
    /// Continuous world-space velocity (`m/s`) at the handoff instant.
    pub handoff_world_vel: DVec3,
}

/// Outcome of advancing an on-rails orbit across a timestep with automatic SOI patching.
#[derive(Debug, Clone, PartialEq)]
pub struct OnRailsStepResult {
    /// Active gravitational reference body ID at the end of the step.
    pub reference_body_id: u64,
    /// Active Keplerian orbit at the end of the step.
    pub orbit: KeplerOrbit,
    /// Elapsed seconds from `orbit.mean_anomaly_epoch` at the end of the step.
    pub elapsed_seconds: f64,
    /// Final world-space center-of-mass position in metres.
    pub world_position: DVec3,
    /// Final world-space velocity in `m/s`.
    pub world_velocity: DVec3,
    /// Ordered list of SOI transitions crossed during this step.
    pub transitions: Vec<SoiTransition>,
}

impl KeplerOrbit {
    /// Constructs an equatorial circular orbit of `radius` metres starting at `M₀ = 0`.
    #[must_use]
    pub const fn circular(radius: f64) -> Self {
        Self {
            semi_major_axis: radius,
            eccentricity: 0.0,
            inclination: 0.0,
            longitude_ascending: 0.0,
            argument_periapsis: 0.0,
            mean_anomaly_epoch: 0.0,
        }
    }

    /// Converts relative Cartesian state vectors `(r, v)` around a central body with
    /// gravitational parameter `mu = G · M` into classical [`KeplerOrbit`] elements.
    ///
    /// # Errors
    ///
    /// Returns [`OrbitError`] if `mu <= 0`, the state is rectilinear/zero, or the trajectory
    /// is near-parabolic (`|e - 1| < 1e-7`).
    pub fn from_state_vectors(
        rel_position: DVec3,
        rel_velocity: DVec3,
        mu: f64,
    ) -> Result<Self, OrbitError> {
        if !mu.is_finite() || mu <= 0.0 {
            return Err(OrbitError::InvalidMu(mu));
        }

        let r_mag = rel_position.length();
        if !r_mag.is_finite() || r_mag < 1e-9 {
            return Err(OrbitError::DegenerateState);
        }

        let h_vec = rel_position.cross(rel_velocity);
        let h_mag = h_vec.length();
        if !h_mag.is_finite() || h_mag < 1e-9 {
            return Err(OrbitError::DegenerateState);
        }
        let h_hat = h_vec / h_mag;

        let v_sq = rel_velocity.length_squared();
        let rv = rel_position.dot(rel_velocity);

        // Eccentricity vector: e = ((v² - μ/r) r - (r · v) v) / μ.
        let e_vec = (rel_position * (v_sq - mu / r_mag) - rel_velocity * rv) / mu;
        let eccentricity = e_vec.length();

        if (eccentricity - 1.0).abs() < PARABOLIC_ECCENTRICITY_EPS {
            return Err(OrbitError::NearParabolic(eccentricity));
        }

        let specific_energy = 0.5_f64.mul_add(v_sq, -(mu / r_mag));
        if !specific_energy.is_finite() || specific_energy.abs() < 1e-15 {
            return Err(OrbitError::NearParabolic(eccentricity));
        }
        let semi_major_axis = -mu / (2.0 * specific_energy);

        let inclination = (h_hat.z).clamp(-1.0, 1.0).acos();
        let node_vec = DVec3::new(-h_vec.y, h_vec.x, 0.0);
        let node_mag = node_vec.length();

        let is_equatorial = node_mag < 1e-11 * h_mag;
        let is_circular = eccentricity < 1e-11;

        let (longitude_ascending, argument_periapsis, true_anomaly) = if is_equatorial {
            // Equatorial (prograde or retrograde): Ω = 0, reference direction +X.
            let ref_x = DVec3::X;
            if is_circular {
                let nu = signed_angle_in_plane(ref_x, rel_position / r_mag, h_hat);
                (0.0, 0.0, nu)
            } else {
                let e_hat = e_vec / eccentricity;
                let arg_p = wrap_angle_tau(signed_angle_in_plane(ref_x, e_hat, h_hat));
                let nu = signed_angle_in_plane(e_hat, rel_position / r_mag, h_hat);
                (0.0, arg_p, nu)
            }
        } else {
            let omega_big = wrap_angle_tau(node_vec.y.atan2(node_vec.x));
            let n_hat = node_vec / node_mag;
            if is_circular {
                let nu = signed_angle_in_plane(n_hat, rel_position / r_mag, h_hat);
                (omega_big, 0.0, nu)
            } else {
                let e_hat = e_vec / eccentricity;
                let arg_p = wrap_angle_tau(signed_angle_in_plane(n_hat, e_hat, h_hat));
                let nu = signed_angle_in_plane(e_hat, rel_position / r_mag, h_hat);
                (omega_big, arg_p, nu)
            }
        };

        let mean_anomaly_epoch = if eccentricity < 1.0 {
            let half_nu = 0.5 * true_anomaly;
            let ecc_anom = 2.0
                * ((1.0 - eccentricity).sqrt() * half_nu.sin())
                    .atan2((1.0 + eccentricity).sqrt() * half_nu.cos());
            wrap_angle_tau(eccentricity.mul_add(-ecc_anom.sin(), ecc_anom))
        } else {
            let denom = eccentricity.mul_add(true_anomaly.cos(), 1.0);
            if denom <= 0.0 {
                return Err(OrbitError::DegenerateState);
            }
            let sinh_h =
                eccentricity.mul_add(eccentricity, -1.0).sqrt() * true_anomaly.sin() / denom;
            let hyp_anom = sinh_h.asinh();
            eccentricity.mul_add(hyp_anom.sinh(), -hyp_anom)
        };

        Ok(Self {
            semi_major_axis,
            eccentricity,
            inclination,
            longitude_ascending,
            argument_periapsis,
            mean_anomaly_epoch,
        })
    }

    /// Propagates the orbit analytically by `dt_seconds` from epoch, returning the relative
    /// Cartesian `(position_m, velocity_m_s)` in the central body's inertial frame.
    ///
    /// # Errors
    ///
    /// Returns [`OrbitError`] if `mu <= 0` or the orbital elements are invalid.
    pub fn propagate(&self, mu: f64, dt_seconds: f64) -> Result<(DVec3, DVec3), OrbitError> {
        if !mu.is_finite() || mu <= 0.0 {
            return Err(OrbitError::InvalidMu(mu));
        }
        if !self.semi_major_axis.is_finite()
            || !self.eccentricity.is_finite()
            || self.eccentricity < 0.0
        {
            return Err(OrbitError::InvalidElements {
                semi_major_axis: self.semi_major_axis,
                eccentricity: self.eccentricity,
            });
        }
        if (self.eccentricity - 1.0).abs() < PARABOLIC_ECCENTRICITY_EPS {
            return Err(OrbitError::NearParabolic(self.eccentricity));
        }

        let (p_vec, q_vec) = self.perifocal_basis();

        if self.eccentricity < 1.0 {
            if self.semi_major_axis <= 0.0 {
                return Err(OrbitError::InvalidElements {
                    semi_major_axis: self.semi_major_axis,
                    eccentricity: self.eccentricity,
                });
            }
            let a = self.semi_major_axis;
            let e = self.eccentricity;
            let mean_motion = (mu / (a * a * a)).sqrt();
            let mean_anomaly =
                wrap_angle_signed(mean_motion.mul_add(dt_seconds, self.mean_anomaly_epoch));
            let ecc_anom = solve_eccentric_anomaly(mean_anomaly, e);

            let cos_e = ecc_anom.cos();
            let sin_e = ecc_anom.sin();
            let sqrt_one_minus_e2 = e.mul_add(-e, 1.0).sqrt();

            let r = a * e.mul_add(-cos_e, 1.0);
            let xp = a * (cos_e - e);
            let yp = a * sqrt_one_minus_e2 * sin_e;

            let factor = (mu * a).sqrt() / r;
            let vxp = -factor * sin_e;
            let vyp = factor * sqrt_one_minus_e2 * cos_e;

            let pos = p_vec * xp + q_vec * yp;
            let vel = p_vec * vxp + q_vec * vyp;
            Ok((pos, vel))
        } else {
            if self.semi_major_axis >= 0.0 {
                return Err(OrbitError::InvalidElements {
                    semi_major_axis: self.semi_major_axis,
                    eccentricity: self.eccentricity,
                });
            }
            let abs_a = -self.semi_major_axis;
            let e = self.eccentricity;
            let mean_motion = (mu / (abs_a * abs_a * abs_a)).sqrt();
            let mean_anomaly = mean_motion.mul_add(dt_seconds, self.mean_anomaly_epoch);
            let hyp_anom = solve_hyperbolic_anomaly(mean_anomaly, e);

            let cosh_h = hyp_anom.cosh();
            let sinh_h = hyp_anom.sinh();
            let sqrt_e2_minus_1 = e.mul_add(e, -1.0).sqrt();

            let r = abs_a * e.mul_add(cosh_h, -1.0);
            let xp = abs_a * (e - cosh_h);
            let yp = abs_a * sqrt_e2_minus_1 * sinh_h;

            let factor = (mu * abs_a).sqrt() / r;
            let vxp = -factor * sinh_h;
            let vyp = factor * sqrt_e2_minus_1 * cosh_h;

            let pos = p_vec * xp + q_vec * yp;
            let vel = p_vec * vxp + q_vec * vyp;
            Ok((pos, vel))
        }
    }

    /// Returns the orbital period `T = 2π √(a³ / μ)` in seconds for bound elliptic orbits,
    /// or `None` for unbound hyperbolic orbits.
    #[must_use]
    pub fn orbital_period(&self, mu: f64) -> Option<f64> {
        if self.eccentricity >= 1.0 || self.semi_major_axis <= 0.0 || mu <= 0.0 {
            return None;
        }
        Some(TAU * (self.semi_major_axis.powi(3) / mu).sqrt())
    }

    /// Specific mechanical orbital energy `ε = -μ / (2a)` in `J/kg` (`m²/s²`).
    #[must_use]
    pub fn specific_energy(&self, mu: f64) -> f64 {
        -mu / (2.0 * self.semi_major_axis)
    }

    /// Magnitude of specific angular momentum `h = √(μ · |a| · |1 - e²|)` in `m²/s`.
    #[must_use]
    pub fn specific_angular_momentum_mag(&self, mu: f64) -> f64 {
        (mu * self.semi_major_axis.abs() * self.eccentricity.mul_add(-self.eccentricity, 1.0).abs())
            .sqrt()
    }

    /// Periapsis radius `r_p = a · (1 - e)` in metres (valid for both elliptic and hyperbolic).
    #[must_use]
    pub fn periapsis_radius(&self) -> f64 {
        self.semi_major_axis * (1.0 - self.eccentricity)
    }

    /// Apoapsis radius `r_a = a · (1 + e)` in metres for elliptic orbits (`None` for hyperbolic).
    #[must_use]
    pub fn apoapsis_radius(&self) -> Option<f64> {
        (self.eccentricity < 1.0 && self.semi_major_axis > 0.0)
            .then_some(self.semi_major_axis * (1.0 + self.eccentricity))
    }

    /// Computes delta-v (`m/s`) required to circularize at `current_radius` via vis-viva.
    #[must_use]
    pub fn circularize_delta_v(&self, mu: f64, current_radius: f64) -> f64 {
        let circular_velocity = (mu / current_radius).sqrt();
        let current_velocity = (mu * (2.0 / current_radius - 1.0 / self.semi_major_axis)).sqrt();
        (circular_velocity - current_velocity).abs()
    }

    /// Computes two-impulse Hohmann transfer parameters from this orbit's semi-major axis
    /// to a coplanar circular orbit at `target_radius`.
    #[must_use]
    pub fn hohmann_to_radius(&self, mu: f64, target_radius: f64) -> HohmannTransfer {
        let r1 = self.semi_major_axis;
        let r2 = target_radius;
        let transfer_a = f64::midpoint(r1, r2);

        let v1 = (mu / r1).sqrt();
        let v2 = (mu / r2).sqrt();
        let transfer_v1 = (mu * (2.0 / r1 - 1.0 / transfer_a)).sqrt();
        let transfer_v2 = (mu * (2.0 / r2 - 1.0 / transfer_a)).sqrt();

        HohmannTransfer {
            burn1_dv: (transfer_v1 - v1).abs(),
            burn2_dv: (v2 - transfer_v2).abs(),
            transfer_time_seconds: PI * (transfer_a.powi(3) / mu).sqrt(),
        }
    }

    fn perifocal_basis(&self) -> (DVec3, DVec3) {
        let (sin_o, cos_o) = self.longitude_ascending.sin_cos();
        let (sin_i, cos_i) = self.inclination.sin_cos();
        let (sin_w, cos_w) = self.argument_periapsis.sin_cos();

        let p_vec = DVec3::new(
            cos_o.mul_add(cos_w, -(sin_o * sin_w * cos_i)),
            sin_o.mul_add(cos_w, cos_o * sin_w * cos_i),
            sin_w * sin_i,
        );
        let q_vec = DVec3::new(
            (-cos_o).mul_add(sin_w, -(sin_o * cos_w * cos_i)),
            (-sin_o).mul_add(sin_w, cos_o * cos_w * cos_i),
            cos_w * sin_i,
        );
        (p_vec, q_vec)
    }
}

/// Solves elliptic Kepler's equation `M = E - e · sin(E)` for `E` using Halley's method.
#[must_use]
pub fn solve_eccentric_anomaly(mean_anomaly: f64, eccentricity: f64) -> f64 {
    let m = wrap_angle_signed(mean_anomaly);
    if eccentricity == 0.0 {
        return m;
    }

    let mut e_anom = if eccentricity < 0.8 {
        (0.5 * eccentricity * eccentricity)
            .mul_add((2.0 * m).sin(), eccentricity.mul_add(m.sin(), m))
    } else if m >= 0.0 {
        PI
    } else {
        -PI
    };

    for _ in 0..32 {
        let sin_e = e_anom.sin();
        let cos_e = e_anom.cos();
        let f = eccentricity.mul_add(-sin_e, e_anom) - m;
        let fp = eccentricity.mul_add(-cos_e, 1.0);
        let fpp = eccentricity * sin_e;
        let denom = fp - 0.5 * f * fpp / fp;
        let delta = f / denom;
        e_anom -= delta;
        if delta.abs() < KEPLER_SOLVER_TOL {
            break;
        }
    }

    e_anom
}

/// Solves hyperbolic Kepler's equation `M_h = e · sinh(H) - H` for `H` using Halley's method.
#[must_use]
pub fn solve_hyperbolic_anomaly(mean_anomaly: f64, eccentricity: f64) -> f64 {
    if mean_anomaly == 0.0 {
        return 0.0;
    }

    let mut h_anom = if mean_anomaly.abs() < 1.0 {
        mean_anomaly / (eccentricity - 1.0).max(0.1)
    } else {
        mean_anomaly.signum() * (2.0 * mean_anomaly.abs() / eccentricity + 1.8).ln()
    };

    for _ in 0..64 {
        let sinh_h = h_anom.sinh();
        let cosh_h = h_anom.cosh();
        let f = eccentricity.mul_add(sinh_h, -h_anom) - mean_anomaly;
        let fp = eccentricity.mul_add(cosh_h, -1.0);
        let fpp = eccentricity * sinh_h;
        let denom = fp - 0.5 * f * fpp / fp;
        let delta = f / denom;
        h_anom -= delta;
        if delta.abs() < KEPLER_SOLVER_TOL {
            break;
        }
    }

    h_anom
}

/// Computes the patched-conics Sphere of Influence radius `r_soi = a · (m / M)^(2/5)`.
#[must_use]
pub fn soi_radius(semi_major_axis_m: f64, body_mass_kg: f64, parent_mass_kg: f64) -> f64 {
    GravitySource::soi_radius_from_orbit(semi_major_axis_m, body_mass_kg, parent_mass_kg)
}

/// Advances an on-rails Keplerian orbit over `dt_seconds` with automatic SOI patching.
///
/// Detects Sphere of Influence crossings (for positive or negative `dt_seconds`), bisects to
/// the exact boundary crossing instant, and applies continuous patched-conics handoffs with
/// zero trajectory snap.
///
/// # Errors
///
/// Returns [`OrbitError`] if the reference body ID is unknown or the resulting conic is degenerate.
pub fn step_on_rails_with_soi(
    field: &GravityField,
    initial_reference_id: u64,
    initial_orbit: KeplerOrbit,
    initial_elapsed_seconds: f64,
    dt_seconds: f64,
) -> Result<OnRailsStepResult, OrbitError> {
    let mut ref_id = initial_reference_id;
    let mut orbit = initial_orbit;
    let mut elapsed = initial_elapsed_seconds;
    let mut remaining = dt_seconds;
    let mut time_cursor = 0.0_f64;
    let mut transitions = Vec::new();

    for _ in 0..MAX_SOI_TRANSITIONS_PER_STEP {
        let ref_body = field
            .get(ref_id)
            .ok_or(OrbitError::UnknownReferenceBody(ref_id))?;
        let mu = ref_body.mu();

        let target_elapsed = elapsed + remaining;
        let (r_end_rel, v_end_rel) = orbit.propagate(mu, target_elapsed)?;
        let world_pos_end = ref_body.center + r_end_rel;
        let world_vel_end = ref_body.velocity + v_end_rel;

        let dominant_end = field.dominant_source(world_pos_end).map(|s| s.id);
        let Some(next_ref_id) = dominant_end else {
            return Ok(OnRailsStepResult {
                reference_body_id: ref_id,
                orbit,
                elapsed_seconds: target_elapsed,
                world_position: world_pos_end,
                world_velocity: world_vel_end,
                transitions,
            });
        };

        if next_ref_id == ref_id || remaining.abs() < 1e-12 {
            return Ok(OnRailsStepResult {
                reference_body_id: ref_id,
                orbit,
                elapsed_seconds: target_elapsed,
                world_position: world_pos_end,
                world_velocity: world_vel_end,
                transitions,
            });
        }

        // Bisect [elapsed, target_elapsed] to locate the exact SOI boundary crossing time.
        let mut lo = elapsed;
        let mut hi = target_elapsed;
        for _ in 0..SOI_BISECTION_STEPS {
            let mid = f64::midpoint(lo, hi);
            let (r_mid_rel, _) = orbit.propagate(mu, mid)?;
            let world_mid = ref_body.center + r_mid_rel;
            let dom_mid = field.dominant_source(world_mid).map(|s| s.id);
            if dom_mid == Some(ref_id) {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        // Apply the patched-conics handoff on the boundary side entering `next_ref_id`.
        let t_cross = hi;
        let (r_cross_rel, v_cross_rel) = orbit.propagate(mu, t_cross)?;
        let handoff_world_pos = ref_body.center + r_cross_rel;
        let handoff_world_vel = ref_body.velocity + v_cross_rel;

        let target_ref_id = field
            .dominant_source(handoff_world_pos)
            .map_or(next_ref_id, |s| s.id);
        let new_ref = field
            .get(target_ref_id)
            .ok_or(OrbitError::UnknownReferenceBody(target_ref_id))?;

        let rel_pos_new = handoff_world_pos - new_ref.center;
        let rel_vel_new = handoff_world_vel - new_ref.velocity;
        let new_orbit = KeplerOrbit::from_state_vectors(rel_pos_new, rel_vel_new, new_ref.mu())?;

        let dt_consumed = t_cross - elapsed;
        time_cursor += dt_consumed;
        remaining -= dt_consumed;

        transitions.push(SoiTransition {
            from_body_id: ref_id,
            to_body_id: target_ref_id,
            crossing_time_offset_s: time_cursor,
            new_orbit,
            handoff_world_pos,
            handoff_world_vel,
        });

        ref_id = target_ref_id;
        orbit = new_orbit;
        elapsed = 0.0;
    }

    let ref_body = field
        .get(ref_id)
        .ok_or(OrbitError::UnknownReferenceBody(ref_id))?;
    let target_elapsed = elapsed + remaining;
    let (r_rel, v_rel) = orbit.propagate(ref_body.mu(), target_elapsed)?;
    Ok(OnRailsStepResult {
        reference_body_id: ref_id,
        orbit,
        elapsed_seconds: target_elapsed,
        world_position: ref_body.center + r_rel,
        world_velocity: ref_body.velocity + v_rel,
        transitions,
    })
}

/// Evaluates whether a [`VoxelBody`] should switch between [`OrbitalMode::Active`] and
/// [`OrbitalMode::OnRails`], updating its mode and synchronizing state when leaving rails.
///
/// Switch-to-rails condition:
/// `nearest_surface_altitude > config.surface_altitude_threshold_m` AND
/// `non_gravitational_dv < config.dv_epsilon_m_s` for `config.settle_ticks` consecutive ticks.
///
/// Switch-to-active condition:
/// `non_gravitational_dv >= config.dv_epsilon_m_s` OR
/// `nearest_surface_altitude <= config.surface_altitude_threshold_m`.
///
/// # Errors
///
/// Returns [`OrbitError`] if an on-rails mode references an unknown gravity source or
/// invalid orbital elements.
pub fn update_orbital_mode(
    body: &mut VoxelBody,
    mode: &mut OrbitalMode,
    field: &GravityField,
    non_gravitational_dv_m_s: f64,
    config: OnRailsConfig,
) -> Result<(), OrbitError> {
    let world_com = body.world_center_of_mass();
    let altitude = field.nearest_surface_altitude_m(world_com);
    let engines_active = non_gravitational_dv_m_s >= config.dv_epsilon_m_s;
    let near_surface = altitude <= config.surface_altitude_threshold_m;

    match *mode {
        OrbitalMode::Active { calm_ticks } => {
            if engines_active || near_surface {
                *mode = OrbitalMode::Active { calm_ticks: 0 };
            } else {
                let next_calm = calm_ticks.saturating_add(1);
                if next_calm >= config.settle_ticks
                    && let Some(dominant) = field.dominant_source(world_com)
                {
                    let rel_pos = world_com - dominant.center;
                    let rel_vel = body.velocity - dominant.velocity;
                    if let Ok(orbit) =
                        KeplerOrbit::from_state_vectors(rel_pos, rel_vel, dominant.mu())
                    {
                        *mode = OrbitalMode::OnRails {
                            reference_body_id: dominant.id,
                            orbit,
                            elapsed_seconds: 0.0,
                        };
                        return Ok(());
                    }
                }
                *mode = OrbitalMode::Active {
                    calm_ticks: next_calm,
                };
            }
        }
        OrbitalMode::OnRails {
            reference_body_id,
            orbit,
            elapsed_seconds,
        } => {
            let ref_body = field
                .get(reference_body_id)
                .ok_or(OrbitError::UnknownReferenceBody(reference_body_id))?;
            let (r_rel, v_rel) = orbit.propagate(ref_body.mu(), elapsed_seconds)?;
            let current_pos = ref_body.center + r_rel;
            let current_vel = ref_body.velocity + v_rel;
            let current_alt = field.nearest_surface_altitude_m(current_pos);

            if engines_active || current_alt <= config.surface_altitude_threshold_m {
                body.set_world_center_of_mass(current_pos);
                body.velocity = current_vel;
                *mode = OrbitalMode::Active { calm_ticks: 0 };
            }
        }
    }
    Ok(())
}

#[inline]
fn wrap_angle_tau(angle: f64) -> f64 {
    angle.rem_euclid(TAU)
}

#[inline]
fn wrap_angle_signed(angle: f64) -> f64 {
    let wrapped = (angle + PI).rem_euclid(TAU) - PI;
    if (wrapped + PI).abs() < 1e-15 {
        PI
    } else {
        wrapped
    }
}

#[inline]
fn signed_angle_in_plane(from: DVec3, to: DVec3, plane_normal: DVec3) -> f64 {
    let sin_val = from.cross(to).dot(plane_normal);
    let cos_val = from.dot(to);
    sin_val.atan2(cos_val)
}
