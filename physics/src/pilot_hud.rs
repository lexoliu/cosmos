//! Pilot HUD telemetry computation and headless view-model backing `egui` pilot overlays.

use std::f64::consts::{PI, TAU};

use glam::DVec3;

use crate::body::VoxelBody;
use crate::flight::{
    BoardingState, FlightRegime, PlanetaryAtmosphere, ShipAssembly, clamp_pitch,
    classify_flight_regime, wrap_angle_tau,
};
use crate::gravity::{GravityField, GravitySource, MediumSampler};
use crate::orbit::KeplerOrbit;

/// Radial artificial horizon attitude relative to the active planet's local outward normal.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ArtificialHorizon {
    /// Pitch angle relative to the local horizontal tangent plane in radians `[-π/2, π/2]`.
    pub pitch_rad: f64,
    /// Bank/roll angle around the ship forward axis relative to radial up in radians `[-π, π]`.
    pub roll_rad: f64,
    /// Compass azimuth in the local horizontal tangent plane in radians `[0, 2π)` (`0` = North).
    pub heading_rad: f64,
    /// Local planetary radial-outward unit vector in world space.
    pub radial_up_world: DVec3,
}

impl ArtificialHorizon {
    /// Computes the radial artificial horizon from `body` and `ship` relative to `planet_center`.
    ///
    /// Works seamlessly across all six hemispheres of a spherical planet without Cartesian axis lock.
    #[must_use]
    pub fn from_radial(body: &VoxelBody, ship: &ShipAssembly, planet_center: DVec3) -> Self {
        let world_com = body.world_center_of_mass();
        let radial_up = (world_com - planet_center)
            .try_normalize()
            .unwrap_or(DVec3::Y);

        let rot = body.rotation.normalize();
        let ship_fwd = (rot * ship.forward_axis_local)
            .try_normalize()
            .unwrap_or(DVec3::NEG_Z);
        let ship_up = (rot * ship.up_axis_local)
            .try_normalize()
            .unwrap_or(DVec3::Y);

        let pitch_rad = clamp_pitch(ship_fwd.dot(radial_up).clamp(-1.0, 1.0).asin());

        let horizon_right = ship_fwd.cross(radial_up);
        let roll_rad = if horizon_right.length_squared() > 1e-10 {
            let h_right = horizon_right.normalize();
            let h_up = h_right.cross(ship_fwd).normalize();
            ship_up.dot(h_right).atan2(ship_up.dot(h_up))
        } else {
            0.0
        };

        let spin_axis = DVec3::Y;
        let (north, east) = if radial_up.dot(spin_axis).abs() < 0.9999 {
            let e = spin_axis.cross(radial_up).normalize();
            let n = radial_up.cross(e).normalize();
            (n, e)
        } else {
            let n = (DVec3::NEG_Z - radial_up * radial_up.dot(DVec3::NEG_Z)).normalize_or_zero();
            let e = n.cross(radial_up).normalize_or_zero();
            (n, e)
        };

        let fwd_tangent = ship_fwd - radial_up * ship_fwd.dot(radial_up);
        let ref_tangent = if fwd_tangent.length_squared() > 1e-10 {
            fwd_tangent.normalize()
        } else {
            ((-ship_up) - radial_up * (-ship_up).dot(radial_up)).normalize_or_zero()
        };
        let heading_rad = wrap_angle_tau(ref_tangent.dot(east).atan2(ref_tangent.dot(north)));

        Self {
            pitch_rad,
            roll_rad,
            heading_rad,
            radial_up_world: radial_up,
        }
    }
}

/// Live Keplerian orbital telemetry relative to the active Sphere of Influence body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PilotOrbitalElements {
    /// Dominant SOI [`GravitySource::id`].
    pub active_soi_body_id: u64,
    /// Apoapsis altitude above `surface_radius_m` in metres (`None` for hyperbolic trajectories).
    pub apoapsis_m: Option<f64>,
    /// Periapsis altitude above `surface_radius_m` in metres.
    pub periapsis_m: f64,
    /// Apoapsis radius from the SOI center in metres (`None` for hyperbolic trajectories).
    pub apoapsis_radius_m: Option<f64>,
    /// Periapsis radius from the SOI center in metres.
    pub periapsis_radius_m: f64,
    /// Semi-major axis in metres (`> 0` elliptic, `< 0` hyperbolic).
    pub semi_major_axis_m: f64,
    /// Orbital eccentricity (`0` circular, `< 1` elliptic, `> 1` hyperbolic).
    pub eccentricity: f64,
    /// Orbital inclination relative to the reference plane in radians `[0, π]`.
    pub inclination_rad: f64,
    /// Bound orbital period in seconds (`None` for hyperbolic trajectories).
    pub orbital_period_s: Option<f64>,
    /// Estimated time to next apoapsis in seconds (`None` if unbound).
    pub time_to_apoapsis_s: Option<f64>,
    /// Estimated time to next periapsis in seconds (`None` if unbound).
    pub time_to_periapsis_s: Option<f64>,
}

impl PilotOrbitalElements {
    /// Derives live osculating Keplerian elements for `body` in `source`'s frame.
    #[must_use]
    pub fn from_state(body: &VoxelBody, source: &GravitySource) -> Option<Self> {
        let rel_pos = body.world_center_of_mass() - source.center;
        let rel_vel = body.velocity - source.velocity;
        let mu = source.mu();
        let orbit = KeplerOrbit::from_state_vectors(rel_pos, rel_vel, mu).ok()?;

        let apoapsis_radius_m = orbit.apoapsis_radius();
        let periapsis_radius_m = orbit.periapsis_radius();
        let apoapsis_m = apoapsis_radius_m.map(|ra| ra - source.surface_radius_m);
        let periapsis_m = periapsis_radius_m - source.surface_radius_m;
        let orbital_period_s = orbit.orbital_period(mu);

        let (time_to_apoapsis_s, time_to_periapsis_s) =
            if orbit.eccentricity < 1.0 && orbit.semi_major_axis > 0.0 {
                let mean_motion = (mu / orbit.semi_major_axis.powi(3)).sqrt();
                if mean_motion > 0.0 {
                    let m = wrap_angle_tau(orbit.mean_anomaly_epoch);
                    let dt_pe = if m <= 1e-12 {
                        0.0
                    } else {
                        (TAU - m) / mean_motion
                    };
                    let dt_ap = if m <= PI {
                        (PI - m) / mean_motion
                    } else {
                        3.0_f64.mul_add(PI, -m) / mean_motion
                    };
                    (Some(dt_ap), Some(dt_pe))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };

        Some(Self {
            active_soi_body_id: source.id,
            apoapsis_m,
            periapsis_m,
            apoapsis_radius_m,
            periapsis_radius_m,
            semi_major_axis_m: orbit.semi_major_axis,
            eccentricity: orbit.eccentricity,
            inclination_rad: orbit.inclination,
            orbital_period_s,
            time_to_apoapsis_s,
            time_to_periapsis_s,
        })
    }
}

/// Optional planetary surface / sea-level context used to refine Pilot HUD altitude and surface speed.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PilotSurfaceContext {
    /// Local terrain radius from the dominant planet center at the sub-ship column (`m`).
    /// When `None`, `GravitySource::surface_radius_m` is used.
    pub local_terrain_radius_m: Option<f64>,
    /// Sea-level radius from the dominant planet center (`m`).
    /// When `None`, `GravitySource::surface_radius_m` is used.
    pub sea_level_radius_m: Option<f64>,
    /// Planetary angular velocity vector in world `rad/s` for surface-relative velocity.
    pub planet_angular_velocity_rad_s: DVec3,
}

/// Complete physical SI telemetry snapshot for a piloted ship.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct PilotHudTelemetry {
    /// Speed relative to the active planet's rotating surface (`m/s`).
    pub surface_speed_m_s: f64,
    /// Speed relative to the active SOI body's center (`m/s`).
    pub orbital_speed_m_s: f64,
    /// Radial vertical velocity relative to the dominant planet (`m/s`, positive ascending).
    pub vertical_speed_m_s: f64,
    /// Radial altitude above local planetary terrain (`m`).
    pub terrain_altitude_m: f64,
    /// Radial altitude above planetary sea level (`m`).
    pub sea_level_altitude_m: f64,
    /// Total remaining propellant mass across all fuel tanks (`kg`).
    pub fuel_remaining_kg: f64,
    /// Total propellant capacity across all fuel tanks (`kg`).
    pub fuel_capacity_kg: f64,
    /// Normalized remaining fuel fraction in `[0.0, 1.0]`.
    pub fuel_fraction: f64,
    /// Fuel tank percentage in `[0.0, 100.0]`.
    pub fuel_percent: f64,
    /// Radial artificial horizon relative to the dominant planet center.
    pub horizon: ArtificialHorizon,
    /// Throttle setting in `[0.0, 1.0]`.
    pub throttle_fraction: f64,
    /// Throttle percentage in `[0.0, 100.0]`.
    pub throttle_percent: f64,
    /// Total thrust across all active thrusters (`N`).
    pub total_thrust_n: f64,
    /// SAS stability assist active flag.
    pub sas_enabled: bool,
    /// RCS thrusters enabled flag.
    pub rcs_enabled: bool,
    /// Landing gear deployed flag.
    pub gear_deployed: bool,
    /// VTOL hover assist active flag.
    pub hover_enabled: bool,
    /// Current flight regime (`Atmospheric`, `Transition`, or `Space`).
    pub flight_regime: FlightRegime,
    /// Local atmospheric mass density at ship center of mass (`kg/m³`).
    pub atmosphere_density_kg_m3: f64,
    /// Active SOI body identifier, if within a gravity source.
    pub active_soi_body_id: Option<u64>,
    /// Live osculating Keplerian orbital elements around the active SOI body.
    pub orbital: Option<PilotOrbitalElements>,
    /// Optional surface-to-ship distance to a selected navigation target planet (`m`).
    pub target_planet_distance_m: Option<f64>,
}

impl PilotHudTelemetry {
    /// Samples complete [`PilotHudTelemetry`] from live ship, physics body, gravity field, and medium.
    #[must_use]
    pub fn sample(
        body: &VoxelBody,
        ship: &ShipAssembly,
        gravity: &GravityField,
        medium: Option<&dyn MediumSampler>,
        surface_ctx: PilotSurfaceContext,
    ) -> Self {
        let world_com = body.world_center_of_mass();
        let rho = medium.map_or(0.0, |m| m.sample_medium(world_com).density_kg_m3);
        let flight_regime = classify_flight_regime(rho);

        let dominant = gravity.dominant_source(world_com);
        let (
            surface_speed_m_s,
            orbital_speed_m_s,
            vertical_speed_m_s,
            terrain_altitude_m,
            sea_level_altitude_m,
            horizon,
            active_soi_body_id,
            orbital,
        ) = dominant.map_or_else(
            || {
                let speed = body.velocity.length();
                (
                    speed,
                    speed,
                    0.0,
                    0.0,
                    0.0,
                    ArtificialHorizon::from_radial(body, ship, DVec3::ZERO),
                    None,
                    None,
                )
            },
            |source| {
                let rel_pos = world_com - source.center;
                let rel_vel = body.velocity - source.velocity;
                let surface_vel = surface_ctx.planet_angular_velocity_rad_s.cross(rel_pos);
                let surf_speed = (rel_vel - surface_vel).length();
                let orb_speed = rel_vel.length();

                let radial_dist = rel_pos.length();
                let radial_up = rel_pos.try_normalize().unwrap_or(DVec3::Y);
                let vert_speed = rel_vel.dot(radial_up);
                let terrain_r = surface_ctx
                    .local_terrain_radius_m
                    .unwrap_or(source.surface_radius_m);
                let sea_r = surface_ctx
                    .sea_level_radius_m
                    .unwrap_or(source.surface_radius_m);

                let horizon = ArtificialHorizon::from_radial(body, ship, source.center);
                let orbital = PilotOrbitalElements::from_state(body, source);

                (
                    surf_speed,
                    orb_speed,
                    vert_speed,
                    radial_dist - terrain_r,
                    radial_dist - sea_r,
                    horizon,
                    Some(source.id),
                    orbital,
                )
            },
        );

        let fuel_remaining_kg = ship.total_fuel_kg();
        let fuel_capacity_kg = ship.total_fuel_capacity_kg();
        let fuel_fraction = ship.fuel_fraction();
        let fuel_percent = fuel_fraction * 100.0;
        let throttle_fraction = ship.throttle.clamp(0.0, 1.0);

        Self {
            surface_speed_m_s,
            orbital_speed_m_s,
            vertical_speed_m_s,
            terrain_altitude_m,
            sea_level_altitude_m,
            fuel_remaining_kg,
            fuel_capacity_kg,
            fuel_fraction,
            fuel_percent,
            horizon,
            throttle_fraction,
            throttle_percent: throttle_fraction * 100.0,
            total_thrust_n: ship.active_thrust_n(),
            sas_enabled: ship.sas_enabled,
            rcs_enabled: ship.rcs_enabled,
            gear_deployed: ship.gear_deployed,
            hover_enabled: ship.hover_enabled,
            flight_regime,
            atmosphere_density_kg_m3: rho,
            active_soi_body_id,
            orbital,
            target_planet_distance_m: None,
        }
    }
}

/// Formatted orbital readout strings ready for `egui` Pilot HUD rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PilotOrbitalReadout {
    /// Active SOI body ID.
    pub soi_body_id: u64,
    /// Formatted apoapsis altitude (`"12 400 m"` or `"HYP"` when unbound).
    pub apoapsis_text: String,
    /// Formatted periapsis altitude (`"3 100 m"`).
    pub periapsis_text: String,
    /// Formatted inclination (`"12.3°"`).
    pub inclination_text: String,
    /// Formatted eccentricity (`"0.014"`).
    pub eccentricity_text: String,
}

/// Complete headless view-model backing a thin `egui` Pilot HUD overlay in `src/ui/`.
#[derive(Debug, Clone, PartialEq)]
pub struct PilotHudViewModel {
    /// Whether the pilot HUD should be displayed (`true` when seated in a control seat).
    pub visible: bool,
    /// Underlying SI telemetry snapshot.
    pub telemetry: PilotHudTelemetry,
    /// Formatted primary speed string (`m/s`).
    pub speed_text: String,
    /// Formatted radial vertical speed string (`"+12 m/s"` / `"-4 m/s"`).
    pub vertical_speed_text: String,
    /// Formatted altitude string (`m`).
    pub altitude_text: String,
    /// Formatted fuel tank percentage string (`"78%"`).
    pub fuel_text: String,
    /// Normalized throttle bar fill in `[0.0, 1.0]`.
    pub throttle_bar_fraction: f32,
    /// Formatted throttle percentage (`"80%"`).
    pub throttle_text: String,
    /// Formatted total active thrust (`"24 000 N"`).
    pub thrust_text: String,
    /// SAS status tag (`"SAS: ON"` / `"SAS: OFF"`).
    pub sas_label: String,
    /// RCS status tag (`"RCS: ON"` / `"RCS: OFF"`).
    pub rcs_label: String,
    /// Landing gear status tag (`"Gear: DOWN"` / `"Gear: UP"`).
    pub gear_label: String,
    /// VTOL hover status tag (`"Hover: ON"` / `"Hover: OFF"`).
    pub hover_label: String,
    /// Orbital elements readout (shown in space / transition regimes).
    pub orbital_readout: Option<PilotOrbitalReadout>,
    /// Optional formatted distance to a target navigation planet (`"54.2 km"` / `"850 m"`).
    pub target_distance_text: Option<String>,
}

impl PilotHudViewModel {
    /// Convenience builder computing altitude AGL, orbital velocity, vertical speed,
    /// fuel fraction, atmospheric density, and optional target-planet surface distance
    /// directly from the dominant planet and optional destination planet.
    #[must_use]
    pub fn from_ship_and_planet(
        boarding: &BoardingState,
        body: &VoxelBody,
        ship: &ShipAssembly,
        dominant_planet: &GravitySource,
        atmosphere: Option<&PlanetaryAtmosphere>,
        target_planet: Option<&GravitySource>,
    ) -> Self {
        let mut gravity = GravityField::new();
        gravity.insert(*dominant_planet);
        let medium: Option<&dyn MediumSampler> = atmosphere.map(|atm| atm as &dyn MediumSampler);
        let mut vm = Self::from_ship_state(
            boarding,
            body,
            ship,
            &gravity,
            medium,
            PilotSurfaceContext::default(),
        );
        if let Some(target) = target_planet {
            let world_com = body.world_center_of_mass();
            let dist_m = ((target.center - world_com).length() - target.surface_radius_m).max(0.0);
            vm.telemetry.target_planet_distance_m = Some(dist_m);
            vm.target_distance_text = Some(format_distance_m(dist_m));
        }
        vm
    }

    /// Builds a [`PilotHudViewModel`] from current boarding state, body, ship, gravity, and medium.
    #[must_use]
    pub fn from_ship_state(
        boarding: &BoardingState,
        body: &VoxelBody,
        ship: &ShipAssembly,
        gravity: &GravityField,
        medium: Option<&dyn MediumSampler>,
        surface_ctx: PilotSurfaceContext,
    ) -> Self {
        let visible = boarding.seated_body_id() == Some(body.id);
        let telemetry = PilotHudTelemetry::sample(body, ship, gravity, medium, surface_ctx);

        let display_speed = match telemetry.flight_regime {
            FlightRegime::Atmospheric => telemetry.surface_speed_m_s,
            FlightRegime::Transition | FlightRegime::Space => telemetry.orbital_speed_m_s,
        };
        let speed_text = format!("{display_speed:.0} m/s");
        let vertical_speed_text = format!("{:+.0} m/s", telemetry.vertical_speed_m_s);
        let altitude_text = format!("{:.0} m", telemetry.terrain_altitude_m);
        let fuel_text = format!("{:.0}%", telemetry.fuel_percent);

        #[allow(clippy::cast_possible_truncation)]
        let throttle_bar_fraction = telemetry.throttle_fraction as f32;
        let throttle_text = format!("{:.0}%", telemetry.throttle_percent);
        let thrust_text = format!("{:.0} N", telemetry.total_thrust_n);

        let sas_label = if telemetry.sas_enabled {
            "SAS: ON".to_owned()
        } else {
            "SAS: OFF".to_owned()
        };
        let rcs_label = if telemetry.rcs_enabled {
            "RCS: ON".to_owned()
        } else {
            "RCS: OFF".to_owned()
        };
        let gear_label = if telemetry.gear_deployed {
            "Gear: DOWN".to_owned()
        } else {
            "Gear: UP".to_owned()
        };
        let hover_label = if telemetry.hover_enabled {
            "Hover: ON".to_owned()
        } else {
            "Hover: OFF".to_owned()
        };

        let orbital_readout = if telemetry.flight_regime == FlightRegime::Atmospheric {
            None
        } else {
            telemetry.orbital.map(|orb| PilotOrbitalReadout {
                soi_body_id: orb.active_soi_body_id,
                apoapsis_text: orb
                    .apoapsis_m
                    .map_or_else(|| "HYP".to_owned(), |ap| format!("{ap:.0} m")),
                periapsis_text: format!("{:.0} m", orb.periapsis_m),
                inclination_text: format!("{:.1}°", orb.inclination_rad.to_degrees()),
                eccentricity_text: format!("{:.3}", orb.eccentricity),
            })
        };

        Self {
            visible,
            telemetry,
            speed_text,
            vertical_speed_text,
            altitude_text,
            fuel_text,
            throttle_bar_fraction,
            throttle_text,
            thrust_text,
            sas_label,
            rcs_label,
            gear_label,
            hover_label,
            orbital_readout,
            target_distance_text: None,
        }
    }
}

fn format_distance_m(distance_m: f64) -> String {
    if distance_m >= 1_000.0 {
        format!("{:.1} km", distance_m / 1_000.0)
    } else {
        format!("{distance_m:.0} m")
    }
}
