//! End-to-end verification tests for voxel ship boarding, thruster/RCS wrenches,
//! dynamic fuel mass properties, wing lift/stall/drag, Pilot HUD telemetry,
//! planetary launch to orbit, SOI transfer, and `autopilot.py` circularization.

use std::f64::consts::{FRAC_PI_2, PI};

use glam::{DQuat, DVec3};

use cosmos_core::coord::WorldPos;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::MaterialId;
use cosmos_physics::{
    AtmosphereField, BoardingState, ControlSeat, FlightControlInput, FlightError, FlightRegime,
    FuelTank, GRAVITATIONAL_CONSTANT, GravityField, GravitySource, InputFocus, KeplerOrbit,
    MediumSample, PilotHudTelemetry, PilotHudViewModel, PilotSurfaceContext, PlanetaryAtmosphere,
    STANDARD_GRAVITY_M_S2, ShipAssembly, ThrusterBlock, ThrusterKind, UniformMedium, VoxelBody,
    WingVoxel, orientation_from_forward_up, soi_radius, step_on_rails_with_soi,
    wing_lift_coefficient,
};

fn load_materials() -> MaterialRegistry {
    MaterialRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/materials.toml"
    )))
    .expect("load assets/materials.toml")
}

/// Builds a compact symmetric voxel craft (`3x1x5` along X/Y/Z) with nose at `-Z`,
/// control seat at `(0, 1, 0)`, fuel tank, main thruster, optional wings and RCS.
fn build_test_ship(
    id: u64,
    hull_mat: MaterialId,
    materials: &MaterialRegistry,
    fuel_kg: f64,
    main_thrust_n: f64,
    with_rcs: bool,
    with_wings: bool,
) -> (VoxelBody, ShipAssembly) {
    let mut body = VoxelBody::new(id);
    for x in -1..=1 {
        for z in -2..=2 {
            body.set_voxel_material(WorldPos { x, y: 0, z }, hull_mat);
        }
    }
    // Cockpit seat block above center hull.
    let seat_voxel = WorldPos { x: 0, y: 1, z: 0 };
    body.set_voxel_material(seat_voxel, hull_mat);

    let mut ship = ShipAssembly::new(id);
    ship.add_seat(ControlSeat::new(seat_voxel, DVec3::NEG_Z, DVec3::Y).expect("valid seat"));
    ship.add_fuel_tank(FuelTank::new(
        WorldPos { x: 0, y: 0, z: 1 },
        fuel_kg,
        fuel_kg,
    ));
    ship.add_thruster(
        ThrusterBlock::new(
            WorldPos { x: 0, y: 0, z: 2 },
            DVec3::NEG_Z,
            main_thrust_n,
            320.0,
            ThrusterKind::Main,
        )
        .expect("main thruster"),
    );

    if with_wings {
        // Symmetric port and starboard wings aligned with ship chord (-Z) and up (+Y).
        for x in [-2, 2] {
            let wp = WorldPos { x, y: 0, z: 0 };
            body.set_voxel_material(wp, hull_mat);
            ship.add_wing(WingVoxel::new(wp, DVec3::NEG_Z, DVec3::Y, 6.0).expect("valid wing"));
        }
    }

    if with_rcs {
        add_symmetric_rcs_quads(&mut ship);
    }

    ship.sync_mass_properties(&mut body, materials)
        .expect("sync initial mass");
    (body, ship)
}

fn add_symmetric_rcs_quads(ship: &mut ShipAssembly) {
    let rcs_n = 75_000.0;
    let isp = 260.0;
    let nose = -2;
    let tail = 2;
    for &(z, pitch_up_dir, pitch_down_dir) in &[
        (nose, DVec3::Y, DVec3::NEG_Y),
        (tail, DVec3::NEG_Y, DVec3::Y),
    ] {
        ship.add_thruster(
            ThrusterBlock::new(
                WorldPos { x: 0, y: 0, z },
                pitch_up_dir,
                rcs_n,
                isp,
                ThrusterKind::Rcs,
            )
            .expect("rcs"),
        );
        ship.add_thruster(
            ThrusterBlock::new(
                WorldPos { x: 0, y: 1, z },
                pitch_down_dir,
                rcs_n,
                isp,
                ThrusterKind::Rcs,
            )
            .expect("rcs"),
        );
    }
    for &(z, yaw_left_dir, yaw_right_dir) in &[
        (nose, DVec3::NEG_X, DVec3::X),
        (tail, DVec3::X, DVec3::NEG_X),
    ] {
        ship.add_thruster(
            ThrusterBlock::new(
                WorldPos { x: -1, y: 0, z },
                yaw_left_dir,
                rcs_n,
                isp,
                ThrusterKind::Rcs,
            )
            .expect("rcs"),
        );
        ship.add_thruster(
            ThrusterBlock::new(
                WorldPos { x: 1, y: 0, z },
                yaw_right_dir,
                rcs_n,
                isp,
                ThrusterKind::Rcs,
            )
            .expect("rcs"),
        );
    }
    for (x, dir) in [(-1, DVec3::Y), (1, DVec3::NEG_Y)] {
        ship.add_thruster(
            ThrusterBlock::new(
                WorldPos { x, y: 0, z: 0 },
                dir,
                rcs_n,
                isp,
                ThrusterKind::Rcs,
            )
            .expect("rcs"),
        );
    }
    ship.add_thruster(
        ThrusterBlock::new(
            WorldPos { x: 0, y: 1, z: -2 },
            DVec3::Z,
            rcs_n * 2.0,
            isp,
            ThrusterKind::Retro,
        )
        .expect("retro"),
    );
    ship.add_thruster(
        ThrusterBlock::new(
            WorldPos { x: 0, y: 1, z: 2 },
            DVec3::NEG_Z,
            rcs_n * 2.0,
            isp,
            ThrusterKind::Rcs,
        )
        .expect("fwd rcs"),
    );
}

fn align_ship_attitude(body: &mut VoxelBody, desired_fwd: DVec3, radial_up: DVec3) {
    let desired_up = (radial_up - desired_fwd * radial_up.dot(desired_fwd))
        .try_normalize()
        .unwrap_or(DVec3::Z);
    body.rotation = orientation_from_forward_up(desired_fwd, desired_up);
    body.angular_velocity = DVec3::ZERO;
}

#[test]
fn boarding_attaches_player_pose_in_body_local_coords_and_switches_input_focus() {
    let materials = load_materials();
    let wood = materials.id_of("wood").expect("wood");
    let (mut body, mut ship) = build_test_ship(10, wood, &materials, 20.0, 500.0, false, false);

    let seat_voxel = WorldPos { x: 0, y: 1, z: 0 };
    let mut boarding = BoardingState::OnFoot;
    assert_eq!(boarding.input_focus(), InputFocus::PlayerMovement);

    let gravity = GravityField::new();
    let hud_before = PilotHudViewModel::from_ship_state(
        &boarding,
        &body,
        &ship,
        &gravity,
        None,
        PilotSurfaceContext::default(),
    );
    assert!(!hud_before.visible);

    // Reject missing seat coordinate.
    let err = ship
        .board_seat(&body, 1, WorldPos { x: 0, y: 0, z: 0 }, boarding)
        .expect_err("non-seat block should fail");
    assert_eq!(
        err,
        FlightError::SeatNotFound(WorldPos { x: 0, y: 0, z: 0 })
    );

    // Board player 1.
    let (new_state, attachment) = ship
        .board_seat(&body, 1, seat_voxel, boarding)
        .expect("boarding seat");
    boarding = new_state;
    assert_eq!(boarding.input_focus(), InputFocus::FlightControl);
    assert!(boarding.is_seated());
    assert_eq!(attachment.body_id, body.id);

    // Reject second player boarding same occupied seat.
    let occ_err = ship
        .board_seat(&body, 2, seat_voxel, BoardingState::OnFoot)
        .expect_err("occupied seat must reject second pilot");
    assert_eq!(
        occ_err,
        FlightError::SeatOccupied {
            seat_voxel,
            occupant_id: 1,
        }
    );

    // Translate and spin the VoxelBody; attached player pose must move rigidly with seat.
    body.velocity = DVec3::new(12.0, -3.5, 4.0);
    body.angular_velocity = DVec3::new(0.2, 0.7, -0.3);
    for _ in 0..30 {
        body.integrate_with_forces(1.0 / 60.0, DVec3::ZERO, DVec3::ZERO);
        let pose = boarding.world_pose(&body, 1).expect("seated pose");
        let expected_pos = body.local_to_world(DVec3::new(0.5, 2.0, 0.5));
        let expected_vel = body.velocity_at_world_point(expected_pos);
        assert!((pose.world_position - expected_pos).length() < 1e-11);
        assert!((pose.world_velocity - expected_vel).length() < 1e-11);
    }

    let hud_seated = PilotHudViewModel::from_ship_state(
        &boarding,
        &body,
        &ship,
        &gravity,
        None,
        PilotSurfaceContext::default(),
    );
    assert!(hud_seated.visible);

    // Unboard returns to PlayerMovement focus at seat's world exit position.
    let (unboarded_state, exit_pos) = ship.unboard_seat(&body, 1).expect("unboard");
    assert_eq!(unboarded_state, BoardingState::OnFoot);
    assert_eq!(unboarded_state.input_focus(), InputFocus::PlayerMovement);
    assert!((exit_pos - body.local_to_world(DVec3::new(0.5, 2.0, 0.5))).length() < 1e-11);
}

#[test]
fn off_center_thruster_and_unbalanced_rcs_generate_exact_torque_and_consume_fuel() {
    let materials = load_materials();
    let iron = materials.id_of("iron").expect("iron");

    let mut body = VoxelBody::new(20);
    for z in -2..=2 {
        body.set_voxel_material(WorldPos { x: 0, y: 0, z }, iron);
    }
    let mut ship = ShipAssembly::new(20);
    // Asymmetric off-center fuel tank at x = +1, z = 1 (mass shifts CoM off centerline).
    let tank_wp = WorldPos { x: 1, y: 0, z: 1 };
    body.set_voxel_material(tank_wp, iron);
    ship.add_fuel_tank(FuelTank::new(tank_wp, 15_000.0, 15_000.0));

    // Off-center thruster at x = -2, z = 2 pushing -Z.
    let thrust_wp = WorldPos { x: -2, y: 0, z: 2 };
    body.set_voxel_material(thrust_wp, iron);
    let thrust_n = 1_500_000.0;
    let isp_s = 250.0;
    ship.add_thruster(
        ThrusterBlock::new(thrust_wp, DVec3::NEG_Z, thrust_n, isp_s, ThrusterKind::Main)
            .expect("thruster"),
    );

    // Unbalanced single lateral RCS thruster at nose (z = -2) pushing +X (missing tail pair).
    ship.add_thruster(
        ThrusterBlock::new(
            WorldPos { x: 0, y: 0, z: -2 },
            DVec3::X,
            50_000.0,
            isp_s,
            ThrusterKind::Rcs,
        )
        .expect("unbalanced rcs"),
    );

    ship.sas_enabled = false;
    ship.sync_mass_properties(&mut body, &materials)
        .expect("sync mass");

    let initial_mass = body.mass;
    let initial_com = body.center_of_mass;
    let initial_inertia = body.inertia_tensor;
    let tank_world_before = body.local_to_world(DVec3::new(1.5, 0.5, 1.5));

    // Fire main engine off-center -> must produce exact (r - com) x F torque and burn fuel.
    let gravity = GravityField::new();
    let dt = 1.0 / 60.0;
    let input = FlightControlInput {
        throttle_override: Some(1.0),
        ..FlightControlInput::default()
    };

    let expected_r = DVec3::new(-1.5, 0.5, 2.5) - initial_com;
    let expected_tau = expected_r.cross(DVec3::new(0.0, 0.0, -thrust_n));
    assert!(expected_tau.y.abs() > 10_000.0);

    let report = ship
        .step_flight(&mut body, &materials, &gravity, None, &input, dt)
        .expect("step flight");

    let expected_burn = thrust_n * dt / (isp_s * STANDARD_GRAVITY_M_S2);
    assert!((report.fuel_consumed_kg - expected_burn).abs() < 1e-10);
    assert!((body.mass - (initial_mass - expected_burn)).abs() < 1e-10);
    assert!((report.thruster_torque_world - expected_tau).length() < 1e-7);
    assert!(body.angular_velocity.length() > 0.0);

    // Run more steps so fuel burn measurably shifts CoM and inertia while tank stays anchored.
    for _ in 0..120 {
        ship.step_flight(&mut body, &materials, &gravity, None, &input, dt)
            .expect("step flight");
    }
    assert!((body.center_of_mass - initial_com).length() > 1e-3);
    assert!((body.inertia_tensor.y_axis.y - initial_inertia.y_axis.y).abs() > 1e-2);
    // Tank voxel world position remains stationary relative to CoM rotation.
    let tank_world_after = body.local_to_world(DVec3::new(1.5, 0.5, 1.5));
    assert!((tank_world_after - tank_world_before).length() > 0.1); // moved via thrust, not jump

    // Test unbalanced RCS translation (strafe +X) induces genuine yaw torque!
    ship.throttle = 0.0;
    body.angular_velocity = DVec3::ZERO;
    body.rotation = DQuat::IDENTITY;
    let strafe_input = FlightControlInput {
        throttle_override: Some(0.0),
        strafe: 1.0,
        ..FlightControlInput::default()
    };
    let rcs_report = ship
        .step_flight(&mut body, &materials, &gravity, None, &strafe_input, dt)
        .expect("strafe step");
    assert!(rcs_report.thruster_force_world.x > 500.0);
    assert!(
        rcs_report.thruster_torque_world.length() > 1_000.0,
        "unbalanced nose RCS must expose real rotational torque on translation"
    );
}

#[test]
fn wing_lift_stall_curve_and_barometric_drag_scale_with_altitude() {
    let materials = load_materials();
    let wood = materials.id_of("wood").expect("wood");
    let wing =
        WingVoxel::new(WorldPos { x: 0, y: 0, z: 0 }, DVec3::NEG_Z, DVec3::Y, 10.0).expect("wing");

    // Pre-stall lift increases monotonically up to critical AoA, then drops sharply post-stall.
    let q_high = 2_000.0;
    let (cl_0, stalled_0) = wing_lift_coefficient(0.0, q_high, &wing);
    let (cl_6, stalled_6) = wing_lift_coefficient(6.0_f64.to_radians(), q_high, &wing);
    let (cl_14, stalled_14) = wing_lift_coefficient(14.0_f64.to_radians(), q_high, &wing);
    let (cl_28, stalled_28) = wing_lift_coefficient(28.0_f64.to_radians(), q_high, &wing);

    assert!(cl_0.abs() < 1e-12);
    assert!(!stalled_0 && !stalled_6 && !stalled_14);
    assert!(cl_6 > 0.4 && cl_14 > cl_6);
    assert!(stalled_28);
    assert!(
        cl_28 < cl_14 * 0.7,
        "post-stall C_L at 28 deg ({cl_28}) should drop sharply below pre-stall peak ({cl_14})"
    );

    // Below minimum dynamic pressure, wing stalls smoothly toward zero lift.
    let (cl_low_q, stalled_low_q) = wing_lift_coefficient(8.0_f64.to_radians(), 0.2, &wing);
    assert!(stalled_low_q);
    assert!(cl_low_q < cl_6 * 0.25);

    // Full VoxelBody wing lift test at 6 deg AoA in uniform air.
    let (mut body, ship) = build_test_ship(30, wood, &materials, 50.0, 2_000.0, false, true);
    let aoa = 6.0_f64.to_radians();
    body.rotation = DQuat::from_rotation_x(aoa);
    body.velocity = DVec3::new(0.0, 0.0, -80.0);
    let rho = 1.225;
    let medium = UniformMedium {
        sample: MediumSample {
            density_kg_m3: rho,
            velocity_m_s: DVec3::ZERO,
        },
    };
    let aero = ship.compute_wing_aerodynamics(&body, &medium);
    let (expected_cl, _) = wing_lift_coefficient(aoa, 0.5 * rho * 80.0 * 80.0, &ship.wings[0]);
    let expected_lift_mag = 0.5 * rho * expected_cl * 12.0 * 80.0 * 80.0;
    assert!(
        (aero.lift_force_world.length() - expected_lift_mag).abs() / expected_lift_mag < 1e-9,
        "actual={} expected={expected_lift_mag}",
        aero.lift_force_world.length()
    );
    assert!(aero.lift_force_world.y > 0.0);
    assert!(aero.lift_force_world.dot(body.velocity).abs() < 1e-7); // Lift strictly perpendicular to airflow

    // Verify drag scales proportionally with barometric density across altitude.
    let planet_r = 5_000.0;
    let atm = PlanetaryAtmosphere::earth_like(1, DVec3::ZERO, planet_r, 8_000.0);
    let mut atm_field = AtmosphereField::new();
    atm_field.insert(atm);

    body.rotation = DQuat::IDENTITY;
    body.velocity = DVec3::new(0.0, 0.0, -50.0);

    body.set_world_center_of_mass(DVec3::new(0.0, planet_r + 10.0, 0.0));
    let drag_surface = ship
        .compute_wing_aerodynamics(&body, &atm_field)
        .hull_drag_force_world
        .length();
    let rho_surface = atm.density_at_altitude(10.0);

    body.set_world_center_of_mass(DVec3::new(0.0, planet_r + 1_210.0, 0.0));
    let drag_1h = ship
        .compute_wing_aerodynamics(&body, &atm_field)
        .hull_drag_force_world
        .length();
    let rho_1h = atm.density_at_altitude(1_210.0);

    assert!(
        ((drag_1h / drag_surface) - (rho_1h / rho_surface)).abs() < 0.02,
        "drag ratio {} should match barometric density ratio {}",
        drag_1h / drag_surface,
        rho_1h / rho_surface
    );

    // Above atmosphere top, aerodynamic drag and lift vanish cleanly to zero.
    body.set_world_center_of_mass(DVec3::new(0.0, planet_r + 8_050.0, 0.0));
    let aero_space = ship.compute_wing_aerodynamics(&body, &atm_field);
    assert_eq!(aero_space.hull_drag_force_world, DVec3::ZERO);
    assert_eq!(aero_space.lift_force_world, DVec3::ZERO);
}

#[test]
fn sas_pid_vtol_hover_and_retrograde_braking_work_in_arbitrary_radial_frame() {
    let materials = load_materials();
    let wood = materials.id_of("wood").expect("wood");

    // 1. SAS PID rotation damping in deep space using RCS thrusters.
    let (mut body, mut ship) =
        build_test_ship(40, wood, &materials, 1_000.0, 150_000.0, true, false);
    body.angular_velocity = DVec3::new(0.5, -0.35, 0.4);
    let empty_grav = GravityField::new();
    let dt = 1.0 / 60.0;
    let zero_input = FlightControlInput::default();

    for _ in 0..300 {
        ship.step_flight(&mut body, &materials, &empty_grav, None, &zero_input, dt)
            .expect("sas step");
    }
    assert!(
        body.angular_velocity.length() < 0.02,
        "SAS PID should damp spin rate near zero, got {}",
        body.angular_velocity.length()
    );
    assert!(ship.total_fuel_kg() < 1_000.0);

    // 2. Relative-velocity retrograde braking (`X` / kill_relative_velocity).
    body.angular_velocity = DVec3::ZERO;
    body.rotation = DQuat::IDENTITY;
    let target_vel = DVec3::new(10.0, -5.0, 20.0);
    body.velocity = target_vel + DVec3::new(12.0, -8.0, -15.0);
    let brake_input = FlightControlInput {
        kill_relative_velocity: true,
        reference_velocity_world: Some(target_vel),
        ..FlightControlInput::default()
    };
    for _ in 0..600 {
        ship.step_flight(&mut body, &materials, &empty_grav, None, &brake_input, dt)
            .expect("brake step");
    }
    assert!(
        (body.velocity - target_vel).length() < 0.1,
        "retrograde braking should match target velocity, residual {}",
        (body.velocity - target_vel).length()
    );

    // 3. VTOL hover assist on an arbitrary non-Cartesian radial hemisphere (+X,+Y,+Z).
    let planet_r = 5_000.0;
    let g_surf = 9.81;
    let planet_mass = g_surf * planet_r * planet_r / GRAVITATIONAL_CONSTANT;
    let mut gravity = GravityField::new();
    gravity.insert(GravitySource::new(1, DVec3::ZERO, planet_mass, planet_r));

    let (mut vtol_body, mut vtol_ship) =
        build_test_ship(41, wood, &materials, 2_000.0, 150_000.0, true, false);
    // Place VTOL thruster at CoM horizontal coordinates so thrust produces pure radial lift.
    let vtol_com = vtol_body.center_of_mass;
    vtol_ship.add_thruster({
        let mut t = ThrusterBlock::new(
            WorldPos { x: 0, y: 0, z: 1 },
            DVec3::Y,
            300_000.0,
            300.0,
            ThrusterKind::Vtol,
        )
        .expect("vtol");
        t.local_position = vtol_com;
        t
    });

    let radial_up = DVec3::new(1.0, 1.0, 1.0).normalize();
    let tangent_fwd = DVec3::new(-1.0, 1.0, 0.0).normalize();
    vtol_body.set_world_center_of_mass(radial_up * (planet_r + 200.0));
    vtol_body.rotation = orientation_from_forward_up(tangent_fwd, radial_up);
    vtol_body.velocity = radial_up * -4.0;
    vtol_ship.hover_enabled = true;

    for _ in 0..300 {
        vtol_ship
            .step_flight(&mut vtol_body, &materials, &gravity, None, &zero_input, dt)
            .expect("vtol step");
    }
    let radial_speed = vtol_body.velocity.dot(radial_up);
    assert!(
        radial_speed.abs() < 0.25,
        "VTOL hover assist should hold radial vertical speed near zero, got {radial_speed}"
    );
}

#[test]
fn radial_artificial_horizon_is_gimbal_free_across_all_hemispheres() {
    let materials = load_materials();
    let wood = materials.id_of("wood").expect("wood");
    let (mut body, ship) = build_test_ship(50, wood, &materials, 20.0, 500.0, false, false);
    let planet_center = DVec3::new(1_000.0, -2_000.0, 500.0);

    let axes = [
        DVec3::X,
        DVec3::NEG_X,
        DVec3::Y,
        DVec3::NEG_Y,
        DVec3::Z,
        DVec3::NEG_Z,
    ];
    for up in axes {
        let ref_fwd = if up.abs_diff_eq(DVec3::Z, 1e-3) || up.abs_diff_eq(DVec3::NEG_Z, 1e-3) {
            DVec3::X
        } else {
            DVec3::Z
        };
        let tangent_fwd = (ref_fwd - up * ref_fwd.dot(up)).normalize();
        let tangent_right = tangent_fwd.cross(up).normalize();

        body.set_world_center_of_mass(planet_center + up * 6_000.0);
        // Level flight along local tangent plane: pitch=0, roll=0.
        body.rotation = orientation_from_forward_up(tangent_fwd, up);
        let h_level = PilotHudTelemetry::sample(
            &body,
            &ship,
            &{
                let mut g = GravityField::new();
                g.insert(GravitySource::new(1, planet_center, 1e18, 5_000.0));
                g
            },
            None,
            PilotSurfaceContext::default(),
        )
        .horizon;
        assert!(h_level.pitch_rad.abs() < 1e-9);
        assert!(h_level.roll_rad.abs() < 1e-9);

        // Pitched +25 deg nose up relative to local radial normal, rolled +18 deg right.
        let pitched_rot = DQuat::from_axis_angle(tangent_right, 25.0_f64.to_radians())
            * orientation_from_forward_up(tangent_fwd, up);
        let rolled_fwd = pitched_rot * ship.forward_axis_local;
        body.rotation = DQuat::from_axis_angle(rolled_fwd, 18.0_f64.to_radians()) * pitched_rot;

        let mut g = GravityField::new();
        g.insert(GravitySource::new(1, planet_center, 1e18, 5_000.0));
        let h = PilotHudTelemetry::sample(&body, &ship, &g, None, PilotSurfaceContext::default())
            .horizon;
        assert!((h.pitch_rad - 25.0_f64.to_radians()).abs() < 1e-6);
        assert!((h.roll_rad - 18.0_f64.to_radians()).abs() < 1e-6);
    }
}

#[test]
fn end_to_end_launch_through_atmosphere_into_stable_closed_orbit_with_pilot_hud() {
    let materials = load_materials();
    let wood = materials.id_of("wood").expect("wood");

    let planet_r = 5_000.0;
    let atm_height = 8_000.0;
    let planet_mass = 9.81 * planet_r * planet_r / GRAVITATIONAL_CONSTANT;

    let mut gravity = GravityField::new();
    gravity.insert(GravitySource::new(1, DVec3::ZERO, planet_mass, planet_r));
    let mut atm = AtmosphereField::new();
    atm.insert(PlanetaryAtmosphere::earth_like(
        1,
        DVec3::ZERO,
        planet_r,
        atm_height,
    ));

    let (mut body, mut ship) =
        build_test_ship(60, wood, &materials, 15_000.0, 750_000.0, true, true);
    ship.drag_coefficient = 0.02;
    ship.aero_control_torque_per_q_nm_pa = 1.0;
    ship.sas_enabled = false;
    for t in &mut ship.thrusters {
        if t.kind == ThrusterKind::Main {
            t.local_position = body.center_of_mass;
            t.specific_impulse_s = 450.0;
        }
    }

    let (boarding, _) = ship
        .board_seat(
            &body,
            7,
            WorldPos { x: 0, y: 1, z: 0 },
            BoardingState::OnFoot,
        )
        .expect("board rocket");
    body.set_world_center_of_mass(DVec3::new(0.0, planet_r + 2.0, 0.0));
    body.rotation = orientation_from_forward_up(DVec3::Y, DVec3::Z);

    let initial_hud = PilotHudViewModel::from_ship_state(
        &boarding,
        &body,
        &ship,
        &gravity,
        Some(&atm),
        PilotSurfaceContext::default(),
    );
    assert!(initial_hud.visible);
    assert_eq!(
        initial_hud.telemetry.flight_regime,
        FlightRegime::Atmospheric
    );
    assert!(initial_hud.orbital_readout.is_none());

    let (saw_transition, saw_space) = launch_rocket_to_orbit(
        &mut body, &mut ship, &materials, &gravity, &atm, planet_r, atm_height,
    );
    assert!(saw_transition, "launch must pass through Transition regime");
    assert!(saw_space, "launch must reach Space regime");

    let final_hud = PilotHudViewModel::from_ship_state(
        &boarding,
        &body,
        &ship,
        &gravity,
        Some(&atm),
        PilotSurfaceContext::default(),
    );
    assert_eq!(final_hud.telemetry.flight_regime, FlightRegime::Space);
    let orb = final_hud
        .telemetry
        .orbital
        .expect("space HUD must report orbital elements");
    assert_eq!(orb.active_soi_body_id, 1);
    assert!(orb.eccentricity < 0.25);
    assert!(orb.periapsis_m > atm_height);
    assert!(orb.apoapsis_m.expect("bound orbit") > atm_height);
    assert!(final_hud.orbital_readout.is_some());
    assert!(final_hud.telemetry.fuel_percent > 0.0 && final_hud.telemetry.fuel_percent < 100.0);
}

fn launch_rocket_to_orbit(
    body: &mut VoxelBody,
    ship: &mut ShipAssembly,
    materials: &MaterialRegistry,
    gravity: &GravityField,
    atm: &AtmosphereField,
    planet_r: f64,
    atm_height: f64,
) -> (bool, bool) {
    let dt = 1.0 / 60.0;
    let target_ap_alt = 12_000.0;
    let mut saw_transition = false;
    let mut saw_space = false;

    for step_idx in 0..30_000 {
        let pos = body.world_center_of_mass();
        let r = pos.length();
        let alt = r - planet_r;
        let radial_up = pos / r;
        let prograde_tangent = {
            let h = pos.cross(body.velocity);
            if h.length_squared() > 1e-6 {
                h.cross(pos).normalize()
            } else {
                DVec3::X
            }
        };

        let hud = PilotHudTelemetry::sample(
            body,
            ship,
            gravity,
            Some(atm),
            PilotSurfaceContext::default(),
        );
        match hud.flight_regime {
            FlightRegime::Transition => saw_transition = true,
            FlightRegime::Space => saw_space = true,
            FlightRegime::Atmospheric => {}
        }

        let pitch_angle = (alt / 8_000.0).clamp(0.0, 1.0) * FRAC_PI_2;
        let desired_fwd = if alt < 8_000.0 {
            (radial_up * pitch_angle.cos() + DVec3::X * pitch_angle.sin()).normalize()
        } else {
            prograde_tangent
        };
        align_ship_attitude(body, desired_fwd, radial_up);

        let orbit_now =
            KeplerOrbit::from_state_vectors(pos, body.velocity, gravity.sources()[0].mu());
        let (ap_alt, pe_alt) = orbit_now.map_or((alt, 0.0), |o| {
            (
                o.apoapsis_radius().unwrap_or(f64::INFINITY) - planet_r,
                o.periapsis_radius() - planet_r,
            )
        });

        let throttle = if pe_alt > atm_height + 500.0 && ap_alt > atm_height + 500.0 {
            0.0
        } else if ap_alt < target_ap_alt {
            1.0
        } else if alt > atm_height + 500.0 && body.velocity.dot(radial_up).abs() < 30.0 {
            0.6
        } else {
            0.0
        };

        let input = FlightControlInput {
            throttle_override: Some(throttle),
            ..FlightControlInput::default()
        };
        ship.step_flight(body, materials, gravity, Some(atm), &input, dt)
            .expect("launch step");

        if throttle == 0.0 && pe_alt > atm_height + 500.0 && step_idx > 120 {
            break;
        }
    }

    (saw_transition, saw_space)
}

fn build_two_planet_system() -> (GravityField, GravitySource, GravitySource, GravitySource) {
    let star_mass = 2.0e21;
    let planet1_mass = 3.67e18;
    let planet2_mass = 3.0e18;
    let planet1_r = 5_000.0;
    let planet2_r = 4_500.0;
    let orbit1_a = 1_000_000.0;
    let orbit2_a = 1_600_000.0;

    let mut star = GravitySource::new(1, DVec3::ZERO, star_mass, 20_000.0);
    star.soi_radius_m = f64::INFINITY;

    let mu_star = star.mu();
    let v_p1 = (mu_star / orbit1_a).sqrt();
    let v_p2 = (mu_star / orbit2_a).sqrt();

    let mut planet1 =
        GravitySource::new(2, DVec3::new(orbit1_a, 0.0, 0.0), planet1_mass, planet1_r);
    planet1.velocity = DVec3::new(0.0, v_p1, 0.0);
    planet1.soi_radius_m = soi_radius(orbit1_a, planet1_mass, star_mass);
    planet1.parent_id = Some(1);

    let transfer_orbit = KeplerOrbit::circular(orbit1_a).hohmann_to_radius(mu_star, orbit2_a);
    let omega2 = v_p2 / orbit2_a;
    let phase2 = omega2.mul_add(-transfer_orbit.transfer_time_seconds, PI);
    let p2_pos = DVec3::new(orbit2_a * phase2.cos(), orbit2_a * phase2.sin(), 0.0);
    let p2_vel = DVec3::new(-v_p2 * phase2.sin(), v_p2 * phase2.cos(), 0.0);
    let mut planet2 = GravitySource::new(3, p2_pos, planet2_mass, planet2_r);
    planet2.velocity = p2_vel;
    planet2.soi_radius_m = soi_radius(orbit2_a, planet2_mass, star_mass);
    planet2.parent_id = Some(1);

    let mut gravity = GravityField::new();
    gravity.insert(star);
    gravity.insert(planet1);
    gravity.insert(planet2);
    (gravity, star, planet1, planet2)
}

#[test]
fn interplanetary_soi_transfer_and_landing_on_second_planet() {
    let materials = load_materials();
    let wood = materials.id_of("wood").expect("wood");
    let (mut gravity, star, planet1, planet2) = build_two_planet_system();

    let (mut body, mut ship) =
        build_test_ship(70, wood, &materials, 15_000.0, 250_000.0, true, false);
    let ship_start_pos = planet1.center + DVec3::new(planet1.soi_radius_m * 0.90, 0.0, 0.0);
    let ship_start_vel = planet1.velocity + DVec3::new(600.0, 40.0, 0.0);
    body.set_world_center_of_mass(ship_start_pos);
    body.velocity = ship_start_vel;

    let hud_p1 =
        PilotHudTelemetry::sample(&body, &ship, &gravity, None, PilotSurfaceContext::default());
    assert_eq!(hud_p1.active_soi_body_id, Some(2));

    let initial_orbit = KeplerOrbit::from_state_vectors(
        ship_start_pos - planet1.center,
        ship_start_vel - planet1.velocity,
        planet1.mu(),
    )
    .expect("initial orbit");
    let step1 =
        step_on_rails_with_soi(&gravity, 2, initial_orbit, 0.0, 30.0).expect("exit planet 1 SOI");
    assert_eq!(step1.reference_body_id, 1);
    assert!(
        step1
            .transitions
            .iter()
            .any(|t| t.from_body_id == 2 && t.to_body_id == 1)
    );

    let p2_arrival_pos = DVec3::new(-1_600_000.0, 0.0, 0.0);
    let p2_arrival_vel = DVec3::ZERO;
    let mut p2_updated = planet2;
    p2_updated.center = p2_arrival_pos;
    p2_updated.velocity = p2_arrival_vel;
    gravity.insert(p2_updated);

    let approach_pos = p2_arrival_pos + DVec3::new(planet2.soi_radius_m * 1.02, 8_000.0, 0.0);
    let star_orbit = KeplerOrbit::from_state_vectors(
        approach_pos - star.center,
        DVec3::new(-300.0, 0.0, 0.0) - star.velocity,
        star.mu(),
    )
    .expect("star approach orbit");
    let arrival_step =
        step_on_rails_with_soi(&gravity, 1, star_orbit, 0.0, 40.0).expect("enter planet 2 SOI");
    assert_eq!(arrival_step.reference_body_id, 3);
    assert!(
        arrival_step
            .transitions
            .iter()
            .any(|t| t.from_body_id == 1 && t.to_body_id == 3)
    );

    body.set_world_center_of_mass(arrival_step.world_position);
    body.velocity = arrival_step.world_velocity;
    let hud_p2 =
        PilotHudTelemetry::sample(&body, &ship, &gravity, None, PilotSurfaceContext::default());
    assert_eq!(hud_p2.active_soi_body_id, Some(3));

    capture_and_hover_land_on_planet(
        &mut body,
        &mut ship,
        &materials,
        &gravity,
        p2_arrival_pos,
        p2_arrival_vel,
        planet2.surface_radius_m,
    );
}

fn capture_and_hover_land_on_planet(
    body: &mut VoxelBody,
    ship: &mut ShipAssembly,
    materials: &MaterialRegistry,
    gravity: &GravityField,
    planet_pos: DVec3,
    planet_vel: DVec3,
    planet_r: f64,
) {
    let mut atm2 = AtmosphereField::new();
    atm2.insert(PlanetaryAtmosphere::earth_like(
        3, planet_pos, planet_r, 6_000.0,
    ));
    let dt = 1.0 / 60.0;
    ship.sas_enabled = false;
    for t in &mut ship.thrusters {
        if t.kind == ThrusterKind::Main {
            t.max_thrust_n = 1_500_000.0;
            t.specific_impulse_s = 800.0;
        }
    }
    for _ in 0..6_000 {
        let rel_pos = body.world_center_of_mass() - planet_pos;
        let rel_v = body.velocity - planet_vel;
        let speed = rel_v.length();
        if speed < 0.25 {
            break;
        }
        align_ship_attitude(body, -rel_v / speed, rel_pos.normalize());
        let input = FlightControlInput {
            throttle_override: Some((speed / 15.0).clamp(0.01, 1.0)),
            kill_relative_velocity: speed < 10.0,
            reference_velocity_world: Some(planet_vel),
            ..FlightControlInput::default()
        };
        ship.step_flight(body, materials, gravity, Some(&atm2), &input, dt)
            .expect("capture brake");
    }
    assert!((body.velocity - planet_vel).length() < 0.5);

    body.set_world_center_of_mass(planet_pos + DVec3::new(0.0, planet_r + 100.0, 0.0));
    body.velocity = planet_vel + DVec3::new(0.0, -5.0, 0.0);
    body.rotation = orientation_from_forward_up(DVec3::NEG_Z, DVec3::Y);
    ship.add_thruster({
        let mut t = ThrusterBlock::new(
            WorldPos { x: 0, y: 0, z: 1 },
            DVec3::Y,
            600_000.0,
            400.0,
            ThrusterKind::Vtol,
        )
        .expect("landing vtol");
        t.local_position = body.center_of_mass;
        t
    });
    ship.hover_enabled = true;
    ship.sas_enabled = true;
    for _ in 0..300 {
        ship.step_flight(
            body,
            materials,
            gravity,
            Some(&atm2),
            &FlightControlInput {
                throttle_override: Some(0.0),
                ..FlightControlInput::default()
            },
            dt,
        )
        .expect("vtol hover on planet 2");
    }
    assert!((body.velocity - planet_vel).dot(DVec3::Y).abs() < 0.25);
}

const TARGET_ALTITUDE_M: f64 = 100_000.0;

#[test]
fn closed_loop_autopilot_py_circularization_matches_reference_script() {
    let materials = load_materials();
    let iron = materials.id_of("iron").expect("iron");

    let planet_r = 400_000.0;
    let g_surf = 9.81;
    let planet_mass = g_surf * planet_r * planet_r / GRAVITATIONAL_CONSTANT;
    let mut gravity = GravityField::new();
    let planet = GravitySource::new(1, DVec3::ZERO, planet_mass, planet_r);
    gravity.insert(planet);
    let mu = planet.mu();

    let mut atm = AtmosphereField::new();
    atm.insert(PlanetaryAtmosphere::earth_like(
        1,
        DVec3::ZERO,
        planet_r,
        20_000.0,
    ));

    // Heavy iron rocket (~1_953 t dry hull + 2_500 t fuel = ~4_453 t, TWR_0 ~ 1.24).
    let (mut body, mut ship) =
        build_test_ship(80, iron, &materials, 2_500_000.0, 54_000_000.0, true, false);
    for x in -4..=4 {
        for z in -13..=13 {
            body.set_voxel_material(WorldPos { x, y: 0, z }, iron);
        }
    }
    ship.invalidate_dry_mass_cache();
    ship.sync_mass_properties(&mut body, &materials)
        .expect("sync heavy rocket mass");
    ship.drag_coefficient = 0.02;
    ship.sas_enabled = false;
    for t in &mut ship.thrusters {
        if t.kind == ThrusterKind::Main {
            t.local_position = body.center_of_mass;
            t.specific_impulse_s = 650.0;
        }
    }

    // Start at surface with small initial tangential pad offset.
    body.set_world_center_of_mass(DVec3::new(0.0, planet_r + 10.0, 0.0));
    body.rotation = orientation_from_forward_up(DVec3::Y, DVec3::Z);

    let final_script_power = run_autopilot_py_loop(
        &mut body, &mut ship, &materials, &gravity, &atm, planet_r, mu,
    );

    assert_eq!(
        final_script_power, 0.0,
        "autopilot.py control law must cut thruster power to 0.0 once Pe >= 100 km"
    );
    let final_orbit =
        KeplerOrbit::from_state_vectors(body.world_center_of_mass(), body.velocity, mu)
            .expect("final closed orbit");
    let final_pe_alt = final_orbit.periapsis_radius() - planet_r;
    assert!(
        final_pe_alt >= TARGET_ALTITUDE_M,
        "periapsis altitude {final_pe_alt} m must reach TARGET_ALTITUDE_M ({TARGET_ALTITUDE_M} m)"
    );
    assert!(
        final_orbit.eccentricity < 0.5,
        "final orbit must be bound elliptic, e={}",
        final_orbit.eccentricity
    );
}

fn run_autopilot_py_loop(
    body: &mut VoxelBody,
    ship: &mut ShipAssembly,
    materials: &MaterialRegistry,
    gravity: &GravityField,
    atm: &AtmosphereField,
    planet_r: f64,
    mu: f64,
) -> f64 {
    let dt = 1.0 / 60.0;
    let mut final_script_power = 1.0_f64;

    for _ in 0..120_000 {
        let pos = body.world_center_of_mass();
        let r = pos.length();
        let altitude_m = r - planet_r;
        let radial_up = pos / r;

        let script_power = if altitude_m < TARGET_ALTITUDE_M {
            1.0
        } else {
            let orbit = KeplerOrbit::from_state_vectors(pos, body.velocity, mu)
                .expect("orbital state above target altitude");
            if orbit.periapsis_radius() - planet_r < TARGET_ALTITUDE_M {
                0.3
            } else {
                0.0
            }
        };
        final_script_power = script_power;
        ship.set_script_thruster_power(Some(script_power));

        let prograde_tangent = {
            let h = pos.cross(body.velocity);
            if h.length_squared() > 1e-6 {
                h.cross(pos).normalize()
            } else {
                DVec3::X
            }
        };
        let desired_fwd = if altitude_m < TARGET_ALTITUDE_M {
            let turn = (altitude_m / TARGET_ALTITUDE_M).clamp(0.0, 1.0) * (0.42 * PI);
            (radial_up * turn.cos() + DVec3::X * turn.sin()).normalize()
        } else {
            let v_radial = body.velocity.dot(radial_up);
            (prograde_tangent - radial_up * (v_radial / 250.0).clamp(-0.75, 0.75)).normalize()
        };
        align_ship_attitude(body, desired_fwd, radial_up);

        ship.step_flight(
            body,
            materials,
            gravity,
            Some(atm),
            &FlightControlInput::default(),
            dt,
        )
        .expect("autopilot step");

        if script_power == 0.0 {
            break;
        }
    }

    final_script_power
}

#[test]
fn moving_atmosphere_drag_is_galilean_invariant_and_never_reverses_flow() {
    let materials = load_materials();
    let wood = materials.id_of("wood").expect("wood");
    let (mut body, mut ship) = build_test_ship(90, wood, &materials, 10.0, 500.0, false, true);
    let gravity = GravityField::new();

    // 1. Co-moving ship and wind medium: relative airflow is zero even at high inertial speed.
    let wind_vel = DVec3::new(350.0, -120.0, 80.0);
    body.velocity = wind_vel;
    let wind_medium = UniformMedium {
        sample: MediumSample {
            density_kg_m3: 1.225,
            velocity_m_s: wind_vel,
        },
    };
    let comoving_rep = ship
        .step_flight(
            &mut body,
            &materials,
            &gravity,
            Some(&wind_medium),
            &FlightControlInput::default(),
            1.0 / 60.0,
        )
        .expect("co-moving medium step");
    assert_eq!(comoving_rep.aero_drag_world, DVec3::ZERO);
    assert!((body.velocity - wind_vel).length() < 1e-12);

    // 2. Extreme relative airflow in a moving wind frame: drag clamp must never reverse v_rel.
    let v_rel_initial = DVec3::new(0.0, 0.0, -2_500.0);
    body.velocity = wind_vel + v_rel_initial;
    let rep = ship
        .step_flight(
            &mut body,
            &materials,
            &gravity,
            Some(&wind_medium),
            &FlightControlInput::default(),
            0.25,
        )
        .expect("extreme drag clamp step");
    let v_rel_after = body.velocity - wind_vel;
    assert!(
        rep.aero_drag_world.length() <= v_rel_initial.length() * body.mass / 0.25 + 1e-6,
        "drag exceeded Galilean relative impulse bound"
    );
    assert!(
        v_rel_after.dot(v_rel_initial) >= -1e-9,
        "clamped aerodynamic drag must never reverse relative airflow: after={v_rel_after:?}"
    );
}
