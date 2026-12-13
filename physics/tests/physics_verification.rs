//! Comprehensive physics verification suite covering mass/inertia properties,
//! gyroscopic/Dzhanibekov dynamics, spherical gravity, radial buoyancy and drag,
//! rotated voxel collisions, BFS-verified voxel fracture, and Kepler/SOI orbits.

use std::collections::VecDeque;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use glam::{DQuat, DVec3};
use proptest::prelude::*;
use rustc_hash::FxHashSet;

use cosmos_core::coord::WorldPos;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::{
    DEFAULT_TEMPERATURE_KELVIN, MaterialId, STANDARD_ATMOSPHERE_PASCAL, Voxel,
};
use cosmos_physics::{
    BodyRegistry, CollisionMaterial, GRAVITATIONAL_CONSTANT, GravityField, GravitySource,
    KeplerOrbit, MediumSample, MediumSampler, OnRailsConfig, OrbitalMode, PhysicsStep,
    UniformMedium, VoxelBody, VoxelWorldMedium, accumulate_chunks_mass, obb_sat_overlap,
    point_mass_inertia, resolve_body_vs_body_impulses, soi_radius, step_on_rails_with_soi,
    update_orbital_mode, voxel_self_inertia,
};
use cosmos_voxel::VoxelWorld;

#[allow(clippy::cast_precision_loss)]
fn wp_center(wp: WorldPos) -> DVec3 {
    DVec3::new(wp.x as f64 + 0.5, wp.y as f64 + 0.5, wp.z as f64 + 0.5)
}

fn load_materials() -> MaterialRegistry {
    MaterialRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/materials.toml"
    )))
    .expect("load assets/materials.toml")
}

fn build_box_body(
    id: u64,
    dims: (i64, i64, i64),
    material: MaterialId,
    materials: &MaterialRegistry,
) -> VoxelBody {
    let mut body = VoxelBody::new(id);
    for x in 0..dims.0 {
        for y in 0..dims.1 {
            for z in 0..dims.2 {
                body.set_voxel_material(WorldPos { x, y, z }, material);
            }
        }
    }
    body.recompute_mass_properties(materials);
    body
}

/// Independent reference BFS over 6-connected occupied voxels for validating `UnionFind`.
fn reference_bfs_components(voxels: &[WorldPos]) -> Vec<FxHashSet<WorldPos>> {
    let set: FxHashSet<WorldPos> = voxels.iter().copied().collect();
    let mut visited = FxHashSet::default();
    let mut components = Vec::new();

    for &start in voxels {
        if !visited.insert(start) {
            continue;
        }
        let mut comp = FxHashSet::default();
        let mut queue = VecDeque::new();
        comp.insert(start);
        queue.push_back(start);

        while let Some(curr) = queue.pop_front() {
            let neighbors = [
                WorldPos {
                    x: curr.x + 1,
                    y: curr.y,
                    z: curr.z,
                },
                WorldPos {
                    x: curr.x - 1,
                    y: curr.y,
                    z: curr.z,
                },
                WorldPos {
                    x: curr.x,
                    y: curr.y + 1,
                    z: curr.z,
                },
                WorldPos {
                    x: curr.x,
                    y: curr.y - 1,
                    z: curr.z,
                },
                WorldPos {
                    x: curr.x,
                    y: curr.y,
                    z: curr.z + 1,
                },
                WorldPos {
                    x: curr.x,
                    y: curr.y,
                    z: curr.z - 1,
                },
            ];
            for nb in neighbors {
                if set.contains(&nb) && visited.insert(nb) {
                    comp.insert(nb);
                    queue.push_back(nb);
                }
            }
        }
        components.push(comp);
    }

    components
}

// ============================================================================
// 1. Gyroscopic & Dzhanibekov dynamics + rotation about CoM
// ============================================================================

#[test]
fn dzhanibekov_intermediate_axis_flip_conserves_angular_momentum_and_energy() {
    let materials = load_materials();
    let iron = materials.id_of("iron").expect("iron");

    // Distinct principal inertias: a=2, b=5, c=9 -> I_z < I_y < I_x (Y is intermediate axis).
    let mut body = build_box_body(1, (2, 5, 9), iron, &materials);
    let ix = body.inertia_tensor.x_axis.x;
    let iy = body.inertia_tensor.y_axis.y;
    let iz = body.inertia_tensor.z_axis.z;
    assert!(iz < iy && iy < ix, "expected I_z < I_y < I_x");

    // Spin rapidly around unstable intermediate axis (Y) with small perturbation along X.
    body.angular_velocity = DVec3::new(0.08, 6.0, 0.0);

    let initial_l = body.angular_momentum_world();
    let initial_ke = body.kinetic_energy();
    let initial_com = body.world_center_of_mass();

    let mut min_y_alignment = 1.0_f64;
    let dt = 1.0 / 60.0;
    for _ in 0..900 {
        body.integrate_with_forces(dt, DVec3::ZERO, DVec3::ZERO);
        let body_y_world = body.rotation * DVec3::Y;
        min_y_alignment = min_y_alignment.min(body_y_world.y);
    }

    let final_l = body.angular_momentum_world();
    let final_ke = body.kinetic_energy();

    // Intermediate axis must flip through the opposite hemisphere (Dzhanibekov effect).
    assert!(
        min_y_alignment < -0.7,
        "expected Dzhanibekov intermediate-axis flip, min alignment was {min_y_alignment}"
    );
    assert!(
        (final_l - initial_l).length() / initial_l.length() < 1e-11,
        "angular momentum drifted: initial={initial_l:?} final={final_l:?}"
    );
    assert!(
        (final_ke - initial_ke).abs() / initial_ke < 5e-6,
        "rotational kinetic energy drifted: initial={initial_ke} final={final_ke}"
    );
    assert!(
        (body.world_center_of_mass() - initial_com).length() < 1e-12,
        "torque-free rotation must not shift center of mass"
    );
}

#[test]
fn asymmetric_body_rotates_strictly_about_center_of_mass() {
    let materials = load_materials();
    let stone = materials.id_of("stone").expect("stone");

    // L-shaped body whose CoM is far from (0, 0, 0).
    let mut body = VoxelBody::new(2);
    for x in 10..15 {
        body.set_voxel_material(WorldPos { x, y: 0, z: 0 }, stone);
    }
    for y in 1..6 {
        body.set_voxel_material(WorldPos { x: 10, y, z: 0 }, stone);
    }
    body.recompute_mass_properties(&materials);
    let com_start = body.world_center_of_mass();
    assert!(com_start.x > 10.5 && com_start.y > 1.0);

    body.angular_velocity = DVec3::new(0.0, 0.0, 2.5);
    let origin_local_start = body.local_to_world(DVec3::new(10.5, 0.5, 0.5));
    let r_start = (origin_local_start - com_start).length();

    for _ in 0..120 {
        body.integrate_with_forces(1.0 / 60.0, DVec3::ZERO, DVec3::ZERO);
        let com_now = body.world_center_of_mass();
        assert!((com_now - com_start).length() < 1e-12);
        let corner_now = body.local_to_world(DVec3::new(10.5, 0.5, 0.5));
        assert!(((corner_now - com_now).length() - r_start).abs() < 1e-11);
    }
}

#[test]
fn constant_external_torque_changes_angular_momentum_exactly() {
    let materials = load_materials();
    let iron = materials.id_of("iron").expect("iron");
    let mut body = build_box_body(3, (2, 3, 4), iron, &materials);

    let torque = DVec3::new(150.0, -80.0, 45.0);
    let dt = 1.0 / 60.0;
    let steps = 180;
    let initial_l = body.angular_momentum_world();

    for _ in 0..steps {
        body.integrate_with_forces(dt, DVec3::ZERO, torque);
    }

    let expected_l = initial_l + torque * (f64::from(steps) * dt);
    let final_l = body.angular_momentum_world();
    assert!((final_l - expected_l).length() / expected_l.length() < 1e-11);
}

// ============================================================================
// 2. Spherical radial gravity, radial buoyancy, and quadratic drag
// ============================================================================

#[test]
fn spherical_gravity_is_radial_in_all_directions() {
    let planet_center = DVec3::new(1000.0, -2000.0, 500.0);
    let radius = 5_000.0;
    let target_g = 9.81;
    let planet_mass = target_g * radius * radius / GRAVITATIONAL_CONSTANT;

    let mut field = GravityField::new();
    field.insert(GravitySource::new(1, planet_center, planet_mass, radius));

    let directions = [
        DVec3::X,
        DVec3::NEG_X,
        DVec3::Y,
        DVec3::NEG_Y,
        DVec3::Z,
        DVec3::NEG_Z,
        DVec3::new(1.0, 1.0, 1.0).normalize(),
        DVec3::new(-2.0, 3.0, -5.0).normalize(),
    ];

    for dir in directions {
        let pos = planet_center + dir * radius;
        let acc = field.acceleration_at(pos);
        assert!(
            (acc.length() - target_g).abs() < 1e-9,
            "gravity magnitude mismatch at dir={dir:?}: {}",
            acc.length()
        );
        let alignment = acc.normalize().dot(-dir);
        assert!(
            alignment > 1.0 - 1e-12,
            "gravity must point radially inward at dir={dir:?}, alignment={alignment}"
        );
    }
}

#[test]
fn radial_buoyancy_lifts_wood_and_sinks_iron_in_arbitrary_radial_direction() {
    let materials = load_materials();
    let wood = materials.id_of("wood").expect("wood");
    let iron = materials.id_of("iron").expect("iron");
    let water = materials.id_of("water").expect("water");
    let water_density = f64::from(materials[water].density);

    // Planet centered far away along a non-Cartesian diagonal so "up" is diagonal!
    let radial_up = DVec3::new(1.0, 0.0, 0.0);
    let radius = 5_000.0;
    let planet_center = DVec3::new(-radius, 0.0, 0.0);
    let planet_mass = 9.81 * radius * radius / GRAVITATIONAL_CONSTANT;
    let mut field = GravityField::new();
    field.insert(GravitySource::new(1, planet_center, planet_mass, radius));

    // Fill a voxel world with water (`fluid_level = 255`) around (0, 0, 0).
    let mut world = VoxelWorld::new();
    for x in -2..=2 {
        for y in -2..=2 {
            for z in -2..=2 {
                let v = Voxel::new(
                    0,
                    water,
                    255,
                    DEFAULT_TEMPERATURE_KELVIN,
                    STANDARD_ATMOSPHERE_PASCAL,
                );
                world.set_voxel(WorldPos { x, y, z }, v);
            }
        }
    }
    let medium = VoxelWorldMedium::new(&world, &materials, DVec3::ZERO);

    let mut wood_body = build_box_body(10, (1, 1, 1), wood, &materials);
    let mut iron_body = build_box_body(11, (1, 1, 1), iron, &materials);

    let (wood_buoy, _) = wood_body.compute_buoyancy_force_and_torque(&field, &medium);
    let g_here = field.acceleration_at(wood_body.world_center_of_mass());
    assert!(
        water_density
            .mul_add(-g_here.length(), wood_buoy.length())
            .abs()
            / wood_buoy.length()
            < 1e-6
    );
    assert!(wood_buoy.normalize().dot(radial_up) > 1.0 - 1e-6);

    wood_body.integrate_in_gravity_and_medium(1.0 / 60.0, &field, Some(&medium));
    iron_body.integrate_in_gravity_and_medium(1.0 / 60.0, &field, Some(&medium));

    // Wood is less dense than water -> accelerates radially outward (+X).
    assert!(
        wood_body.velocity.dot(radial_up) > 0.0,
        "wood should float radially outward, vel={:?}",
        wood_body.velocity
    );
    // Iron is denser than water -> accelerates radially inward (-X).
    assert!(
        iron_body.velocity.dot(radial_up) < 0.0,
        "iron should sink radially inward, vel={:?}",
        iron_body.velocity
    );
}

#[test]
fn voxel_world_medium_samples_gas_and_plasma_with_exact_si_scaling() {
    let materials = load_materials();
    let air = materials.id_of("air").expect("air");
    let plasma = materials.id_of("solar_plasma").expect("solar_plasma");
    let air_rho = f64::from(materials[air].density);
    let plasma_rho = f64::from(materials[plasma].density);

    let mut world = VoxelWorld::new();
    world.set_voxel(
        WorldPos { x: 1, y: 0, z: 0 },
        Voxel::new(
            0,
            air,
            255,
            DEFAULT_TEMPERATURE_KELVIN,
            STANDARD_ATMOSPHERE_PASCAL,
        ),
    );
    world.set_voxel(
        WorldPos { x: 2, y: 0, z: 0 },
        Voxel::new(0, plasma, 128, 3000.0, STANDARD_ATMOSPHERE_PASCAL),
    );

    let medium = VoxelWorldMedium::new(&world, &materials, DVec3::new(3.0, 0.0, 0.0));
    let s_air = medium.sample_medium(DVec3::new(1.5, 0.5, 0.5));
    let s_plasma = medium.sample_medium(DVec3::new(2.5, 0.5, 0.5));
    let s_vac = medium.sample_medium(DVec3::new(5.5, 0.5, 0.5));

    let expected_air = 2.0 * air_rho;
    let expected_plasma = plasma_rho * (256.0 / 255.0);
    assert!((s_air.density_kg_m3 - expected_air).abs() < 1e-12);
    assert_eq!(s_air.velocity_m_s, DVec3::new(3.0, 0.0, 0.0));
    assert!((s_plasma.density_kg_m3 - expected_plasma).abs() < 1e-12);
    assert_eq!(s_vac, MediumSample::VACUUM);
}

#[test]
fn quadratic_medium_drag_matches_analytical_projected_area() {
    let materials = load_materials();
    let stone = materials.id_of("stone").expect("stone");

    let rho = 1.225_f64;
    let cd = 1.0_f64;
    let medium = UniformMedium {
        sample: MediumSample {
            density_kg_m3: rho,
            velocity_m_s: DVec3::ZERO,
        },
    };

    // 2x3x4 prism moving along +X has projected area 3 * 4 = 12 m².
    let mut prism = build_box_body(1, (2, 3, 4), stone, &materials);
    prism.velocity = DVec3::new(10.0, 0.0, 0.0);
    let (drag_10, torque_10) = prism.compute_drag_force_and_torque(&medium, cd);
    let expected_10 = -0.5 * rho * cd * 12.0 * 10.0 * 10.0;
    assert!((drag_10.x - expected_10).abs() < 1e-9);
    assert!(drag_10.y.abs() < 1e-9 && drag_10.z.abs() < 1e-9);
    assert!(torque_10.length() < 1e-9);

    // Doubling speed quadruples quadratic drag.
    prism.velocity = DVec3::new(20.0, 0.0, 0.0);
    let (drag_20, _) = prism.compute_drag_force_and_torque(&medium, cd);
    assert!((drag_20.x / drag_10.x - 4.0).abs() < 1e-12);

    // Unit cube rotated 45 deg around Z moving along +X has projected area sqrt(2).
    let mut cube = build_box_body(2, (1, 1, 1), stone, &materials);
    cube.rotation = DQuat::from_rotation_z(FRAC_PI_4);
    cube.velocity = DVec3::new(10.0, 0.0, 0.0);
    let (drag_rot, _) = cube.compute_drag_force_and_torque(&medium, cd);
    let expected_rot = -0.5 * rho * cd * 2.0_f64.sqrt() * 100.0;
    assert!((drag_rot.x - expected_rot).abs() < 1e-9);
}

// ============================================================================
// 3. Rotated voxel collision detection & momentum-conserving impulse resolution
// ============================================================================

#[test]
fn rotated_obb_distinguishes_near_miss_from_hit() {
    let materials = load_materials();
    let stone = materials.id_of("stone").expect("stone");

    // 6x1x1 bar rotated 45 deg around Z.
    let mut bar = build_box_body(1, (6, 1, 1), stone, &materials);
    bar.set_world_center_of_mass(DVec3::ZERO);
    bar.rotation = DQuat::from_rotation_z(FRAC_PI_4);

    // A cube placed in the empty corner of the bar's world AABB (2.0, -2.0, 0.0):
    // AABBs overlap, but rotated OBBs do NOT!
    let mut probe = build_box_body(2, (1, 1, 1), stone, &materials);
    probe.set_world_center_of_mass(DVec3::new(2.0, -2.0, 0.0));

    assert!(bar.aabb().unwrap().intersects(probe.aabb().unwrap()));
    assert!(obb_sat_overlap(bar.obb().unwrap(), probe.obb().unwrap()).is_none());
    assert_eq!(bar.detect_contacts_with(&probe).len(), 0);

    // Placing probe on the rotated bar's diagonal (1.5, 1.5, 0.0) hits!
    probe.set_world_center_of_mass(DVec3::new(1.5, 1.5, 0.0));
    assert!(obb_sat_overlap(bar.obb().unwrap(), probe.obb().unwrap()).is_some());
    assert_ne!(bar.detect_contacts_with(&probe).len(), 0);
}

#[test]
fn rotated_body_vs_world_floor_generates_spin_and_bounces() {
    let materials = load_materials();
    let stone = materials.id_of("stone").expect("stone");

    let mut world = VoxelWorld::new();
    for x in -4..=4 {
        for z in -4..=4 {
            world.set_voxel(WorldPos { x, y: -1, z }, Voxel::solid(stone));
        }
    }

    // 2x1x1 plank rotated 30 degrees around Z so one end dips into the y=0 floor plane.
    let mut plank = build_box_body(1, (2, 1, 1), stone, &materials);
    plank.rotation = DQuat::from_rotation_z(PI / 6.0);
    // Lowest corner of 2x1x1 box rotated 30 deg has y_min = -(1.0 * sin30 + 0.5 * cos30) = -0.933.
    plank.set_world_center_of_mass(DVec3::new(0.0, 0.85, 0.0));
    plank.velocity = DVec3::new(0.0, -5.0, 0.0);

    let contacts = plank.detect_contacts_with_world(&world);
    assert!(
        !contacts.is_empty(),
        "expected rotated corner contact with world floor"
    );

    let reports = plank.resolve_collision_with_world(
        &world,
        CollisionMaterial {
            restitution: 0.5,
            static_friction: 0.3,
            dynamic_friction: 0.2,
            impact_duration_seconds: 1.0 / 60.0,
        },
    );
    assert_ne!(reports.len(), 0);
    assert!(reports[0].normal_impulse_ns > 0.0);
    // Off-center corner impact must impart angular velocity around Z and reduce downward speed.
    assert!(plank.velocity.y > -5.0);
    assert!(plank.angular_velocity.z.abs() > 0.1);
}

#[test]
fn flat_2x2x2_cube_vs_world_floor_bounces_without_spurious_spin() {
    let materials = load_materials();
    let stone = materials.id_of("stone").expect("stone");

    let mut world = VoxelWorld::new();
    for x in -2..=4 {
        for z in -2..=4 {
            world.set_voxel(WorldPos { x, y: -1, z }, Voxel::solid(stone));
        }
    }

    let mut cube = build_box_body(1, (2, 2, 2), stone, &materials);
    cube.set_world_center_of_mass(DVec3::new(1.0, 0.95, 1.0));
    cube.velocity = DVec3::new(0.0, -4.0, 0.0);

    let reports = cube.resolve_collision_with_world(
        &world,
        CollisionMaterial {
            restitution: 1.0,
            static_friction: 0.0,
            dynamic_friction: 0.0,
            impact_duration_seconds: 1.0 / 60.0,
        },
    );
    assert_eq!(reports.len(), 4);
    assert!((cube.velocity.y - 4.0).abs() < 1e-6);
    assert!(cube.angular_velocity.length() < 1e-6);
}

#[test]
fn body_vs_body_elastic_and_frictional_collisions_conserve_momentum() {
    let materials = load_materials();
    let stone = materials.id_of("stone").expect("stone");
    let iron = materials.id_of("iron").expect("iron");

    let mut body_a = build_box_body(1, (2, 1, 1), stone, &materials);
    let mut body_b = build_box_body(2, (1, 2, 1), iron, &materials);

    body_a.rotation = DQuat::from_rotation_z(0.35);
    body_b.rotation = DQuat::from_rotation_y(-0.25);
    body_a.set_world_center_of_mass(DVec3::new(0.0, 0.0, 0.0));
    body_b.set_world_center_of_mass(DVec3::new(1.3, 0.25, 0.0));
    body_a.velocity = DVec3::new(4.0, 1.5, -0.5);
    body_b.velocity = DVec3::new(-2.0, -0.5, 0.3);
    body_a.angular_velocity = DVec3::new(0.2, -0.4, 0.8);
    body_b.angular_velocity = DVec3::new(-0.3, 0.5, -0.1);

    let origin = DVec3::new(-7.0, 3.0, 11.0);
    let p_before = body_a.linear_momentum() + body_b.linear_momentum();
    let l_before =
        body_a.total_angular_momentum_about(origin) + body_b.total_angular_momentum_about(origin);
    let ke_before = body_a.kinetic_energy() + body_b.kinetic_energy();
    let sys_com_before = (body_a.world_center_of_mass() * body_a.mass
        + body_b.world_center_of_mass() * body_b.mass)
        / (body_a.mass + body_b.mass);

    let mat = CollisionMaterial {
        restitution: 0.7,
        static_friction: 0.6,
        dynamic_friction: 0.4,
        impact_duration_seconds: 1.0 / 60.0,
    };

    // Pure velocity impulse resolution conserves both P and L about any origin to machine precision.
    let mut a_imp = body_a.clone();
    let mut b_imp = body_b.clone();
    let contacts = a_imp.detect_contacts_with(&b_imp);
    assert_ne!(contacts.len(), 0);
    let imp_reports = resolve_body_vs_body_impulses(&mut a_imp, &mut b_imp, &contacts, mat);
    assert_ne!(imp_reports.len(), 0);

    let p_imp = a_imp.linear_momentum() + b_imp.linear_momentum();
    let l_imp =
        a_imp.total_angular_momentum_about(origin) + b_imp.total_angular_momentum_about(origin);
    let ke_imp = a_imp.kinetic_energy() + b_imp.kinetic_energy();

    assert!(
        (p_imp - p_before).length() / p_before.length() < 1e-12,
        "linear momentum violated"
    );
    assert!(
        (l_imp - l_before).length() / l_before.length() < 1e-12,
        "angular momentum violated"
    );
    assert!(ke_imp <= ke_before + 1e-9, "collision created energy");
    assert!(imp_reports.iter().any(|r| r.tangent_impulse_ns > 0.0));

    // Full resolution with depenetration also conserves linear momentum and system center of mass.
    let reports = body_a.resolve_collision_with_material(&mut body_b, mat);
    assert_ne!(reports.len(), 0);
    let p_after = body_a.linear_momentum() + body_b.linear_momentum();
    let sys_com_after = (body_a.world_center_of_mass() * body_a.mass
        + body_b.world_center_of_mass() * body_b.mass)
        / (body_a.mass + body_b.mass);
    assert!((p_after - p_before).length() / p_before.length() < 1e-12);
    assert!((sys_com_after - sys_com_before).length() < 1e-12);
}

#[test]
fn registry_step_collisions_is_deterministic_across_thread_counts() {
    let materials = load_materials();
    let stone = materials.id_of("stone").expect("stone");

    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        pool.install(|| {
            let mut reg = BodyRegistry::new();
            for i in 0..4u32 {
                let mut b = build_box_body(u64::from(i) + 1, (1, 1, 1), stone, &materials);
                b.set_world_center_of_mass(DVec3::new(f64::from(i) * 0.9, 0.0, 0.0));
                b.velocity = DVec3::new(if i % 2 == 0 { 2.0 } else { -2.0 }, 0.0, 0.0);
                reg.insert(b);
            }
            reg.step_collisions(None, CollisionMaterial::default());
            reg.sorted_ids()
                .into_iter()
                .map(|id| {
                    let b = reg.get(id).unwrap();
                    (
                        b.position.x.to_bits(),
                        b.velocity.x.to_bits(),
                        b.angular_velocity.z.to_bits(),
                    )
                })
                .collect::<Vec<_>>()
        })
    };

    assert_eq!(run(1), run(4));
}

// ============================================================================
// 4. Structural fracture & connected-component splitting
// ============================================================================

#[test]
fn fracture_connectivity_spans_chunk_boundaries_and_rejects_diagonals() {
    let materials = load_materials();
    let stone = materials.id_of("stone").expect("stone");

    let mut body = VoxelBody::new(1);
    // Two voxels touching across chunk 0 -> chunk 1 boundary (x=31 and x=32): 1 component.
    body.set_voxel_material(WorldPos { x: 31, y: 0, z: 0 }, stone);
    body.set_voxel_material(WorldPos { x: 32, y: 0, z: 0 }, stone);
    // Diagonal voxel in the same chunk (x=30, y=1, z=0): NOT 6-connected -> separate component!
    body.set_voxel_material(WorldPos { x: 30, y: 1, z: 0 }, stone);
    body.recompute_mass_properties(&materials);

    let comps = body.fracture_components();
    assert_eq!(comps.len(), 2);
    assert_eq!(comps[0].len(), 2);
    assert_eq!(comps[1].len(), 1);
}

#[test]
fn split_disconnected_conserves_mass_momentum_angular_momentum_energy_and_positions() {
    let materials = load_materials();
    let stone = materials.id_of("stone").expect("stone");
    let iron = materials.id_of("iron").expect("iron");

    // Two disconnected multi-chunk arms on one spinning, translating, arbitrarily rotated body.
    let mut parent = VoxelBody::new(10);
    for x in 0..4 {
        parent.set_voxel_material(WorldPos { x, y: 0, z: 0 }, stone);
    }
    for x in 30..35 {
        parent.set_voxel_material(WorldPos { x, y: 2, z: -1 }, iron);
    }
    parent.recompute_mass_properties(&materials);
    parent.rotation = DQuat::from_euler(glam::EulerRot::XYZ, 0.4, -0.7, 1.1).normalize();
    parent.set_world_center_of_mass(DVec3::new(100.0, -50.0, 25.0));
    parent.velocity = DVec3::new(12.0, -4.5, 3.0);
    parent.angular_velocity = DVec3::new(0.6, -1.2, 0.9);

    let origin = DVec3::new(10.0, 20.0, -30.0);
    let parent_mass = parent.mass;
    let parent_p = parent.linear_momentum();
    let parent_l = parent.total_angular_momentum_about(origin);
    let parent_ke = parent.kinetic_energy();

    let voxel_world_before: Vec<(WorldPos, DVec3)> = parent
        .occupied_voxels_morton()
        .into_iter()
        .map(|wp| (wp, parent.local_to_world(wp_center(wp))))
        .collect();

    let mut next_id = 100;
    let children = parent.split_disconnected(&materials, &mut next_id);
    assert_eq!(children.len(), 2);

    let total_mass: f64 = children.iter().map(|c| c.mass).sum();
    let total_p: DVec3 = children.iter().map(VoxelBody::linear_momentum).sum();
    let total_l: DVec3 = children
        .iter()
        .map(|c| c.total_angular_momentum_about(origin))
        .sum();
    let total_ke: f64 = children.iter().map(VoxelBody::kinetic_energy).sum();

    assert!((total_mass - parent_mass).abs() < 1e-12);
    assert!((total_p - parent_p).length() / parent_p.length() < 1e-12);
    assert!((total_l - parent_l).length() / parent_l.length() < 1e-12);
    assert!((total_ke - parent_ke).abs() / parent_ke < 1e-12);

    // Every voxel stays in the exact same world position across the split.
    for (wp, expected_w) in voxel_world_before {
        let child = children
            .iter()
            .find(|c| c.has_solid_voxel(wp))
            .expect("voxel present in a child");
        let actual_w = child.local_to_world(wp_center(wp));
        assert!((actual_w - expected_w).length() < 1e-11);
    }
}

#[test]
fn impact_stress_fractures_bridge_and_conserves_total_momentum() {
    let materials = load_materials();
    let stone = materials.id_of("stone").expect("stone");
    let strength = f64::from(
        materials[stone]
            .compressive_strength
            .max(materials[stone].tensile_strength),
    );

    // 5-voxel bridge along X; hitting the center (x=2) splits it into 2 halves + 1 debris voxel.
    let mut bridge = build_box_body(1, (5, 1, 1), stone, &materials);
    bridge.velocity = DVec3::new(3.0, -1.0, 2.0);
    bridge.angular_velocity = DVec3::new(0.1, 0.7, -0.3);

    let impact_voxel = WorldPos { x: 2, y: 0, z: 0 };
    let mut next_id = 50;

    // Below strength threshold -> no fracture.
    assert!(
        bridge
            .fracture_under_impact(impact_voxel, strength * 0.5, &materials, &mut next_id)
            .is_empty()
    );

    // Above strength threshold -> splits into left arm (2), right arm (2), and center debris (1).
    let origin = DVec3::ZERO;
    let p_before = bridge.linear_momentum();
    let l_before = bridge.total_angular_momentum_about(origin);
    let m_before = bridge.mass;

    let fragments =
        bridge.fracture_under_impact(impact_voxel, strength * 1.5, &materials, &mut next_id);
    assert_eq!(fragments.len(), 3);

    let m_after: f64 = fragments.iter().map(|f| f.mass).sum();
    let p_after: DVec3 = fragments.iter().map(VoxelBody::linear_momentum).sum();
    let l_after: DVec3 = fragments
        .iter()
        .map(|f| f.total_angular_momentum_about(origin))
        .sum();

    assert!((m_after - m_before).abs() < 1e-12);
    assert!((p_after - p_before).length() < 1e-11);
    assert!((l_after - l_before).length() < 1e-11);
}

// ============================================================================
// 5. Keplerian propagation, numerical-vs-analytic comparison, on-rails, & SOI
// ============================================================================

#[test]
fn kepler_elliptic_and_hyperbolic_conserve_energy_and_angular_momentum() {
    let mu = 3.986_004_418e14_f64; // Earth mu in SI (m^3/s^2)

    let orbits = [
        // Circular equatorial
        KeplerOrbit::circular(7_000_000.0),
        // High-eccentricity inclined elliptic orbit
        KeplerOrbit {
            semi_major_axis: 15_000_000.0,
            eccentricity: 0.75,
            inclination: 0.8,
            longitude_ascending: 1.2,
            argument_periapsis: 2.4,
            mean_anomaly_epoch: 0.5,
        },
        // Retrograde equatorial elliptic
        KeplerOrbit {
            semi_major_axis: 9_000_000.0,
            eccentricity: 0.3,
            inclination: PI,
            longitude_ascending: 0.0,
            argument_periapsis: 1.1,
            mean_anomaly_epoch: 2.0,
        },
        // Hyperbolic flyby
        KeplerOrbit {
            semi_major_axis: -12_000_000.0,
            eccentricity: 1.6,
            inclination: 0.4,
            longitude_ascending: 0.9,
            argument_periapsis: 1.7,
            mean_anomaly_epoch: -0.8,
        },
    ];

    for orbit in orbits {
        let expected_energy = orbit.specific_energy(mu);
        let expected_h_mag = orbit.specific_angular_momentum_mag(mu);
        let (r0, v0) = orbit.propagate(mu, 0.0).expect("propagate epoch");
        let h0 = r0.cross(v0);

        let dt_samples = [0.0, 120.0, 1_500.0, 5_000.0, -800.0];
        for dt in dt_samples {
            let (r, v) = orbit.propagate(mu, dt).expect("propagate dt");
            let energy = 0.5_f64.mul_add(v.length_squared(), -(mu / r.length()));
            let h = r.cross(v);

            assert!(
                (energy - expected_energy).abs() / expected_energy.abs() < 1e-11,
                "energy drift at dt={dt}: got={energy} expected={expected_energy}"
            );
            assert!(
                (h - h0).length() / expected_h_mag < 1e-11,
                "angular momentum vector drift at dt={dt}"
            );

            // Round-trip state -> elements -> state at epoch 0 recovers (r, v).
            let fitted = KeplerOrbit::from_state_vectors(r, v, mu).expect("fit elements");
            let (r_rt, v_rt) = fitted.propagate(mu, 0.0).expect("re-propagate");
            assert!((r_rt - r).length() / r.length() < 1e-10);
            assert!((v_rt - v).length() / v.length() < 1e-10);
        }
    }
}

#[test]
fn numerical_nbody_orbit_matches_analytic_kepler_propagation() {
    let materials = load_materials();
    let iron = materials.id_of("iron").expect("iron");

    let planet_mass = 5.0e20_f64;
    let planet_radius = 5_000.0;
    let mut field = GravityField::new();
    field.insert(GravitySource::new(
        1,
        DVec3::ZERO,
        planet_mass,
        planet_radius,
    ));
    let mu = field.get(1).unwrap().mu();

    let orbit = KeplerOrbit {
        semi_major_axis: 12_000.0,
        eccentricity: 0.25,
        inclination: 0.35,
        longitude_ascending: 0.4,
        argument_periapsis: 0.8,
        mean_anomaly_epoch: 0.0,
    };
    let period = orbit.orbital_period(mu).expect("elliptic period");
    let (r0, v0) = orbit.propagate(mu, 0.0).expect("initial state");

    let mut sat = build_box_body(1, (1, 1, 1), iron, &materials);
    sat.set_world_center_of_mass(r0);
    sat.velocity = v0;

    // Integrate one full orbital period at 60 Hz using active spherical gravity.
    let dt = 1.0 / 60.0;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let steps = (period / dt).round() as u32;
    let actual_t = f64::from(steps) * dt;
    for _ in 0..steps {
        sat.integrate_in_gravity_and_medium(dt, &field, None);
    }

    let (r_analytic, v_analytic) = orbit.propagate(mu, actual_t).expect("analytic end");
    let pos_rel_err = (sat.world_center_of_mass() - r_analytic).length() / orbit.semi_major_axis;
    let vel_rel_err = (sat.velocity - v_analytic).length() / v_analytic.length();

    assert!(
        pos_rel_err < 2e-3,
        "numerical vs analytic position rel error too high: {pos_rel_err}"
    );
    assert!(
        vel_rel_err < 2e-3,
        "numerical vs analytic velocity rel error too high: {vel_rel_err}"
    );
}

#[test]
fn on_rails_transitions_between_active_and_kepler_cleanly() {
    let materials = load_materials();
    let iron = materials.id_of("iron").expect("iron");

    let planet_mass = 5.0e20_f64;
    let planet_radius = 5_000.0;
    let mut field = GravityField::new();
    field.insert(GravitySource::new(
        1,
        DVec3::ZERO,
        planet_mass,
        planet_radius,
    ));
    let mu = field.get(1).unwrap().mu();

    let r0 = DVec3::new(10_000.0, 0.0, 0.0);
    let v0 = DVec3::new(0.0, (mu / 10_000.0).sqrt(), 0.0);

    let mut sat = build_box_body(1, (1, 1, 1), iron, &materials);
    sat.set_world_center_of_mass(r0);
    sat.velocity = v0;

    let config = OnRailsConfig {
        surface_altitude_threshold_m: 2_000.0,
        dv_epsilon_m_s: 1e-3,
        settle_ticks: 3,
    };
    let mut mode = OrbitalMode::default();

    // 2 calm ticks -> still Active.
    for _ in 0..2 {
        update_orbital_mode(&mut sat, &mut mode, &field, 0.0, config).expect("update");
        assert!(matches!(mode, OrbitalMode::Active { .. }));
    }
    // 3rd calm tick -> enters OnRails!
    update_orbital_mode(&mut sat, &mut mode, &field, 0.0, config).expect("update");
    assert!(matches!(
        mode,
        OrbitalMode::OnRails {
            reference_body_id: 1,
            ..
        }
    ));

    // Advance on rails by quarter orbit, then ignite thruster -> returns to Active seamlessly.
    if let OrbitalMode::OnRails {
        orbit,
        elapsed_seconds,
        ..
    } = &mut mode
    {
        let quarter = orbit.orbital_period(mu).unwrap() * 0.25;
        *elapsed_seconds = quarter;
    }
    update_orbital_mode(&mut sat, &mut mode, &field, 0.5, config).expect("thruster wakeup");
    assert!(matches!(mode, OrbitalMode::Active { calm_ticks: 0 }));
    // Quarter circular orbit moves (10_000, 0, 0) -> (0, 10_000, 0).
    assert!((sat.world_center_of_mass() - DVec3::new(0.0, 10_000.0, 0.0)).length() < 1e-6);
}

#[test]
fn soi_handoff_is_continuous_and_round_trips_across_boundary() {
    // Star (id=1) at origin; Planet (id=2) at x = 1.0e9 m with computed Laplace SOI radius.
    let star_mass = 1.0e28_f64;
    let planet_mass = 1.0e23_f64;
    let planet_dist = 1.0e9_f64;
    let r_soi = soi_radius(planet_dist, planet_mass, star_mass);
    let expected_soi = planet_dist * (planet_mass / star_mass).powf(0.4);
    assert!((r_soi - expected_soi).abs() < 1e-6);
    assert!(r_soi > 1.0e6 && r_soi < planet_dist);

    let planet_pos = DVec3::new(planet_dist, 0.0, 0.0);
    let planet_vel = DVec3::new(0.0, 500.0, 0.0);

    let mut field = GravityField::new();
    field.insert(GravitySource::new(1, DVec3::ZERO, star_mass, 1.0e7));
    field.insert(GravitySource {
        id: 2,
        center: planet_pos,
        velocity: planet_vel,
        mass_kg: planet_mass,
        surface_radius_m: 1.0e6,
        soi_radius_m: r_soi,
        parent_id: Some(1),
    });

    let star_mu = field.get(1).unwrap().mu();

    // Start outside the planet's SOI (at 1.05 * r_soi in -X, 0.25 * r_soi in +Y) moving
    // directly toward the planet's SOI so it crosses cleanly into a hyperbolic planet flyby.
    let start_world_pos = planet_pos + DVec3::new(-1.05 * r_soi, 0.25 * r_soi, 0.0);
    let start_world_vel = DVec3::new(4_000.0, 0.0, 0.0);

    assert_eq!(field.dominant_source(start_world_pos).unwrap().id, 1);

    let initial_orbit =
        KeplerOrbit::from_state_vectors(start_world_pos, start_world_vel, star_mu).expect("fit");

    // Step forward enough to cross into the planet's SOI (id 1 -> id 2).
    let step_dt = (0.30 * r_soi) / 4_000.0;
    let forward = step_on_rails_with_soi(&field, 1, initial_orbit, 0.0, step_dt)
        .expect("forward SOI crossing");

    assert_eq!(forward.reference_body_id, 2);
    assert_eq!(forward.transitions.len(), 1);
    let tr = forward.transitions[0];
    assert_eq!(tr.from_body_id, 1);
    assert_eq!(tr.to_body_id, 2);
    // Handoff occurred right at the planet's SOI boundary!
    let dist_at_handoff = (tr.handoff_world_pos - planet_pos).length();
    assert!(
        (dist_at_handoff - r_soi).abs() / r_soi < 1e-6,
        "handoff not on SOI boundary: dist={dist_at_handoff} r_soi={r_soi}"
    );
    // Verify zero position/velocity snap between old and new conic at handoff!
    let planet_mu = field.get(2).unwrap().mu();
    let (handoff_rel_pos, handoff_rel_vel) =
        tr.new_orbit.propagate(planet_mu, 0.0).expect("new epoch");
    assert!(((planet_pos + handoff_rel_pos) - tr.handoff_world_pos).length() < 1e-6);
    assert!(((planet_vel + handoff_rel_vel) - tr.handoff_world_vel).length() < 1e-6);
    // Inbound flyby from interplanetary space is hyperbolic in the planet's frame!
    assert!(tr.new_orbit.eccentricity > 1.0);

    // Reverse-time round-trip: propagate backward by -step_dt across the SOI boundary!
    let backward = step_on_rails_with_soi(
        &field,
        forward.reference_body_id,
        forward.orbit,
        forward.elapsed_seconds,
        -step_dt,
    )
    .expect("backward SOI round-trip");

    assert_eq!(backward.reference_body_id, 1);
    assert_eq!(backward.transitions.len(), 1);
    assert_eq!(backward.transitions[0].from_body_id, 2);
    assert_eq!(backward.transitions[0].to_body_id, 1);
    assert!(
        (backward.world_position - start_world_pos).length() < 1.0,
        "SOI round-trip position error: {} m",
        (backward.world_position - start_world_pos).length()
    );
    assert!(
        (backward.world_velocity - start_world_vel).length() < 1e-3,
        "SOI round-trip velocity error: {} m/s",
        (backward.world_velocity - start_world_vel).length()
    );
}

#[test]
fn default_physics_step_and_hohmann_transfer_work() {
    let materials = load_materials();
    let stone = materials.id_of("stone").expect("stone");
    let mut body = build_box_body(1, (1, 1, 1), stone, &materials);
    body.velocity = DVec3::new(2.0, 0.0, 0.0);
    body.integrate(PhysicsStep {
        dt_seconds: 1.0 / 60.0,
        gravity_acceleration: DVec3::new(0.0, -9.81, 0.0),
    });
    assert!(body.position.x > 0.0);
    assert!(body.velocity.y < 0.0);

    let r1 = 7_000_000.0_f64;
    let r2 = 42_164_000.0_f64;
    let orbit = KeplerOrbit::circular(r1);
    let mu = 3.986_004_418e14_f64;
    assert!(orbit.circularize_delta_v(mu, r1) < 1e-6);
    let hohmann = orbit.hohmann_to_radius(mu, r2);
    let a_transfer = f64::midpoint(r1, r2);
    let expected_dv1 = (mu * (2.0 / r1 - 1.0 / a_transfer)).sqrt() - (mu / r1).sqrt();
    let expected_dv2 = (mu / r2).sqrt() - (mu * (2.0 / r2 - 1.0 / a_transfer)).sqrt();
    let expected_t = PI * (a_transfer.powi(3) / mu).sqrt();
    assert!((hohmann.burn1_dv - expected_dv1).abs() < 1e-9);
    assert!((hohmann.burn2_dv - expected_dv2).abs() < 1e-9);
    assert!((hohmann.transfer_time_seconds - expected_t).abs() < 1e-9);
}

// ============================================================================
// 6. Property-based tests (proptest)
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn prop_mass_inertia_matches_bruteforce_and_is_spd(
        coords in prop::collection::vec((-35i64..=35, -4i64..=4, -4i64..=4), 1..25),
        probe in (-1.0f64..=1.0, -1.0f64..=1.0, -1.0f64..=1.0),
    ) {
        let materials = load_materials();
        let stone = materials.id_of("stone").expect("stone");
        let rho = f64::from(materials[stone].density);

        let mut body = VoxelBody::new(1);
        let mut unique = FxHashSet::default();
        for (x, y, z) in coords {
            let wp = WorldPos { x, y, z };
            body.set_voxel_material(wp, stone);
            unique.insert(wp);
        }

        let props = accumulate_chunks_mass(&body.chunks, &materials);

        // Brute-force direct calculation over unique voxels.
        let count_f64 = f64::from(u32::try_from(unique.len()).expect("fits u32"));
        let bf_mass = rho * count_f64;
        let bf_com: DVec3 = unique
            .iter()
            .map(|&wp| wp_center(wp))
            .sum::<DVec3>()
            / count_f64;
        let mut bf_inertia = glam::DMat3::ZERO;
        for &wp in &unique {
            let p = wp_center(wp);
            bf_inertia += voxel_self_inertia(rho) + point_mass_inertia(rho, p - bf_com);
        }

        prop_assert!((props.mass - bf_mass).abs() / bf_mass < 1e-12);
        prop_assert!((props.center_of_mass - bf_com).length() < 1e-11);
        let diff = props.inertia_tensor - bf_inertia;
        let max_err = diff.x_axis.abs().max_element()
            .max(diff.y_axis.abs().max_element())
            .max(diff.z_axis.abs().max_element());
        let scale = bf_inertia.x_axis.abs().max_element()
            .max(bf_inertia.y_axis.abs().max_element())
            .max(bf_inertia.z_axis.abs().max_element())
            .max(1.0);
        prop_assert!(max_err / scale < 1e-11);

        // Exact symmetry and positive definiteness.
        prop_assert!((props.inertia_tensor.x_axis.y - props.inertia_tensor.y_axis.x).abs() < 1e-12);
        prop_assert!((props.inertia_tensor.x_axis.z - props.inertia_tensor.z_axis.x).abs() < 1e-12);
        prop_assert!((props.inertia_tensor.y_axis.z - props.inertia_tensor.z_axis.y).abs() < 1e-12);
        prop_assert!(props.inertia_tensor.determinant() > 0.0);

        let v = DVec3::new(probe.0, probe.1, probe.2);
        if v.length_squared() > 1e-6 {
            prop_assert!(v.dot(props.inertia_tensor * v) > 0.0);
        }
    }

    #[test]
    fn prop_torque_free_rotation_conserves_angular_momentum_and_energy(
        wx in -4.0f64..=4.0,
        wy in -4.0f64..=4.0,
        wz in -4.0f64..=4.0,
        rx in -PI..=PI,
        ry in -PI..=PI,
        rz in -PI..=PI,
    ) {
        let materials = load_materials();
        let iron = materials.id_of("iron").expect("iron");
        let mut body = build_box_body(1, (1, 2, 4), iron, &materials);
        body.rotation = DQuat::from_euler(glam::EulerRot::XYZ, rx, ry, rz).normalize();
        body.angular_velocity = DVec3::new(wx, wy, wz);

        let l0 = body.angular_momentum_world();
        let ke0 = body.kinetic_energy();
        for _ in 0..90 {
            body.integrate_with_forces(1.0 / 60.0, DVec3::ZERO, DVec3::ZERO);
        }

        let l1 = body.angular_momentum_world();
        let ke1 = body.kinetic_energy();
        prop_assert!((l1 - l0).length() <= 1e-10 * l0.length().max(1.0));
        prop_assert!((ke1 - ke0).abs() <= 1e-5 * ke0.max(1.0));
    }

    #[test]
    fn prop_collision_conserves_linear_and_angular_momentum(
        vax in 0.5f64..=6.0,
        vay in -3.0f64..=3.0,
        vbx in -6.0f64..=-0.5,
        vby in -3.0f64..=3.0,
        rot_a in -FRAC_PI_2..=FRAC_PI_2,
        rot_b in -FRAC_PI_2..=FRAC_PI_2,
        restitution in 0.0f64..=1.0,
        friction in 0.0f64..=0.8,
    ) {
        let materials = load_materials();
        let stone = materials.id_of("stone").expect("stone");
        let iron = materials.id_of("iron").expect("iron");

        let mut a = build_box_body(1, (2, 1, 1), stone, &materials);
        let mut b = build_box_body(2, (1, 2, 1), iron, &materials);
        a.rotation = DQuat::from_rotation_z(rot_a);
        b.rotation = DQuat::from_rotation_z(rot_b);
        a.set_world_center_of_mass(DVec3::ZERO);
        b.set_world_center_of_mass(DVec3::new(0.8, 0.1, 0.0));
        a.velocity = DVec3::new(vax, vay, 0.0);
        b.velocity = DVec3::new(vbx, vby, 0.0);

        let origin = DVec3::new(3.0, -5.0, 2.0);
        let p0 = a.linear_momentum() + b.linear_momentum();
        let l0 = a.total_angular_momentum_about(origin) + b.total_angular_momentum_about(origin);
        let ke0 = a.kinetic_energy() + b.kinetic_energy();

        let contacts = a.detect_contacts_with(&b);
        let _ = resolve_body_vs_body_impulses(
            &mut a,
            &mut b,
            &contacts,
            CollisionMaterial {
                restitution,
                static_friction: friction,
                dynamic_friction: friction * 0.8,
                impact_duration_seconds: 1.0 / 60.0,
            },
        );

        let p1 = a.linear_momentum() + b.linear_momentum();
        let l1 = a.total_angular_momentum_about(origin) + b.total_angular_momentum_about(origin);
        let ke1 = a.kinetic_energy() + b.kinetic_energy();

        prop_assert!((p1 - p0).length() <= 1e-9 * p0.length().max(1.0));
        prop_assert!((l1 - l0).length() <= 1e-9 * l0.length().max(1.0));
        prop_assert!(ke1 <= 1e-6_f64.mul_add(ke0.max(1.0), ke0));
    }

    #[test]
    fn prop_voxel_fracture_matches_reference_bfs(
        coords in prop::collection::vec((29i64..=34, 0i64..=4, 0i64..=3), 1..40),
    ) {
        let materials = load_materials();
        let stone = materials.id_of("stone").expect("stone");
        let mut body = VoxelBody::new(1);
        for (x, y, z) in coords {
            body.set_voxel_material(WorldPos { x, y, z }, stone);
        }

        let occupied = body.occupied_voxels_morton();
        let uf_comps: Vec<FxHashSet<WorldPos>> = body
            .fracture_components()
            .into_iter()
            .map(|c| c.into_iter().collect())
            .collect();
        let bfs_comps = reference_bfs_components(&occupied);

        prop_assert_eq!(uf_comps.len(), bfs_comps.len());
        for bfs_comp in &bfs_comps {
            prop_assert!(
                uf_comps.iter().any(|u| u == bfs_comp),
                "UnionFind component partition differed from reference BFS"
            );
        }
    }

    #[test]
    fn prop_kepler_state_roundtrip_and_conservation(
        a_km in 6_800.0f64..=40_000.0,
        ecc in 0.0f64..=0.85,
        inc in 0.0f64..=PI,
        lan in 0.0f64..=TAU,
        argp in 0.0f64..=TAU,
        m0 in 0.0f64..=TAU,
        dt in -2_000.0f64..=2_000.0,
    ) {
        let mu = 3.986_004_418e14;
        let orbit = KeplerOrbit {
            semi_major_axis: a_km * 1_000.0,
            eccentricity: ecc,
            inclination: inc,
            longitude_ascending: lan,
            argument_periapsis: argp,
            mean_anomaly_epoch: m0,
        };

        let (r0, v0) = orbit.propagate(mu, 0.0).expect("epoch");
        let (rt, vt) = orbit.propagate(mu, dt).expect("dt");

        let e0 = 0.5_f64.mul_add(v0.length_squared(), -(mu / r0.length()));
        let et = 0.5_f64.mul_add(vt.length_squared(), -(mu / rt.length()));
        let h0 = r0.cross(v0);
        let ht = rt.cross(vt);

        prop_assert!((et - e0).abs() / e0.abs() < 1e-10);
        prop_assert!((ht - h0).length() / h0.length() < 1e-10);

        let refit = KeplerOrbit::from_state_vectors(rt, vt, mu).expect("refit");
        let (r_back, v_back) = refit.propagate(mu, -dt).expect("back");
        prop_assert!((r_back - r0).length() / r0.length() < 1e-8);
        prop_assert!((v_back - v0).length() / v0.length() < 1e-8);
    }
}
