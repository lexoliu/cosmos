//! Verification suite for GitHub issue #35 (`cosmos_engine::player_sim`).
//!
//! Covers spherical radial `PlayerBody` traversal across all six hemispheres, 1 m ledge
//! auto-step, swimming, climbing, zero-G EVA jetpack, leg-first fall damage, SI metabolic
//! survival across planetary environments, directional limb damage with lootable corpse
//! `VoxelBody` and bed respawn, hardness/tier/durability mining, world-interaction crafting,
//! ballistic projectiles, timed voxel explosives, and atomic face-to-face, powered market
//! terminal, and radio trade beacon transactions.

#![allow(
    clippy::cast_precision_loss,
    clippy::suboptimal_flops,
    clippy::too_many_lines
)]

use cosmos_compiled_assets as compiled_assets;
use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
use cosmos_core::item::{Inventory, ItemRegistry, ItemStack};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::recipe::RecipeRegistry;
use cosmos_core::voxel::Voxel;
use cosmos_industry::{MachineState, PowerNetwork};
use cosmos_net::PlayerId;
use cosmos_physics::{BodyRegistry, VoxelBody};
use cosmos_voxel::{ChunkData, VoxelWorld};
use glam::DVec3;
use rustc_hash::FxHashMap;

use cosmos_engine::player_sim::{
    ArmorSlot, BodyMovementModifiers, BodyPart, BodyPartMap, CORE_TEMP_NORM_K,
    CORE_TEMP_SAFE_MAX_K, CORE_TEMP_SAFE_MIN_K, CombatTarget, CorpseRegistry,
    DEFAULT_CORPSE_DESPAWN_TICKS, DROPPED_ITEM_DECAY_TICKS, DroppedItemRegistry, EquipmentLoadout,
    EquippedPiece, ExplosiveManager, ExplosiveSpec, FaceToFaceTradeManager, GravitySource,
    MarketTerminal, MineOutcome, MiningSession, OrderPostResult, PlayerBody, PlayerMoveInput,
    PlayerSimActor, PlayerStats, ProjectileImpact, ProjectileManager, ProjectileSpec, RespawnPoint,
    SuitEquipStats, SurvivalEnvironment, TerritoryScope, TradeBeacon, TradeBeaconNetwork,
    TradeConfirmResult, TradeError, TradeRollbackReason, TradeSessionState,
    apply_directional_damage, apply_leg_first_fall_damage, armor_damage_reduction,
    compute_mine_time_seconds, extract_output_from_machine, handle_death_and_respawn,
    insert_held_item_into_machine, perform_melee_strike, relative_position_m,
    route_directional_hit, step_mining,
};

fn materials() -> MaterialRegistry {
    compiled_assets::materials()
}

fn items() -> ItemRegistry {
    compiled_assets::items()
}

fn recipes() -> RecipeRegistry {
    compiled_assets::recipes()
}

const fn solid(mat: u16) -> Voxel {
    Voxel::solid(mat)
}

/// Builds a spherical voxel planet centered at `(0, 0, 0)` with solid `mat` radius `radius`.
fn build_voxel_sphere(radius: i64, mat: u16) -> VoxelWorld {
    let mut world = VoxelWorld::new();
    let r_sq = (radius as f64) * (radius as f64);
    for z in -radius..=radius {
        for y in -radius..=radius {
            for x in -radius..=radius {
                let cx = x as f64 + 0.5;
                let cy = y as f64 + 0.5;
                let cz = z as f64 + 0.5;
                if cx * cx + cy * cy + cz * cz <= r_sq {
                    world.set_voxel(WorldPos { x, y, z }, solid(mat));
                }
            }
        }
    }
    world
}

fn flat_floor_world(half_extent: i64, y_floor: i64, mat: u16) -> VoxelWorld {
    let mut world = VoxelWorld::new();
    for z in -half_extent..=half_extent {
        for x in -half_extent..=half_extent {
            world.set_voxel(WorldPos { x, y: y_floor, z }, solid(mat));
        }
    }
    world
}

#[test]
fn spherical_great_circle_traversal_crosses_all_six_hemispheres_without_gimbal_lock() {
    let mats = materials();
    let stone_mat = mats.id_of("stone").expect("stone");
    let radius = 20_i64;
    let world = build_voxel_sphere(radius, stone_mat);
    let gravity = GravitySource {
        center: WorldPos { x: 0, y: 0, z: 0 },
        surface_radius_m: radius as f64,
        surface_gravity_mps2: 9.81,
        soi_radius_m: 120.0,
    };

    let mut visited_hemispheres = [false; 6]; // +X, -X, +Y, -Y, +Z, -Z
    let mut total_auto_steps = 0u32;

    // 1. Polar great circle: start above +Y pole, walk forward along +X across +Y -> +X -> -Y -> -X -> +Y.
    let mut polar_body = PlayerBody::spawn_on_surface(
        &world,
        &mats,
        WorldPos {
            x: 0,
            y: radius + 2,
            z: 0,
        },
        Some(&gravity),
    );
    polar_body.set_forward_tangent(DVec3::X);

    // Let body settle onto north pole first.
    for _ in 0..40 {
        polar_body.step(
            &world,
            &mats,
            Some(&gravity),
            &[],
            PlayerMoveInput::default(),
            BodyMovementModifiers::default(),
            0.05,
        );
    }
    assert!(polar_body.movement().grounded, "should land on north pole");

    let start_radial =
        relative_position_m(polar_body.voxel(), polar_body.offset(), gravity.center).normalize();
    let mut polar_arc_rad = 0.0_f64;
    let mut prev_radial = start_radial;

    for _ in 0..900 {
        let out = polar_body.step(
            &world,
            &mats,
            Some(&gravity),
            &[],
            PlayerMoveInput {
                forward: 1.0,
                ..PlayerMoveInput::default()
            },
            BodyMovementModifiers::default(),
            0.05,
        );
        total_auto_steps += out.auto_steps_performed;

        let rel = relative_position_m(polar_body.voxel(), polar_body.offset(), gravity.center);
        let r = rel.length();
        let r_hat = rel / r;

        // Verify continuous spherical radial alignment with zero gimbal flip.
        assert!(
            polar_body.up().dot(r_hat) > 0.999,
            "local up drifted from radial normal: dot={}",
            polar_body.up().dot(r_hat)
        );
        assert!(polar_body.up().dot(polar_body.forward()).abs() < 1e-5);
        assert!((polar_body.right().length() - 1.0).abs() < 1e-5);
        assert!(
            r > (radius as f64) - 2.0 && r < (radius as f64) + 4.5,
            "player left planet surface band during polar traversal: r={r}"
        );

        let d_angle = prev_radial.dot(r_hat).clamp(-1.0, 1.0).acos();
        polar_arc_rad += d_angle;
        prev_radial = r_hat;

        if r_hat.x > 0.75 {
            visited_hemispheres[0] = true;
        }
        if r_hat.x < -0.75 {
            visited_hemispheres[1] = true;
        }
        if r_hat.y > 0.75 {
            visited_hemispheres[2] = true;
        }
        if r_hat.y < -0.75 {
            visited_hemispheres[3] = true;
        }
        if polar_arc_rad >= std::f64::consts::TAU {
            break;
        }
    }
    assert!(
        polar_arc_rad >= std::f64::consts::TAU,
        "polar great circle incomplete: traversed {polar_arc_rad:.2} rad"
    );

    // 2. Equatorial great circle: start on +X equator, walk along +Z across +X -> +Z -> -X -> -Z -> +X.
    let mut eq_body = PlayerBody::spawn_on_surface(
        &world,
        &mats,
        WorldPos {
            x: radius + 2,
            y: 0,
            z: 0,
        },
        Some(&gravity),
    );
    eq_body.set_forward_tangent(DVec3::Z);
    for _ in 0..40 {
        eq_body.step(
            &world,
            &mats,
            Some(&gravity),
            &[],
            PlayerMoveInput::default(),
            BodyMovementModifiers::default(),
            0.05,
        );
    }

    let mut eq_arc_rad = 0.0_f64;
    let mut prev_eq =
        relative_position_m(eq_body.voxel(), eq_body.offset(), gravity.center).normalize();
    for _ in 0..900 {
        let out = eq_body.step(
            &world,
            &mats,
            Some(&gravity),
            &[],
            PlayerMoveInput {
                forward: 1.0,
                ..PlayerMoveInput::default()
            },
            BodyMovementModifiers::default(),
            0.05,
        );
        total_auto_steps += out.auto_steps_performed;

        let rel = relative_position_m(eq_body.voxel(), eq_body.offset(), gravity.center);
        let r_hat = rel.normalize();
        assert!(eq_body.up().dot(r_hat) > 0.999);
        eq_arc_rad += prev_eq.dot(r_hat).clamp(-1.0, 1.0).acos();
        prev_eq = r_hat;

        if r_hat.z > 0.75 {
            visited_hemispheres[4] = true;
        }
        if r_hat.z < -0.75 {
            visited_hemispheres[5] = true;
        }
        if eq_arc_rad >= std::f64::consts::TAU {
            break;
        }
    }

    assert!(
        eq_arc_rad >= std::f64::consts::TAU,
        "equatorial great circle incomplete: traversed {eq_arc_rad:.2} rad"
    );
    assert!(
        visited_hemispheres.iter().all(|&v| v),
        "must visit all 6 hemispheres, got {visited_hemispheres:?}"
    );
    assert!(
        total_auto_steps > 0,
        "voxel sphere traversal must engage 1 m radial auto-stepping"
    );
}

#[test]
fn grid_player_checks_the_entire_stride_in_every_gravity_frame() {
    use cosmos_core::direction::Direction;
    use cosmos_engine::{AuthoritativeSimulation, SimulationConfig};

    let materials = materials();
    let planets = compiled_assets::planets();
    let planet = planets.get_by_name("start").unwrap();
    let sim = AuthoritativeSimulation::new(
        &materials,
        planet,
        &compiled_assets::biomes(),
        &compiled_assets::vegetation(),
        &planets,
        &SimulationConfig::default(),
    )
    .unwrap();
    let stone = Voxel::solid(materials.id_of("stone").unwrap());
    let liquid = Voxel::VACUUM.with_fluid(materials.id_of("water").unwrap(), u8::MAX);
    let air = Voxel::VACUUM.with_fluid(materials.id_of("air").unwrap(), u8::MAX);
    for up in Direction::all() {
        // Straddle a chunk boundary, including negative coordinates.
        let from = up.surface_offset(planet.center, -1, planet.radius, 0);
        let at = |x, h| up.surface_offset(from, x, h, 0);
        let east = up.surface_direction(Direction::PosX);
        let mut world = VoxelWorld::new();
        let step = |world: &VoxelWorld, pos, dir| sim.player_step(world, &materials, pos, dir);
        for h in -2..=3 {
            world.set_voxel(at(0, h), if h <= 0 { liquid } else { air });
        }
        assert_eq!(step(&world, from, east), None);
        for h in -2..=3 {
            world.set_voxel(at(1, h), if h <= 0 { stone } else { air });
        }
        assert_eq!(step(&world, from, up), None);
        assert_eq!(step(&world, from, up.opposite()), Some(at(0, -1)));
        for level in [1, 64, 128, u8::MAX] {
            world.set_voxel(from, liquid.with_fluid(liquid.fluid_type, level));
            assert_eq!(step(&world, at(0, -1), up), Some(from));
            assert_eq!(step(&world, from, up), None);
            assert_eq!(step(&world, from, up.opposite()), Some(at(0, -1)));
            assert_eq!(step(&world, from, east), Some(at(1, 1)));
        }
        world.set_voxel(from, Voxel::solid(liquid.fluid_type));
        assert_eq!(step(&world, at(0, -1), up), None);
        world.set_voxel(from, liquid);
        assert_eq!(step(&world, from, east), Some(at(1, 1)));
        assert_eq!(step(&world, at(1, 1), east.opposite()), Some(from));
        assert_eq!(step(&world, at(1, 1), up), None);
        for blocker in [at(0, 2), at(1, 2), at(1, 1)] {
            world.set_voxel(blocker, stone);
            assert_eq!(step(&world, from, east), None, "{up:?} {blocker:?}");
            world.set_voxel(blocker, air);
        }
        // Air density provides no buoyancy. A wader can still push off the bed.
        world.set_voxel(from, air);
        world.set_voxel(at(0, -1), air);
        assert_eq!(step(&world, from, east), None);
        world.set_voxel(at(0, -1), stone);
        assert_eq!(step(&world, from, east), Some(at(1, 1)));
        for h in [-2, -1, 0] {
            world.set_voxel(at(1, h), air);
        }
        assert_eq!(step(&world, from, east), None);
        world.set_voxel(at(1, -2), stone);
        assert_eq!(step(&world, from, east), Some(at(1, -1)));
        world.set_voxel(at(1, 1), stone);
        assert_eq!(step(&world, from, east), None);
    }
}

#[test]
fn a_swimmer_can_grip_a_bank_and_release_it_before_landing() {
    let mats = materials();
    let sand = mats.id_of("sand").unwrap();
    let water = mats.id_of("water").unwrap();
    let mut world = VoxelWorld::new();
    for z in -18..=1 {
        for y in -5..=0 {
            let pos = WorldPos { x: 0, y, z };
            if z <= -2 {
                world.set_voxel(pos, solid(sand));
            } else if y < 0 {
                world.set_voxel(pos, Voxel::new(0, water, 255, 293.0, 101_325.0));
            }
        }
    }
    let gravity = GravitySource {
        center: WorldPos {
            x: 0,
            y: -5000,
            z: 0,
        },
        surface_radius_m: 5000.0,
        surface_gravity_mps2: 9.81,
        soi_radius_m: 20_000.0,
    };
    let mut body = PlayerBody::spawn_at(WorldPos { x: 0, y: -3, z: 0 }, Some(&gravity));
    body.set_forward_tangent(DVec3::NEG_Z);
    let mut advance = |stroke| {
        let previous = body.world_position();
        let result = body.step(
            &world,
            &mats,
            Some(&gravity),
            &[],
            PlayerMoveInput {
                forward: 1.0,
                jump: stroke,
                crouch: !stroke,
                ..PlayerMoveInput::default()
            },
            BodyMovementModifiers::default(),
            1.0 / 60.0,
        );
        assert!(
            body.world_position().distance(previous)
                <= cosmos_engine::player_sim::BASE_WALK_SPEED_MPS / 60.0 + 0.001,
            "{previous:?} -> {body:?}"
        );
        assert_eq!(result.auto_steps_performed, 0);
        assert!(result.fall_damage.abs() < f32::EPSILON);
        body
    };
    let grip = (0..180)
        .map(|_| advance(true))
        .find(|state| state.movement().climbing && state.world_position().y > 0.1)
        .expect("did not grip bank");
    assert!(grip.world_position().z > -1.0);
    for _ in 0..90 {
        advance(false);
    }
    assert!(advance(false).movement().head_submerged);
    for _ in 0..210 {
        advance(true);
    }
    let ashore = advance(true);
    assert!(
        ashore.movement().grounded && !ashore.movement().swimming,
        "{ashore:?}"
    );
    assert_eq!(ashore.voxel().y, 1);
    assert!(ashore.voxel().z < -5);
}

#[test]
fn auto_step_swimming_climbing_zero_g_eva_and_leg_first_fall_damage() {
    let mats = materials();
    let stone_mat = mats.id_of("stone").expect("stone");
    let water_mat = mats.id_of("water").expect("water");
    let wood_mat = mats.id_of("wood").expect("wood");
    let flesh_mat = mats.id_of("flesh").expect("flesh");
    let planet_gravity = GravitySource {
        center: WorldPos {
            x: 0,
            y: -5000,
            z: 0,
        },
        surface_radius_m: 5000.0,
        surface_gravity_mps2: 9.81,
        soi_radius_m: 20_000.0,
    };

    // --- 1. 1 m ledge auto-step vs 2 m wall block ---
    let mut world = flat_floor_world(12, -1, stone_mat);
    // 1-voxel ledge at z = -2 (player faces -Z by default).
    for x in -4..=4 {
        world.set_voxel(WorldPos { x, y: 0, z: -2 }, solid(stone_mat));
        world.set_voxel(WorldPos { x, y: 0, z: -3 }, solid(stone_mat));
        world.set_voxel(WorldPos { x, y: 0, z: -4 }, solid(stone_mat));
        // 2-voxel wall at z = -5 (y = 1 and y = 2 above the y = 0 ledge).
        world.set_voxel(WorldPos { x, y: 1, z: -5 }, solid(stone_mat));
        world.set_voxel(WorldPos { x, y: 2, z: -5 }, solid(stone_mat));
    }
    let mut body = PlayerBody::spawn_at(WorldPos { x: 0, y: 0, z: 0 }, Some(&planet_gravity));
    body.set_forward_tangent(DVec3::NEG_Z);
    let mut stepped = 0u32;
    for _ in 0..80 {
        let out = body.step(
            &world,
            &mats,
            Some(&planet_gravity),
            &[],
            PlayerMoveInput {
                forward: 1.0,
                ..PlayerMoveInput::default()
            },
            BodyMovementModifiers::default(),
            0.05,
        );
        stepped += out.auto_steps_performed;
    }
    assert!(stepped >= 1, "should auto-step up 1 m ledge");
    assert_eq!(body.voxel().y, 1, "feet should rest atop the 1 m ledge");
    assert!(
        body.voxel().z >= -4,
        "2 m wall at z=-5 must block auto-step, got z={}",
        body.voxel().z
    );

    // --- 2. Fluid buoyancy swimming ---
    let mut pool = flat_floor_world(6, -5, stone_mat);
    for z in -4..=4 {
        for y in -4..=2 {
            for x in -4..=4 {
                pool.set_voxel(
                    WorldPos { x, y, z },
                    Voxel::new(0, water_mat, 255, 293.0, 101_325.0),
                );
            }
        }
    }
    let mut swimmer = PlayerBody::spawn_at(WorldPos { x: 0, y: -3, z: 0 }, Some(&planet_gravity));
    let start_y = swimmer.world_position().y;
    for _ in 0..40 {
        swimmer.step(
            &pool,
            &mats,
            Some(&planet_gravity),
            &[],
            PlayerMoveInput {
                jump: true,
                ..PlayerMoveInput::default()
            },
            BodyMovementModifiers::default(),
            0.05,
        );
    }
    assert!(swimmer.movement().swimming, "must detect swimming in water");
    assert!(
        swimmer.world_position().y > start_y + 1.0,
        "radial buoyancy + swim up must lift player upward"
    );

    // --- 3. Surface climbing ---
    let mut climb_world = flat_floor_world(6, -1, stone_mat);
    for y in 0..=8 {
        climb_world.set_voxel(WorldPos { x: 0, y, z: -1 }, solid(wood_mat)); // climbable wood wall
    }
    let mut climber = PlayerBody::spawn_at(WorldPos { x: 0, y: 0, z: 0 }, Some(&planet_gravity));
    climber.set_forward_tangent(DVec3::NEG_Z);
    let mut saw_climbing = false;
    for _ in 0..40 {
        climber.step(
            &climb_world,
            &mats,
            Some(&planet_gravity),
            &[wood_mat],
            PlayerMoveInput {
                forward: 1.0,
                jump: true,
                ..PlayerMoveInput::default()
            },
            BodyMovementModifiers::default(),
            0.05,
        );
        saw_climbing |= climber.movement().climbing;
    }
    assert!(saw_climbing, "must engage climbing on climbable material");
    assert!(
        climber.world_position().y > 2.5,
        "climber should ascend climbable wall, y={}",
        climber.world_position().y
    );

    // --- 4. Zero-G EVA 6-DoF jetpack + stabilization ---
    let empty_space = VoxelWorld::new();
    let mut eva = PlayerBody::spawn_at(WorldPos { x: 0, y: 0, z: 0 }, None);
    eva.set_jetpack_fuel(10.0);
    let initial_up = eva.up();
    let eva_out = eva.step(
        &empty_space,
        &mats,
        None,
        &[],
        PlayerMoveInput {
            forward: 1.0,
            jump: true,
            roll_delta_rad: 0.4,
            pitch_delta_rad: 0.3,
            ..PlayerMoveInput::default()
        },
        BodyMovementModifiers::default(),
        0.5,
    );
    assert!(eva.movement().zero_g);
    assert!(eva_out.jetpack_fuel_consumed > 0.0);
    assert!(eva.velocity().length() > 1.0);
    assert!(
        eva.up().dot(initial_up) < 0.98,
        "6-DoF roll/pitch must unlock in zero-G"
    );

    // Stabilize velocity back down toward zero.
    for _ in 0..40 {
        eva.step(
            &empty_space,
            &mats,
            None,
            &[],
            PlayerMoveInput {
                stabilize: true,
                ..PlayerMoveInput::default()
            },
            BodyMovementModifiers::default(),
            0.05,
        );
    }
    assert!(
        eva.velocity().length() < 0.05,
        "EVA stabilization must damp velocity, got {}",
        eva.velocity().length()
    );

    // --- 5. Leg-first fall damage with spill into Torso ---
    let drop_world = flat_floor_world(8, -1, stone_mat);
    let mut jumper = PlayerBody::spawn_at(WorldPos { x: 0, y: 0, z: 0 }, Some(&planet_gravity));
    // Normal jump must NOT inflict fall damage.
    for _ in 0..20 {
        jumper.step(
            &drop_world,
            &mats,
            Some(&planet_gravity),
            &[],
            PlayerMoveInput::default(),
            BodyMovementModifiers::default(),
            0.05,
        );
    }
    let mut jump_fall_dmg = 0.0_f32;
    for tick in 0..60 {
        let out = jumper.step(
            &drop_world,
            &mats,
            Some(&planet_gravity),
            &[],
            PlayerMoveInput {
                jump: tick == 0,
                ..PlayerMoveInput::default()
            },
            BodyMovementModifiers::default(),
            0.05,
        );
        jump_fall_dmg += out.fall_damage;
    }
    assert_eq!(jump_fall_dmg, 0.0, "normal jump must not cause fall damage");

    // High drop (40 m) must shatter legs first and spill excess damage into Torso.
    let mut faller = PlayerBody::spawn_at(WorldPos { x: 0, y: 40, z: 0 }, Some(&planet_gravity));
    let mut parts = BodyPartMap::new_healthy(flesh_mat);
    let mut stats = PlayerStats::default();
    let mut loadout = EquipmentLoadout::default();
    let mut total_fall_raw = 0.0_f32;
    for _ in 0..120 {
        let out = faller.step(
            &drop_world,
            &mats,
            Some(&planet_gravity),
            &[],
            PlayerMoveInput::default(),
            BodyMovementModifiers::default(),
            0.05,
        );
        if out.fall_damage > 0.0 {
            total_fall_raw += out.fall_damage;
            let _ =
                apply_leg_first_fall_damage(&mut parts, &mut stats, &mut loadout, out.fall_damage);
        }
    }
    assert!(
        total_fall_raw > 100.0,
        "40 m fall must deal heavy raw damage"
    );
    assert!(
        parts[BodyPart::LeftLeg].health < 100.0 && parts[BodyPart::RightLeg].health < 100.0,
        "fall damage must hit both legs first"
    );
    assert!(
        (parts[BodyPart::Head].health - 100.0).abs() < 1e-4,
        "fall damage must not directly hit head"
    );
    // Extreme fall explicitly overflows both legs into torso.
    let overflow_app = apply_leg_first_fall_damage(&mut parts, &mut stats, &mut loadout, 260.0);
    assert_eq!(parts[BodyPart::LeftLeg].health, 0.0);
    assert_eq!(parts[BodyPart::RightLeg].health, 0.0);
    assert!(
        overflow_app.torso_spill_damage > 0.0 && parts[BodyPart::Torso].health < 100.0,
        "excess leg fall damage must spill into torso"
    );
}

#[test]
fn si_metabolic_thermal_oxygen_hunger_and_sievert_radiation_survival() {
    let bare = EquipmentLoadout::default();
    let spacesuit = EquipmentLoadout::spacesuit_preset(17);
    let rad_suit = EquipmentLoadout::radiation_suit_preset(17);

    // 1. Unequipped homeothermic equilibrium across 283-305 K (starter planet 288 K).
    for ambient_k in [283.0_f32, 288.0, 305.0] {
        let mut stats = PlayerStats::default();
        let env = SurvivalEnvironment {
            ambient_temperature_k: ambient_k,
            ..SurvivalEnvironment::temperate_surface()
        };
        let mut thermal_dmg = 0.0;
        for _ in 0..200 {
            let out = stats.step(&env, &bare, false, 1.0);
            thermal_dmg += out.thermal_damage;
        }
        assert!(
            (stats.body_temperature_k - CORE_TEMP_NORM_K).abs() < 1e-3,
            "unequipped core temp should stay at 310.15 K at ambient {ambient_k} K, got {}",
            stats.body_temperature_k
        );
        assert_eq!(thermal_dmg, 0.0);
    }

    // 2. Frozen planet (210 K): bare suffers hypothermia; 5-slot Spacesuit (80 K insulation -> T_min = 203 K) stays warm.
    let frozen_env = SurvivalEnvironment {
        ambient_temperature_k: 210.0,
        ..SurvivalEnvironment::temperate_surface()
    };
    let mut bare_frozen = PlayerStats::default();
    let mut suit_frozen = PlayerStats::default();
    for _ in 0..20 {
        bare_frozen.step(&frozen_env, &bare, false, 1.0);
        suit_frozen.step(&frozen_env, &spacesuit, false, 1.0);
    }
    assert!(
        bare_frozen.body_temperature_k < CORE_TEMP_SAFE_MIN_K && bare_frozen.health < 100.0,
        "unequipped player must suffer hypothermia on frozen world"
    );
    assert!(
        (suit_frozen.body_temperature_k - CORE_TEMP_NORM_K).abs() < 1e-3
            && (suit_frozen.health - 100.0).abs() < 1e-4,
        "insulated spacesuit must keep player homeothermic on frozen world"
    );

    // 3. Volcanic planet (340 K): bare suffers hyperthermia; Spacesuit (T_max = 305 + 40 = 345 K) stays safe.
    let volcanic_env = SurvivalEnvironment {
        ambient_temperature_k: 340.0,
        ..SurvivalEnvironment::temperate_surface()
    };
    let mut bare_volcanic = PlayerStats::default();
    let mut suit_volcanic = PlayerStats::default();
    for _ in 0..30 {
        bare_volcanic.step(&volcanic_env, &bare, false, 1.0);
        suit_volcanic.step(&volcanic_env, &spacesuit, false, 1.0);
    }
    assert!(
        bare_volcanic.body_temperature_k > CORE_TEMP_SAFE_MAX_K && bare_volcanic.health < 100.0,
        "unequipped player must suffer hyperthermia on volcanic world"
    );
    assert!(
        (suit_volcanic.body_temperature_k - CORE_TEMP_NORM_K).abs() < 1e-3
            && (suit_volcanic.health - 100.0).abs() < 1e-4,
        "insulated spacesuit must protect against volcanic heat"
    );

    // 4. Pressure-gated (< 50 kPa) and underwater oxygen + tank scaling.
    let thin_air = SurvivalEnvironment {
        ambient_pressure_pa: 45_000.0, // < 50 kPa
        ..SurvivalEnvironment::temperate_surface()
    };
    let mut bare_o2 = PlayerStats::default();
    let mut tank_o2 = PlayerStats::default();
    bare_o2.step(&thin_air, &bare, false, 10.0);
    tank_o2.step(&thin_air, &spacesuit, false, 10.0);
    assert!(
        (bare_o2.oxygen - 80.0).abs() < 1e-3,
        "bare O2 should drain 2.0/s -> 80.0 after 10 s, got {}",
        bare_o2.oxygen
    );
    // Spacesuit has 300 s O2 tank -> scale = 1 + 300/50 = 7.0 -> drain = 20 / 7.
    let expected_tank_o2 = 100.0 - 20.0 / 7.0;
    assert!(
        (tank_o2.oxygen - expected_tank_o2).abs() < 1e-2,
        "tank O2 mismatch: expected {expected_tank_o2}, got {}",
        tank_o2.oxygen
    );
    // Returning to >= 50 kPa breathable air refills O2.
    let normal_air = SurvivalEnvironment::temperate_surface();
    bare_o2.step(&normal_air, &bare, false, 2.0);
    assert_eq!(bare_o2.oxygen, 100.0);

    // Underwater triggers O2 drain even at 101 kPa, and O2 == 0 drains 5 HP/s.
    let underwater = SurvivalEnvironment {
        head_submerged: true,
        ..SurvivalEnvironment::temperate_surface()
    };
    let mut diver = PlayerStats {
        oxygen: 0.0,
        ..PlayerStats::default()
    };
    let suffocate = diver.step(&underwater, &bare, false, 2.0);
    assert!(!suffocate.breathing_ambient_air);
    assert!((suffocate.suffocation_damage - 10.0).abs() < 1e-3);

    // 5. Hunger sprinting 2x drain, starvation, food restore, satiated HP regen.
    let mut walker = PlayerStats::default();
    let mut sprinter = PlayerStats::default();
    walker.step(&normal_air, &bare, false, 60.0);
    sprinter.step(&normal_air, &bare, true, 60.0);
    assert!((walker.hunger - 99.5).abs() < 1e-3);
    assert!((sprinter.hunger - 99.0).abs() < 1e-3);

    let mut injured = PlayerStats {
        health: 70.0,
        hunger: 80.0,
        ..PlayerStats::default()
    };
    let regen = injured.step(&normal_air, &bare, false, 10.0);
    assert!((regen.health_regenerated - 5.0).abs() < 1e-3);
    assert!((injured.health - 75.0).abs() < 1e-3);

    // 6. Sievert radiation accumulation, 95% radiation suit shielding, ambient decay, lethal dose.
    let rad_zone = SurvivalEnvironment {
        radiation_flux_sv_per_s: 0.05, // 0.05 Sv/s
        ..SurvivalEnvironment::temperate_surface()
    };
    let mut bare_rad = PlayerStats::default();
    let mut shielded_rad = PlayerStats::default();
    bare_rad.step(&rad_zone, &bare, false, 15.0); // 0.75 Sv -> sickness
    shielded_rad.step(&rad_zone, &rad_suit, false, 15.0); // 0.75 * 0.05 = 0.0375 Sv
    assert!((bare_rad.radiation_dose_sv - 0.75).abs() < 1e-4);
    assert!((shielded_rad.radiation_dose_sv - 0.0375).abs() < 1e-4);
    assert!(bare_rad.health < 100.0, "dose > 0.5 Sv must cause damage");
    assert_eq!(
        shielded_rad.health, 100.0,
        "radiation suit must prevent sickness"
    );

    // Ambient decay outside radiation zone.
    let before_decay = shielded_rad.radiation_dose_sv;
    shielded_rad.step(&normal_air, &rad_suit, false, 10.0);
    assert!((shielded_rad.radiation_dose_sv - (before_decay - 0.001)).abs() < 1e-5);
}

#[test]
fn directional_limb_damage_penalties_lootable_corpse_and_bed_respawn() {
    let mats = materials();
    let item_reg = items();
    let flesh_mat = mats.id_of("flesh").expect("flesh");

    // Directional hit routing on a rotated hemisphere (up = +X, right = +Z).
    let feet = DVec3::new(100.0, 0.0, 0.0);
    let up = DVec3::X;
    let right = DVec3::Z;
    assert_eq!(
        route_directional_hit(feet + up * 1.65, feet, up, right),
        BodyPart::Head
    );
    assert_eq!(
        route_directional_hit(feet + up * 1.10, feet, up, right),
        BodyPart::Torso
    );
    assert_eq!(
        route_directional_hit(feet + up * 1.10 - right * 0.25, feet, up, right),
        BodyPart::LeftArm
    );
    assert_eq!(
        route_directional_hit(feet + up * 1.10 + right * 0.25, feet, up, right),
        BodyPart::RightArm
    );
    assert_eq!(
        route_directional_hit(feet + up * 0.40 - right * 0.10, feet, up, right),
        BodyPart::LeftLeg
    );
    assert_eq!(
        route_directional_hit(feet + up * 0.40 + right * 0.10, feet, up, right),
        BodyPart::RightLeg
    );

    // Armour reduction formula check: 100 -> 50%, 900 -> 90% cap, 2000 -> still 90% cap.
    assert!((armor_damage_reduction(100.0) - 0.5).abs() < 1e-6);
    assert!((armor_damage_reduction(900.0) - 0.9).abs() < 1e-6);
    assert!((armor_damage_reduction(2000.0) - 0.9).abs() < 1e-6);

    // Capability penalties: legs, arms, head, torso, and medical vs food regeneration.
    let mut parts = BodyPartMap::new_healthy(flesh_mat);
    let mut stats = PlayerStats::default();
    let mut loadout = EquipmentLoadout::default();

    let baseline = parts.capabilities();
    assert_eq!(baseline.move_speed_scale, 1.0);
    assert!(baseline.can_jump);

    // Destroy one leg -> move speed halved, still able to jump.
    apply_directional_damage(
        &mut parts,
        &mut stats,
        &mut loadout,
        BodyPart::LeftLeg,
        100.0,
    );
    assert_eq!(parts[BodyPart::LeftLeg].health, 0.0);
    let one_leg = parts.capabilities();
    assert!((one_leg.move_speed_scale - 0.5).abs() < 1e-4);
    assert!(one_leg.can_jump);

    // Destroy second leg -> move speed halved again (0.25), cannot jump!
    apply_directional_damage(
        &mut parts,
        &mut stats,
        &mut loadout,
        BodyPart::RightLeg,
        100.0,
    );
    let no_legs = parts.capabilities();
    assert!((no_legs.move_speed_scale - 0.25).abs() < 1e-4);
    assert!(!no_legs.can_jump);
    assert_eq!(no_legs.jump_height_scale, 0.0);

    // Damage arm & head -> swing speed, aim accuracy, carry, and perception degrade.
    stats.health = 100.0;
    apply_directional_damage(
        &mut parts,
        &mut stats,
        &mut loadout,
        BodyPart::RightArm,
        60.0,
    );
    apply_directional_damage(&mut parts, &mut stats, &mut loadout, BodyPart::Head, 50.0);
    let injured_caps = parts.capabilities();
    assert!(injured_caps.tool_swing_speed_scale < 0.85);
    assert!(injured_caps.aim_accuracy_scale < 0.85);
    assert!(injured_caps.carry_capacity_scale < 0.95);
    assert!(injured_caps.perception_range_scale < 0.75);
    assert!(injured_caps.screen_blur > 0.4);

    // Food satiation heals injured RightArm (> 0), but NEVER revives destroyed LeftLeg (0.0).
    let arm_before = parts[BodyPart::RightArm].health;
    parts.regenerate_with_food(90.0, 20.0);
    assert!(parts[BodyPart::RightArm].health > arm_before);
    assert_eq!(parts[BodyPart::LeftLeg].health, 0.0);

    // Crafted medical item restores destroyed LeftLeg.
    parts.restore_part_with_medical_item(BodyPart::LeftLeg, 50.0);
    assert_eq!(parts[BodyPart::LeftLeg].health, 50.0);

    // Fixed-position network array round-trip in BodyPart::iter() order.
    let net_arr = parts.to_network_health_array();
    let restored = BodyPartMap::from_network_health_array(net_arr, flesh_mat);
    assert_eq!(restored.to_network_health_array(), net_arr);

    // Death -> lootable corpse VoxelBody -> multiplayer looting -> bed respawn -> despawn.
    let (wood_id, _) = item_reg.get_by_name("wood_block").expect("wood_block");
    let (stone_id, _) = item_reg.get_by_name("stone_block").expect("stone_block");

    let mut inv = Inventory::default_player();
    assert!(
        inv.insert_stack(
            &item_reg,
            ItemStack {
                item: wood_id,
                count: 15,
                durability: None,
            },
        )
        .is_none()
    );
    let mut dead_loadout = EquipmentLoadout::default();
    dead_loadout.equip(
        ArmorSlot::Helmet,
        EquippedPiece::new(
            ItemStack {
                item: stone_id,
                count: 1,
                durability: None,
            },
            SuitEquipStats {
                armor: 10.0,
                ..SuitEquipStats::default()
            },
            100,
        ),
    );

    let mut corpses = CorpseRegistry::new(500);
    let mut bodies = BodyRegistry::new();
    let mut death_count = 0u32;
    let bed_pos = WorldPos {
        x: 42,
        y: 10,
        z: -7,
    };
    let respawn = RespawnPoint {
        bed: Some(bed_pos),
        planet_spawn: Some(WorldPos {
            x: 0,
            y: 5000,
            z: 0,
        }),
        world_spawn: WorldPos { x: 0, y: 0, z: 0 },
    };
    let death_pos = DVec3::new(12.5, 4.0, -3.5);
    let outcome = handle_death_and_respawn(
        PlayerId(1),
        death_pos,
        flesh_mat,
        respawn,
        None,
        &mut inv,
        &mut dead_loadout,
        &mut death_count,
        &mut corpses,
        &mut bodies,
        &mats,
        100,
        DEFAULT_CORPSE_DESPAWN_TICKS,
    );

    assert_eq!(death_count, 1);
    assert_eq!(
        outcome.respawn_pos, bed_pos,
        "bed must take respawn priority"
    );
    assert_eq!(outcome.fresh_body.voxel(), bed_pos);
    assert_eq!(outcome.fresh_stats.health, 100.0);
    assert_eq!(outcome.fresh_inventory.count_item(wood_id), 0);
    assert!(
        bodies.contains(outcome.corpse_body_id),
        "corpse VoxelBody must exist"
    );

    // Another player loots the corpse.
    let mut looter_inv = Inventory::default_player();
    let looted = corpses
        .loot_all(
            outcome.corpse_body_id,
            death_pos + DVec3::new(1.0, 0.0, 0.0),
            &mut looter_inv,
            &item_reg,
        )
        .expect("loot corpse");
    assert_eq!(looted.len(), 2);
    assert_eq!(looter_inv.count_item(wood_id), 15);
    assert_eq!(looter_inv.count_item(stone_id), 1);

    // Despawn after expiry tick removes both CorpseContainer and VoxelBody.
    let expired = corpses.despawn_expired(100 + DEFAULT_CORPSE_DESPAWN_TICKS, &mut bodies);
    assert_eq!(expired, vec![outcome.corpse_body_id]);
    assert!(!bodies.contains(outcome.corpse_body_id));
}

#[test]
fn hardness_tier_mining_world_crafting_melee_ballistics_and_explosives() {
    let mats = materials();
    let item_reg = items();
    let recipe_reg = recipes();

    let air_mat = mats.id_of("air").expect("air");
    let stone_mat = mats.id_of("stone").expect("stone");
    let dirt_mat = mats.id_of("dirt").expect("dirt");
    let iron_mat = mats.id_of("iron").expect("iron");
    let steel_mat = mats.id_of("steel").expect("steel");
    let furnace_mat = mats.id_of("furnace").expect("furnace");

    let (stone_pick, _) = item_reg
        .get_by_name("stone_pickaxe")
        .expect("stone_pickaxe");
    let (iron_pick, _) = item_reg.get_by_name("iron_pickaxe").expect("iron_pickaxe");
    let (iron_ore_item, _) = item_reg.get_by_name("iron_ore_block").expect("iron_ore");
    let (coal_item, _) = item_reg.get_by_name("coal_chunk").expect("coal_chunk");

    // --- 1. Hardness & tool-tier mining + durability break ---
    let mut world = VoxelWorld::new();
    let dirt_pos = WorldPos { x: 1, y: 0, z: 0 };
    let stone_pos = WorldPos { x: 2, y: 0, z: 0 };
    let steel_pos = WorldPos { x: 3, y: 0, z: 0 };
    world.set_voxel(dirt_pos, solid(dirt_mat)); // dirt hardness 1.5 (tier 0)
    world.set_voxel(stone_pos, solid(stone_mat)); // stone hardness 6.0 (tier 1)
    world.set_voxel(steel_pos, solid(steel_mat)); // steel hardness 6.5 (tier 2)

    let mut inv = Inventory::default_player();
    let mut session = MiningSession::default();
    let actor = DVec3::new(1.5, 0.5, 0.5);

    // Bare hand cannot mine stone (hardness 6.0 > tier 0 limit 2.5).
    assert!(matches!(
        step_mining(
            &mut session,
            actor,
            stone_pos,
            0,
            1.0,
            1.0,
            &mut world,
            &mats,
            &item_reg,
            &mut inv
        ),
        MineOutcome::InsufficientTier {
            required_tier: 1,
            tool_tier: 0,
            ..
        }
    ));

    // Bare hand CAN mine dirt (hardness 1.5 / (1.0 * 0.5) = 3.0 s).
    let dirt_res = step_mining(
        &mut session,
        actor,
        dirt_pos,
        0,
        1.0,
        3.1,
        &mut world,
        &mats,
        &item_reg,
        &mut inv,
    );
    assert!(matches!(
        dirt_res,
        MineOutcome::Harvested { material, .. } if material == dirt_mat
    ));

    // Equip stone pickaxe with 1 durability left in slot 0 -> mines stone, breaks on completion,
    // and cannot mine steel (hardness 6.5 > tier 1 limit 6.0).
    let mut pick_inv = Inventory::default_player();
    assert!(
        pick_inv
            .insert_stack(
                &item_reg,
                ItemStack {
                    item: stone_pick,
                    count: 1,
                    durability: Some(1),
                },
            )
            .is_none()
    );
    assert!(matches!(
        step_mining(
            &mut session,
            actor,
            steel_pos,
            0,
            1.0,
            10.0,
            &mut world,
            &mats,
            &item_reg,
            &mut pick_inv
        ),
        MineOutcome::InsufficientTier {
            required_tier: 2,
            tool_tier: 1,
            ..
        }
    ));

    let stone_time = compute_mine_time_seconds(6.0, 1.0, 1, 1.0);
    assert!((stone_time - 6.0).abs() < 1e-5);
    let partial = step_mining(
        &mut session,
        actor,
        stone_pos,
        0,
        1.0,
        3.0,
        &mut world,
        &mats,
        &item_reg,
        &mut pick_inv,
    );
    assert!(matches!(partial, MineOutcome::InProgress { .. }));
    let done = step_mining(
        &mut session,
        actor,
        stone_pos,
        0,
        1.0,
        3.0,
        &mut world,
        &mats,
        &item_reg,
        &mut pick_inv,
    );
    assert!(matches!(
        done,
        MineOutcome::Harvested {
            material,
            tool_broke: true,
            remaining_durability: Some(0),
            ..
        } if material == stone_mat
    ));
    assert_eq!(
        pick_inv.count_item(stone_pick),
        0,
        "broken tool must be removed"
    );
    assert_eq!(
        pick_inv.count_material(&item_reg, stone_mat),
        1,
        "harvested stone must enter inventory"
    );

    // Iron pickaxe (tier 2, efficiency 2.0) mines steel (hardness 6.5) in 6.5 / (2*1.5) = 2.167 s.
    assert!(
        pick_inv
            .insert_stack(
                &item_reg,
                ItemStack {
                    item: iron_pick,
                    count: 1,
                    durability: None,
                },
            )
            .is_none()
    );
    // Iron pickaxe was placed in slot 1 (slot 0 holds the harvested stone block).
    let steel_res = step_mining(
        &mut session,
        actor,
        steel_pos,
        1,
        1.0,
        2.3,
        &mut world,
        &mats,
        &item_reg,
        &mut pick_inv,
    );
    assert!(matches!(
        steel_res,
        MineOutcome::Harvested {
            material,
            tool_broke: false,
            remaining_durability: Some(191),
            ..
        } if material == steel_mat
    ));

    // --- 2. World-interaction machine crafting I/O + dropped item decay ---
    let mut crafter_inv = Inventory::default_player();
    assert!(
        crafter_inv
            .insert_stack(
                &item_reg,
                ItemStack {
                    item: iron_ore_item,
                    count: 2,
                    durability: None,
                },
            )
            .is_none()
    );
    assert!(
        crafter_inv
            .insert_stack(
                &item_reg,
                ItemStack {
                    item: coal_item,
                    count: 3,
                    durability: None,
                },
            )
            .is_none()
    );

    let furnace_pos = WorldPos { x: 2, y: 0, z: 0 };
    let mut furnace = MachineState {
        recipe: recipe_reg.first_for_machine_material(furnace_mat),
        progress: 0,
        input_buffer: std::iter::empty().collect(),
        output_buffer: std::iter::empty().collect(),
        powered: true,
        temperature: 293,
    };

    // Insert ore (slot 0) and coal fuel (slot 1, repeated to reach >= 900 K).
    insert_held_item_into_machine(
        actor,
        furnace_pos,
        &mut furnace,
        4,
        &mut crafter_inv,
        0,
        1,
        &item_reg,
    )
    .expect("insert ore");
    insert_held_item_into_machine(
        actor,
        furnace_pos,
        &mut furnace,
        4,
        &mut crafter_inv,
        1,
        1,
        &item_reg,
    )
    .expect("insert fuel 1");
    insert_held_item_into_machine(
        actor,
        furnace_pos,
        &mut furnace,
        4,
        &mut crafter_inv,
        1,
        1,
        &item_reg,
    )
    .expect("insert fuel 2");
    assert!(furnace.temperature >= 900);

    for _ in 0..200 {
        let _ = furnace.tick(&recipe_reg, &item_reg);
    }
    extract_output_from_machine(
        actor,
        furnace_pos,
        &mut furnace,
        &mut crafter_inv,
        &item_reg,
    )
    .expect("extract smelted iron");
    assert_eq!(crafter_inv.count_material(&item_reg, iron_mat), 1);

    let mut drops = DroppedItemRegistry::default();
    assert!(
        drops
            .drop_from_inventory(
                WorldPos { x: 1, y: 0, z: 0 },
                iron_ore_item,
                1,
                &mut crafter_inv,
                10
            )
            .is_some()
    );
    assert_eq!(drops.despawn_expired(10 + DROPPED_ITEM_DECAY_TICKS), 1);

    // --- 3. Melee combat ---
    let target = CombatTarget {
        id: 77,
        feet_pos: DVec3::new(3.0, 0.0, 0.0),
        up: DVec3::Y,
        right: DVec3::Z,
        radius_m: 0.35,
        height_m: 1.8,
    };
    let hit = perform_melee_strike(
        DVec3::new(1.2, 1.6, 0.0),
        DVec3::X,
        1,
        1.0,
        &[target],
        &world,
        &mats,
        &item_reg,
        &mut pick_inv,
    )
    .expect("melee hit");
    assert_eq!(hit.target_id, 77);
    assert_eq!(hit.hit_part, BodyPart::Head);
    assert!(hit.knockback_impulse_ns.x > 0.0);

    // --- 4. Ballistic VoxelBody projectile (radial gravity + aerodynamic drag + voxel impact) ---
    let mut bodies = BodyRegistry::new();
    let mut projectiles = ProjectileManager::default();
    let gravity = GravitySource {
        center: WorldPos {
            x: 0,
            y: -5000,
            z: 0,
        },
        surface_radius_m: 5000.0,
        surface_gravity_mps2: 9.81,
        soi_radius_m: 20_000.0,
    };

    // Compare air drag vs vacuum speed after 1 second of horizontal flight.
    let mut vac_world = VoxelWorld::new();
    let mut air_world = VoxelWorld::new();
    for x in 0..=60 {
        for y in -5..=10 {
            air_world.set_voxel(
                WorldPos { x, y, z: 0 },
                Voxel::new(0, air_mat, 128, 293.0, 101_325.0),
            );
        }
    }
    let vac_id = projectiles.spawn(
        PlayerId(1),
        DVec3::new(0.5, 5.5, 0.5),
        DVec3::new(40.0, 0.0, 0.0),
        ProjectileSpec::arrow(),
        &mut bodies,
        &mats,
    );
    let mut air_projs = ProjectileManager::new(150_000);
    let air_id = air_projs.spawn(
        PlayerId(1),
        DVec3::new(0.5, 5.5, 0.5),
        DVec3::new(40.0, 0.0, 0.0),
        ProjectileSpec::arrow(),
        &mut bodies,
        &mats,
    );
    for _ in 0..10 {
        projectiles.step_all(
            &mut vac_world,
            &mats,
            Some(&gravity),
            &[],
            &mut bodies,
            0.05,
        );
        air_projs.step_all(
            &mut air_world,
            &mats,
            Some(&gravity),
            &[],
            &mut bodies,
            0.05,
        );
    }
    let vac_body = bodies.get(vac_id).expect("vac projectile");
    let air_body = bodies.get(air_id).expect("air projectile");
    assert!(
        vac_body.velocity.y < -3.0,
        "radial gravity must curve trajectory downward"
    );
    assert!(
        air_body.velocity.x < vac_body.velocity.x - 0.1,
        "atmospheric drag must decelerate projectile vs vacuum"
    );

    // Railgun slug destroys stone wall voxel on impact.
    let mut impact_world = VoxelWorld::new();
    let wall_pos = WorldPos { x: 8, y: 5, z: 0 };
    impact_world.set_voxel(wall_pos, solid(stone_mat)); // stone hardness 6.0 <= railgun limit 6.0
    let slug_id = projectiles.spawn(
        PlayerId(1),
        DVec3::new(1.5, 5.5, 0.5),
        DVec3::new(60.0, 0.0, 0.0),
        ProjectileSpec::railgun_slug(),
        &mut bodies,
        &mats,
    );
    let mut terrain_hit = None;
    for _ in 0..20 {
        for imp in projectiles.step_all(
            &mut impact_world,
            &mats,
            Some(&gravity),
            &[],
            &mut bodies,
            0.02,
        ) {
            if let ProjectileImpact::Terrain { body_id, .. } = imp
                && body_id == slug_id
            {
                terrain_hit = Some(imp);
            }
        }
    }
    assert!(matches!(
        terrain_hit,
        Some(ProjectileImpact::Terrain {
            voxel_pos,
            voxel_destroyed: true,
            ..
        }) if voxel_pos == wall_pos
    ));
    assert_eq!(impact_world.get_voxel(wall_pos).material, 0);
    assert!(
        !bodies.contains(slug_id),
        "projectile VoxelBody must despawn after impact"
    );

    // --- 5. Timed voxel-destroying explosive with inverse-square impulse ---
    let mut blast_world = flat_floor_world(6, 0, stone_mat); // stone floor (hardness 6.0 <= TNT 6.0)
    let reinforced = WorldPos { x: 1, y: 0, z: 0 };
    blast_world.set_voxel(reinforced, solid(steel_mat)); // steel (hardness 6.5 > TNT 6.0) survives!

    let mut blast_bodies = BodyRegistry::new();
    let mut near_body = VoxelBody::new(901);
    near_body.position = DVec3::new(1.5, 1.5, 0.5);
    let mut c = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
    c.set_material(LocalPos::new(0, 0, 0), stone_mat);
    near_body.insert_chunk(ChunkCoord { x: 0, y: 0, z: 0 }, c);
    near_body.recompute_mass_properties(&mats);
    near_body.mass = 10.0;
    let mut far_body = near_body.clone();
    far_body.id = 902;
    far_body.position = DVec3::new(3.5, 1.5, 0.5);
    blast_bodies.insert(near_body);
    blast_bodies.insert(far_body);

    let mut explosives = ExplosiveManager::default();
    explosives.place(
        PlayerId(1),
        WorldPos { x: 0, y: 1, z: 0 },
        ExplosiveSpec::tnt(),
    );
    // Tick 2.9 s -> not yet detonated.
    let pre = explosives.step_all(&mut blast_world, &mats, None, &[], &mut blast_bodies, 2.9);
    assert_eq!(pre.len(), 0);
    // Tick final 0.2 s -> detonates!
    let reports = explosives.step_all(&mut blast_world, &mats, None, &[], &mut blast_bodies, 0.2);
    assert_eq!(reports.len(), 1);
    assert!(
        !reports[0].destroyed_voxels.is_empty(),
        "TNT must destroy stone voxels within blast radius"
    );
    assert_eq!(
        blast_world
            .get_voxel(WorldPos { x: 0, y: 0, z: 0 })
            .material,
        0,
        "stone directly under TNT must be destroyed"
    );
    assert_eq!(
        blast_world.get_voxel(reinforced).material,
        steel_mat,
        "hard steel voxel above max_destructible_hardness must survive"
    );
    let near_v = blast_bodies.get(901).expect("near body").velocity.length();
    let far_v = blast_bodies.get(902).expect("far body").velocity.length();
    assert!(
        near_v > far_v * 2.0 && far_v > 0.0,
        "blast impulse must follow inverse-square falloff: near={near_v}, far={far_v}"
    );
}

#[test]
fn atomic_face_to_face_trade_rollbacks_powered_terminals_and_radio_beacons() {
    let item_reg = items();
    let (wood_id, _) = item_reg.get_by_name("wood_block").expect("wood");
    let (iron_id, _) = item_reg.get_by_name("iron_block").expect("iron");
    let (stone_id, _) = item_reg.get_by_name("stone_block").expect("stone");

    let alice = PlayerId(1);
    let bob = PlayerId(2);
    let charlie = PlayerId(3);
    let pos_a = DVec3::new(0.0, 0.0, 0.0);
    let pos_b = DVec3::new(2.0, 0.0, 0.0);

    let mut inv_a = Inventory::default_player();
    let mut inv_b = Inventory::default_player();
    assert!(
        inv_a
            .insert_stack(
                &item_reg,
                ItemStack {
                    item: wood_id,
                    count: 20,
                    durability: None,
                },
            )
            .is_none()
    );
    assert!(
        inv_b
            .insert_stack(
                &item_reg,
                ItemStack {
                    item: iron_id,
                    count: 10,
                    durability: None,
                },
            )
            .is_none()
    );

    let mut f2f = FaceToFaceTradeManager::default();

    // --- 1. Atomic face-to-face trade happy path ---
    let sid = f2f
        .request_trade(alice, bob, pos_a, pos_b, 10)
        .expect("request");
    f2f.accept_request(sid, bob, pos_a, pos_b).expect("accept");
    f2f.set_offer(
        sid,
        alice,
        vec![ItemStack {
            item: wood_id,
            count: 8,
            durability: None,
        }],
        &inv_a,
    )
    .expect("offer a");
    f2f.set_offer(
        sid,
        bob,
        vec![ItemStack {
            item: iron_id,
            count: 3,
            durability: None,
        }],
        &inv_b,
    )
    .expect("offer b");

    assert_eq!(
        f2f.confirm(
            sid, alice, pos_a, pos_b, &mut inv_a, &mut inv_b, &item_reg, 11
        )
        .expect("confirm a"),
        TradeConfirmResult::AwaitingCounterparty
    );
    let done = f2f
        .confirm(
            sid, bob, pos_a, pos_b, &mut inv_a, &mut inv_b, &item_reg, 12,
        )
        .expect("confirm b");
    assert!(matches!(done, TradeConfirmResult::Completed(_)));
    assert_eq!(inv_a.count_item(wood_id), 12);
    assert_eq!(inv_a.count_item(iron_id), 3);
    assert_eq!(inv_b.count_item(wood_id), 8);
    assert_eq!(inv_b.count_item(iron_id), 7);
    assert_eq!(f2f.audit_log().len(), 1);

    // --- 2. Tamper rollback: party modifies inventory after offering -> zero mutation ---
    let sid_tamper = f2f
        .request_trade(alice, bob, pos_a, pos_b, 20)
        .expect("request 2");
    f2f.accept_request(sid_tamper, bob, pos_a, pos_b)
        .expect("accept 2");
    f2f.set_offer(
        sid_tamper,
        alice,
        vec![ItemStack {
            item: wood_id,
            count: 10,
            durability: None,
        }],
        &inv_a,
    )
    .expect("offer a2");
    f2f.set_offer(
        sid_tamper,
        bob,
        vec![ItemStack {
            item: iron_id,
            count: 5,
            durability: None,
        }],
        &inv_b,
    )
    .expect("offer b2");
    f2f.confirm(
        sid_tamper, alice, pos_a, pos_b, &mut inv_a, &mut inv_b, &item_reg, 21,
    )
    .expect("confirm a2");

    // Alice secretly drops 5 wood before Bob confirms (only 7 left < 10 offered).
    inv_a.extract_item(wood_id, 5);
    let snap_a = inv_a.clone();
    let snap_b = inv_b.clone();
    let err = f2f
        .confirm(
            sid_tamper, bob, pos_a, pos_b, &mut inv_a, &mut inv_b, &item_reg, 22,
        )
        .expect_err("must roll back on tamper");
    assert_eq!(
        err,
        TradeError::RolledBack(TradeRollbackReason::InventoryTampered)
    );
    assert_eq!(
        inv_a, snap_a,
        "alice inventory must be untouched on rollback"
    );
    assert_eq!(inv_b, snap_b, "bob inventory must be untouched on rollback");

    // --- 3. Disconnect rollback ---
    let sid_dc = f2f
        .request_trade(alice, bob, pos_a, pos_b, 30)
        .expect("request 3");
    f2f.accept_request(sid_dc, bob, pos_a, pos_b)
        .expect("accept 3");
    assert_eq!(f2f.on_player_disconnect(bob), Some(sid_dc));
    assert_eq!(
        f2f.session(sid_dc).expect("session").state,
        TradeSessionState::RolledBack(TradeRollbackReason::PlayerDisconnected)
    );

    // --- 4. Territory- & power-scoped MarketTerminal + order matching ---
    let mut terminal = MarketTerminal::new(
        10,
        WorldPos { x: 0, y: 0, z: 0 },
        TerritoryScope::guild_only(1, alice, 99),
        100,
        stone_id, // stone blocks as commodity currency
    );
    let mut seller_inv = Inventory::default_player();
    let mut buyer_inv = Inventory::default_player();
    assert!(
        seller_inv
            .insert_stack(
                &item_reg,
                ItemStack {
                    item: iron_id,
                    count: 10,
                    durability: None,
                },
            )
            .is_none()
    );
    assert!(
        buyer_inv
            .insert_stack(
                &item_reg,
                ItemStack {
                    item: stone_id,
                    count: 50,
                    durability: None,
                },
            )
            .is_none()
    );

    // Unpowered terminal rejects orders.
    assert_eq!(
        terminal.post_sell_order(
            alice,
            Some(99),
            ItemStack {
                item: iron_id,
                count: 5,
                durability: None,
            },
            20,
            &mut seller_inv,
            40,
        ),
        Err(TradeError::TerminalUnpowered)
    );

    // Power up terminal via PowerNetwork.
    let mut grid = PowerNetwork {
        id: 100,
        generators: std::iter::once(WorldPos { x: 0, y: 0, z: 0 }).collect(),
        consumers: std::iter::once(WorldPos { x: 1, y: 0, z: 0 }).collect(),
        total_supply: 0.0,
        total_demand: 0.0,
        satisfaction: 0.0,
    };
    grid.rebalance(100.0, 100.0);
    terminal.sync_power(&grid);
    assert!(terminal.is_powered());

    // Outsider (guild None) denied access to GuildOnly terminal.
    assert_eq!(
        terminal.post_buy_order(charlie, None, iron_id, 5, 25, &mut buyer_inv, 41),
        Err(TradeError::TerritoryAccessDenied)
    );

    // Alice posts sell order for 5 iron @ 20 stone; guildmate Bob posts buy order @ 25 stone ->
    // auto-matches at ask price 20 with 5 stone refund!
    let sell_res = terminal
        .post_sell_order(
            alice,
            Some(99),
            ItemStack {
                item: iron_id,
                count: 5,
                durability: None,
            },
            20,
            &mut seller_inv,
            42,
        )
        .expect("post sell");
    assert!(matches!(sell_res, OrderPostResult::Posted { .. }));
    assert_eq!(seller_inv.count_item(iron_id), 5, "5 iron escrowed");

    let buy_res = terminal
        .post_buy_order(bob, Some(99), iron_id, 5, 25, &mut buyer_inv, 43)
        .expect("auto-match buy");
    assert!(matches!(buy_res, OrderPostResult::Matched { .. }));
    terminal
        .claim_payouts(alice, &mut seller_inv, &item_reg)
        .expect("claim alice");
    terminal
        .claim_payouts(bob, &mut buyer_inv, &item_reg)
        .expect("claim bob");
    assert_eq!(seller_inv.count_item(stone_id), 20);
    assert_eq!(buyer_inv.count_item(iron_id), 5);
    assert_eq!(
        buyer_inv.count_item(stone_id),
        30,
        "25 escrowed - 20 paid = 5 refunded -> 30 left"
    );

    // --- 5. Radio TradeBeacon long-range relay ---
    let mut remote_terminal = MarketTerminal::new(
        20,
        WorldPos { x: 200, y: 0, z: 0 },
        TerritoryScope::public(2, alice),
        200,
        stone_id,
    );
    let mut remote_grid = PowerNetwork {
        id: 200,
        generators: std::iter::once(WorldPos { x: 200, y: 0, z: 0 }).collect(),
        consumers: std::iter::empty().collect(),
        total_supply: 0.0,
        total_demand: 0.0,
        satisfaction: 0.0,
    };
    remote_grid.rebalance(50.0, 50.0);
    remote_terminal.sync_power(&remote_grid);
    let posted = remote_terminal
        .post_sell_order(
            alice,
            None,
            ItemStack {
                item: iron_id,
                count: 4,
                durability: None,
            },
            15,
            &mut seller_inv,
            50,
        )
        .expect("remote sell");
    let OrderPostResult::Posted { order_id } = posted else {
        panic!("expected posted sell order");
    };

    let mut terminals = FxHashMap::default();
    terminals.insert(10, terminal);
    terminals.insert(20, remote_terminal);

    let mut beacons = TradeBeaconNetwork::default();
    beacons.register(TradeBeacon {
        id: 1,
        terminal_id: 10,
        position: WorldPos { x: 0, y: 0, z: 0 },
        signal_range_m: 300.0,
        power_network_id: 100,
        power_satisfaction: 1.0,
    });
    beacons.register(TradeBeacon {
        id: 2,
        terminal_id: 20,
        position: WorldPos { x: 200, y: 0, z: 0 },
        signal_range_m: 300.0,
        power_network_id: 200,
        power_satisfaction: 1.0,
    });
    // Out-of-range beacon at x = 1000 must not appear.
    beacons.register(TradeBeacon {
        id: 3,
        terminal_id: 20,
        position: WorldPos {
            x: 1000,
            y: 0,
            z: 0,
        },
        signal_range_m: 300.0,
        power_network_id: 200,
        power_satisfaction: 1.0,
    });

    let listings = beacons
        .discover_remote_listings(1, &terminals, bob, Some(99))
        .expect("discover remote");
    assert_eq!(listings.len(), 1);
    assert_eq!(listings[0].source_beacon_id, 2);
    assert_eq!(listings[0].order.order_id, order_id);

    // Fulfill relayed order over radio beacons atomically.
    beacons
        .fulfill_relayed_sell_order(
            1,
            2,
            order_id,
            bob,
            Some(99),
            &mut buyer_inv,
            &mut terminals,
            &item_reg,
            51,
        )
        .expect("relayed trade");
    assert_eq!(buyer_inv.count_item(iron_id), 9);
    assert_eq!(buyer_inv.count_item(stone_id), 15);
    assert_eq!(
        terminals.get(&20).expect("remote").pending_payouts(alice)[0].count,
        15
    );
}

#[test]
fn integrated_player_sim_actor_runs_full_survival_and_respawn_loop() {
    let mats = materials();
    let stone_mat = mats.id_of("stone").expect("stone");
    let flesh_mat = mats.id_of("flesh").expect("flesh");
    let world = flat_floor_world(6, -1, stone_mat);
    let gravity = GravitySource {
        center: WorldPos {
            x: 0,
            y: -5000,
            z: 0,
        },
        surface_radius_m: 5000.0,
        surface_gravity_mps2: 9.81,
        soi_radius_m: 20_000.0,
    };

    let mut actor = PlayerSimActor::spawn(
        PlayerId(42),
        WorldPos { x: 0, y: 0, z: 0 },
        flesh_mat,
        Some(&gravity),
    );
    actor.respawn.bed = Some(WorldPos { x: 5, y: 0, z: 5 });
    let mut corpses = CorpseRegistry::new(700);
    let mut bodies = BodyRegistry::new();

    // Lethal vacuum suffocation triggers automatic corpse drop and bed respawn.
    actor.stats.oxygen = 0.0;
    actor.stats.health = 2.0;
    let out = actor.step(
        &world,
        &mats,
        Some(&gravity),
        &[],
        PlayerMoveInput::default(),
        SurvivalEnvironment::space_vacuum(),
        &mut corpses,
        &mut bodies,
        500,
        1.0,
    );
    assert!(out.survival.dead);
    let corpse_id = out
        .respawned_corpse_id
        .expect("should spawn corpse and respawn");
    assert!(bodies.contains(corpse_id));
    assert_eq!(actor.death_count, 1);
    assert_eq!(actor.body.voxel(), WorldPos { x: 5, y: 0, z: 5 });
    assert_eq!(actor.stats.health, 100.0);
}
