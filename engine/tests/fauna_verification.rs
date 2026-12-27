//! Verification suite for GitHub issue #34:
//! - Binary `MagicaVoxel` `.vox` parser/serializer round-trip & planet-specific archetypes
//! - Multi-voxel creature `VoxelBody`, capability degradation, & 6-connected limb fracture
//! - Two-level chunk-face connectivity + 3D JPS pathfinding across all 5 locomotion modes
//!   with strict 50,000-expansion/tick round-robin budget and terrain-change re-planning
//! - Trait-based `BehaviourCondition`/`BehaviourAction` DAGs covering all 8 templates,
//!   shared subgraphs, cycle rejection, and custom trait extensions
//! - FOV sight rays, `sound_absorption`-attenuated hearing, wind/rain scent trails,
//!   photophobia, and SI kelvin thermal preference
//! - Target-armour melee mitigation (NEVER attacker armour)
//! - 4-tier 128-chunk LOD and deterministic `CREATURE_TABLE` freeze/restore

use cosmos_compiled_assets as compiled_assets;
use cosmos_core::coord::{CHUNK_SIZE_I64, ChunkCoord, WorldPos};
use cosmos_core::creature::{CreatureDef, CreatureRegistry, LocomotionType, PartFunction};
use cosmos_core::direction::Direction;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::Voxel;
use cosmos_engine::fauna::{
    ALL_BEHAVIOUR_TEMPLATES, ActionStatus, BehaviourAction, BehaviourCondition, BehaviourContext,
    BehaviourDag, BehaviourDagBuilder, BehaviourDagError, BehaviourDagRegistry, BehaviourIntent,
    CompositeNode, ConditionResult, CreatureBody, CreatureFreezeRecord, CreatureNeeds,
    CreatureVariationInstance, DEFAULT_GLOBAL_EXPANSION_BUDGET_PER_TICK, DagNode, FaunaArchetype,
    FaunaManager, FaunaPlayerTarget, HearingResult, LodTier, NodeId, PathfindingScheduler,
    PhysicsLod, PlanetaryFrame, RenderLod, ScentEnvironment, ScentTrailStore, SightResult,
    SmellResult, SoundEvent, SoundEventKind, ThermalComfort, VOX_DEFAULT_VERSION, VoxDict,
    VoxError, VoxFile, VoxGroupNode, VoxModel, VoxSceneNode, VoxShapeModel, VoxShapeNode,
    VoxTransformNode, VoxVoxel, build_archetype_vox, build_procedural_vox_for_body_plan,
    compute_acoustic_wall_transmittance, compute_melee_damage, default_vox_palette,
    estimate_light_level, evaluate_hearing, evaluate_sight, evaluate_smell,
    evaluate_thermal_comfort, is_photophobic_discomfort, region_contains,
};
use cosmos_storage::StorageDatabase;
use cosmos_voxel::VoxelWorld;
use glam::{DVec3, Vec3};
use tempfile::tempdir;

const STONE: u16 = 2;
const DIRT: u16 = 3;
const IRON: u16 = 4;
const WATER: u16 = 5;
const FLESH: u16 = 32;

fn materials() -> MaterialRegistry {
    compiled_assets::materials()
}

fn creatures() -> CreatureRegistry {
    compiled_assets::creatures()
}

fn default_context(position: WorldPos) -> BehaviourContext {
    BehaviourContext {
        creature_id: 1,
        tick: 100,
        up: Direction::PosY,
        home_up: Direction::PosY,
        wander_seed: 1,
        position,
        home: position,
        health: 100.0,
        max_health: 100.0,
        base_damage: 20.0,
        needs: CreatureNeeds::default(),
        capabilities: cosmos_engine::fauna::CapabilityStatus {
            perception_multiplier: 1.0,
            locomotion_multiplier: 1.0,
            attack_multiplier: 1.0,
            core_integrity: 1.0,
            core_destroyed: false,
        },
        sight: SightResult {
            visible: false,
            in_fov: false,
            visibility_fraction: 0.0,
            distance_m: 100.0,
            obstructed_at: None,
        },
        hearing: HearingResult {
            heard: false,
            perceived_intensity: 0.0,
            wall_transmittance: 1.0,
            solid_voxels_crossed: 0,
            distance_m: 100.0,
        },
        heard_origin: None,
        smell: SmellResult {
            detected: false,
            strongest_sample: None,
            perceived_strength: 0.0,
        },
        light_level: 0.5,
        photophobic_discomfort: false,
        thermal_comfort: ThermalComfort::InRange {
            temperature_k: 293.0,
        },
        is_nighttime: false,
        target_id: Some(7),
        target_pos: Some(WorldPos {
            x: position.x + 2,
            y: position.y,
            z: position.z,
        }),
        target_armor: 0.0,
        allies_nearby: 0,
        nearest_ally_pos: None,
        patrol_index: 0,
        intents: Vec::new(),
    }
}

fn build_flat_floor(
    world: &mut VoxelWorld,
    x_range: std::ops::RangeInclusive<i64>,
    z_range: std::ops::RangeInclusive<i64>,
    y: i64,
    material: u16,
) {
    for z in z_range {
        for x in x_range.clone() {
            let _ = world.set_voxel(WorldPos { x, y, z }, Voxel::solid(material));
        }
    }
}

#[derive(Debug)]
struct CustomFullMoonCond;

impl BehaviourCondition for CustomFullMoonCond {
    fn name(&self) -> &'static str {
        "CustomFullMoon"
    }
    fn evaluate(&self, ctx: &BehaviourContext) -> ConditionResult {
        ConditionResult::from_bool(ctx.is_nighttime && ctx.tick.is_multiple_of(10))
    }
}

#[derive(Debug)]
struct CustomHowlAction;

impl BehaviourAction for CustomHowlAction {
    fn name(&self) -> &'static str {
        "CustomHowl"
    }
    fn step(&self, ctx: &mut BehaviourContext, _dt: f32) -> ActionStatus {
        ctx.intents
            .push(BehaviourIntent::CallAllies { radius: 64.0 });
        ActionStatus::Success
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn vox_binary_round_trip_with_scene_graph_and_all_planet_archetypes() {
    // 1. Construct a multi-model .vox file with PACK, SIZE, XYZI, RGBA, nTRN, nGRP, nSHP.
    let mut trn_attrs = VoxDict::new();
    trn_attrs.insert("_name".to_owned(), "wolf_root".to_owned());
    let mut frame = VoxDict::new();
    frame.insert("_t".to_owned(), "2 0 4".to_owned());
    frame.insert("_r".to_owned(), "4".to_owned());

    let mut shp_attrs = VoxDict::new();
    shp_attrs.insert("_name".to_owned(), "wolf_head".to_owned());

    let original = VoxFile {
        version: VOX_DEFAULT_VERSION,
        models: vec![
            VoxModel {
                size: [4, 4, 6],
                voxels: vec![
                    VoxVoxel {
                        x: 1,
                        y: 1,
                        z: 1,
                        color_index: 1,
                    },
                    VoxVoxel {
                        x: 2,
                        y: 1,
                        z: 2,
                        color_index: 8,
                    },
                    VoxVoxel {
                        x: 3,
                        y: 2,
                        z: 5,
                        color_index: 9,
                    },
                ],
            },
            VoxModel {
                size: [2, 2, 2],
                voxels: vec![VoxVoxel {
                    x: 0,
                    y: 0,
                    z: 0,
                    color_index: 6,
                }],
            },
        ],
        palette: default_vox_palette(),
        scene_nodes: vec![
            VoxSceneNode::Transform(VoxTransformNode {
                node_id: 0,
                attributes: trn_attrs,
                child_node_id: 1,
                reserved_id: -1,
                layer_id: 0,
                frames: vec![frame],
            }),
            VoxSceneNode::Group(VoxGroupNode {
                node_id: 1,
                attributes: VoxDict::new(),
                child_node_ids: vec![2],
            }),
            VoxSceneNode::Shape(VoxShapeNode {
                node_id: 2,
                attributes: shp_attrs,
                models: vec![
                    VoxShapeModel {
                        model_id: 0,
                        attributes: VoxDict::new(),
                    },
                    VoxShapeModel {
                        model_id: 1,
                        attributes: VoxDict::new(),
                    },
                ],
            }),
        ],
    };

    let bytes = original.to_bytes();
    let parsed = VoxFile::from_bytes(&bytes).expect("parse serialized .vox");
    assert_eq!(parsed, original);

    // 2. Reject invalid magic cleanly.
    let bad = VoxFile::from_bytes(b"NOPE\x96\x00\x00\x00");
    assert!(matches!(bad, Err(VoxError::InvalidMagic(_))));

    // 3. Verify every planet-specific archetype generates deterministically and round-trips.
    let mut planet_types = std::collections::BTreeSet::new();
    for &arch in FaunaArchetype::all() {
        planet_types.insert(arch.planet_type());
        let vox_a = build_archetype_vox(arch);
        let vox_b = build_archetype_vox(arch);
        assert_eq!(
            vox_a,
            vox_b,
            "archetype {} must be deterministic",
            arch.species_name()
        );
        assert_ne!(vox_a.models[0].voxels.len(), 0);
        let rt = VoxFile::from_bytes(&vox_a.to_bytes()).expect("archetype .vox round-trip");
        assert_eq!(rt, vox_a);
    }
    for required_planet in [
        "starter",
        "desert",
        "frozen",
        "volcanic",
        "radiation",
        "gas_giant",
    ] {
        assert!(
            planet_types.contains(required_planet),
            "missing planet archetype roster for {required_planet}"
        );
    }

    // 4. Verify all assets/creatures.toml species produce non-empty voxels in every defined body part.
    for def in creatures().iter() {
        let arch = FaunaArchetype::from_name_or_template(&def.body_plan.template);
        let vox = build_procedural_vox_for_body_plan(&def.body_plan, arch);
        let round_trip = VoxFile::from_bytes(&vox.to_bytes()).expect("species .vox round-trip");
        assert_eq!(round_trip, vox);
        for part in &def.body_plan.parts {
            let count = vox.models[0]
                .voxels
                .iter()
                .filter(|v| region_contains(part.region, [v.x, v.y, v.z]))
                .count();
            assert!(
                count > 0,
                "species {} part {} has zero voxels in generated .vox",
                def.name,
                part.name
            );
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn multi_voxel_body_capability_degradation_and_limb_fracture() {
    let mats = materials();
    let reg = creatures();
    let wolf = reg.get_by_name("wolf").expect("wolf in creatures.toml");
    let vox = build_procedural_vox_for_body_plan(&wolf.body_plan, Some(FaunaArchetype::Wolf));

    // Deterministic procedural variation check.
    let var_a = CreatureVariationInstance::sample(
        42,
        ChunkCoord { x: 1, y: 0, z: -2 },
        120,
        wolf.body_plan.variation,
        "wolf:1",
    );
    let var_b = CreatureVariationInstance::sample(
        42,
        ChunkCoord { x: 1, y: 0, z: -2 },
        120,
        wolf.body_plan.variation,
        "wolf:1",
    );
    assert_eq!(var_a, var_b);
    assert!(var_a.size_scale >= wolf.body_plan.variation.size_scale[0]);
    assert!(var_a.size_scale <= wolf.body_plan.variation.size_scale[1]);

    let mut body = CreatureBody::from_vox(
        1,
        DVec3::new(10.0, 2.0, 10.0),
        &wolf.body_plan,
        &vox,
        FLESH,
        var_a,
        &mats,
    );
    assert!(body.voxel_count() > 20);
    assert!(body.physics_body.mass > 0.0);

    let initial_caps = body.capabilities();
    assert!((initial_caps.perception_multiplier - 1.0).abs() < 1e-5);
    assert!((initial_caps.locomotion_multiplier - 1.0).abs() < 1e-5);
    assert!((initial_caps.attack_multiplier - 1.0).abs() < 1e-5);

    // Destroy > 50% of head voxels -> perception drops to <= 0.5 while > 0.0.
    let head_initial = body.part("head").expect("head part").initial_voxels;
    let remove_count = (head_initial * 6) / 10 + 1;
    let head_outcome = body.damage_part_voxels("head", remove_count, &mats);
    assert!(head_outcome.directly_destroyed > 0);
    assert!(
        head_outcome.capabilities.perception_multiplier <= 0.5,
        "destroying >50% of head voxels must at least halve perception, got {}",
        head_outcome.capabilities.perception_multiplier
    );

    // Destroy remaining jaws voxels -> attack capability drops to 0.0.
    let jaws_rem = body.part("jaws").expect("jaws part").remaining_voxels;
    let jaws_outcome = body.damage_part_voxels("jaws", jaws_rem, &mats);
    assert!(
        jaws_outcome.capabilities.attack_multiplier < 1e-5,
        "destroying all jaws voxels must eliminate attack capability"
    );

    // Test clean 6-connected limb fracture: create a body with torso + bridge + detached leg,
    // sever the 1-voxel joint bridge, and verify the leg becomes independent falling VoxelBody debris.
    let custom_plan = cosmos_core::creature::BodyPlan {
        size: [10, 6, 10],
        template: "custom_fracture.vox".to_owned(),
        variation: wolf.body_plan.variation,
        parts: vec![
            cosmos_engine::fauna::body_part_def("torso", [2, 2, 2], [4, 4, 4], PartFunction::Core),
            cosmos_engine::fauna::body_part_def(
                "leg",
                [6, 0, 2],
                [8, 2, 4],
                PartFunction::Locomotion { speed_factor: 1.0 },
            ),
        ],
    };
    let mut custom_voxels = Vec::new();
    // 3x3x3 torso block
    for z in 2..=4 {
        for y in 2..=4 {
            for x in 2..=4 {
                custom_voxels.push(VoxVoxel {
                    x,
                    y,
                    z,
                    color_index: 1,
                });
            }
        }
    }
    // Single-voxel bridge at (5, 2, 3) connecting torso to leg
    custom_voxels.push(VoxVoxel {
        x: 5,
        y: 2,
        z: 3,
        color_index: 1,
    });
    // 3x3x3 leg block at x=6..=8, y=0..=2, z=2..=4
    for z in 2..=4 {
        for y in 0..=2 {
            for x in 6..=8 {
                custom_voxels.push(VoxVoxel {
                    x,
                    y,
                    z,
                    color_index: 3,
                });
            }
        }
    }
    let custom_vox = VoxFile {
        version: VOX_DEFAULT_VERSION,
        models: vec![VoxModel {
            size: [10, 6, 10],
            voxels: custom_voxels,
        }],
        palette: default_vox_palette(),
        scene_nodes: Vec::new(),
    };
    let mut frac_body = CreatureBody::from_vox(
        99,
        DVec3::new(0.0, 10.0, 0.0),
        &custom_plan,
        &custom_vox,
        STONE,
        var_a,
        &mats,
    );
    assert_eq!(frac_body.capabilities().locomotion_multiplier, 1.0);

    // Sever ONLY the bridge voxel (5, 2, 3).
    let frac_outcome = frac_body.remove_voxels(&[[5, 2, 3]], &mats);
    assert_eq!(frac_outcome.directly_destroyed, 1);
    assert_eq!(
        frac_outcome.severed_voxels, 27,
        "entire 3x3x3 leg must detach"
    );
    assert_eq!(frac_outcome.debris.len(), 1);
    assert_eq!(frac_outcome.debris[0].voxel_count, 27);
    assert!(
        frac_outcome.debris[0]
            .severed_part_names
            .contains(&"leg".to_owned())
    );
    assert!(frac_outcome.debris[0].body.mass > 0.0);
    assert_eq!(
        frac_outcome.capabilities.locomotion_multiplier, 0.0,
        "severed leg must eliminate locomotion capability"
    );

    // Debris falls under radial gravity.
    let mut debris = frac_outcome.debris[0].clone();
    let y_before = debris.body.position.y;
    debris.integrate(cosmos_physics::PhysicsStep {
        dt_seconds: 0.1,
        gravity_acceleration: DVec3::new(0.0, -9.81, 0.0),
    });
    assert!(debris.body.position.y < y_before);

    // Head world position rotates with the creature's radial orientation (non-polar hemisphere).
    let mut radial_body = CreatureBody::from_vox(
        101,
        DVec3::new(100.0, 0.0, 0.0),
        &wolf.body_plan,
        &vox,
        FLESH,
        var_a,
        &mats,
    );
    let upright_head = radial_body.head_world_pos();
    assert!(
        upright_head.y >= 1,
        "upright head should sit above anchor +Y"
    );
    radial_body.physics_body.rotation = glam::DQuat::from_rotation_z(-std::f64::consts::FRAC_PI_2);
    let rotated_head = radial_body.head_world_pos();
    assert!(
        rotated_head.x > 100 && rotated_head.y == 0,
        "rotated head on +X hemisphere should offset along +X rather than world +Y, got {rotated_head:?}"
    );
}

#[test]
fn jps_pathfinding_navigates_around_player_placed_walls_within_50k_budget() {
    let mats = materials();
    let frame = PlanetaryFrame::default();
    let mut world = VoxelWorld::new();
    build_flat_floor(&mut world, 0..=40, 0..=24, 0, STONE);

    let start = WorldPos { x: 2, y: 1, z: 12 };
    let goal = WorldPos { x: 36, y: 1, z: 12 }; // Crosses chunk (0,0,0) -> (1,0,0)!
    let walking = LocomotionType::Walking {
        jump_height: 1,
        can_swim: false,
    };

    let mut scheduler = PathfindingScheduler::new(DEFAULT_GLOBAL_EXPANSION_BUDGET_PER_TICK);
    scheduler.request_path(1, start, goal, walking);
    let report1 = scheduler.step_tick(&world, &mats, &frame);
    assert!(report1.total_expansions <= DEFAULT_GLOBAL_EXPANSION_BUDGET_PER_TICK);
    assert!(report1.completed_creatures.contains(&1));

    let initial_path = scheduler.cached_path(1).expect("initial open path").clone();
    assert_eq!(initial_path.waypoints.first(), Some(&start));
    assert_eq!(initial_path.waypoints.last(), Some(&goal));
    assert!(
        initial_path.jps_jumps_skipped > 0,
        "JPS should skip uniform open ground voxels"
    );

    // Now a player builds a tall solid stone wall right across x = 14, z = 6..=18, y = 1..=3!
    let mut current_positions = rustc_hash::FxHashMap::default();
    current_positions.insert(1, (start, walking));
    for y in 1..=3 {
        for z in 6..=18 {
            let wall_pos = WorldPos { x: 14, y, z };
            let _ = world.set_voxel(wall_pos, Voxel::solid(STONE));
            let _ = scheduler.on_voxel_modified(wall_pos, &current_positions);
        }
    }

    // Cached path was invalidated and automatically re-queued.
    assert!(scheduler.cached_path(1).is_none());
    assert!(scheduler.has_pending(1));

    let report2 = scheduler.step_tick(&world, &mats, &frame);
    assert!(report2.total_expansions <= DEFAULT_GLOBAL_EXPANSION_BUDGET_PER_TICK);
    assert!(report2.completed_creatures.contains(&1));

    let detour = scheduler.cached_path(1).expect("detour path around wall");
    assert_eq!(detour.waypoints.first(), Some(&start));
    assert_eq!(detour.waypoints.last(), Some(&goal));
    assert!(
        detour
            .waypoints
            .iter()
            .all(|&wp| world.get_voxel(wp).material == 0),
        "detour must never clip through the player-placed wall"
    );
    assert!(
        detour.waypoints.iter().any(|wp| wp.z < 6 || wp.z > 18),
        "detour must route around the wall endpoints"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn pathfinding_supports_all_five_locomotion_modes_radial_up_and_round_robin_resumption() {
    let mats = materials();
    let frame = PlanetaryFrame::default();
    let mut world = VoxelWorld::new();

    // 1. Flying over a tall wall while respecting altitude ceiling.
    build_flat_floor(&mut world, 0..=16, 0..=8, 0, STONE);
    for y in 1..=4 {
        for z in 0..=8 {
            let _ = world.set_voxel(WorldPos { x: 8, y, z }, Voxel::solid(STONE));
        }
    }
    let mut sched = PathfindingScheduler::new(50_000);
    sched.request_path(
        10,
        WorldPos { x: 4, y: 2, z: 4 },
        WorldPos { x: 12, y: 2, z: 4 },
        LocomotionType::Flying { max_altitude: 40.0 },
    );

    // 2. Burrowing: soft dirt barrier (hardness 1.5 <= 2.0) can be dug straight through,
    // while hard iron block (hardness 4.0 > 2.0) forces routing around it.
    let mut burrow_world = VoxelWorld::new();
    for y in 0..=4 {
        for z in 0..=8 {
            let _ = burrow_world.set_voxel(WorldPos { x: 6, y, z }, Voxel::solid(DIRT));
        }
    }
    // Place an iron block directly at (6, 2, 4) so burrower tunnels around iron through dirt!
    let _ = burrow_world.set_voxel(WorldPos { x: 6, y: 2, z: 4 }, Voxel::solid(IRON));
    let mut burrow_sched = PathfindingScheduler::new(50_000);
    burrow_sched.request_path(
        11,
        WorldPos { x: 3, y: 2, z: 4 },
        WorldPos { x: 9, y: 2, z: 4 },
        LocomotionType::Burrowing { max_hardness: 2.0 },
    );
    let _ = burrow_sched.step_tick(&burrow_world, &mats, &frame);
    let burrow_path = burrow_sched.cached_path(11).expect("burrowing path");
    assert!(
        !burrow_path
            .waypoints
            .contains(&WorldPos { x: 6, y: 2, z: 4 }),
        "burrower must not tunnel through iron (hardness 4.0 > 2.0)"
    );
    assert!(
        burrow_path
            .waypoints
            .iter()
            .any(|&p| burrow_world.get_voxel(p).material == DIRT),
        "burrower should tunnel through soft dirt"
    );

    // 3. Climbing up a vertical stone pillar.
    let mut climb_world = VoxelWorld::new();
    build_flat_floor(&mut climb_world, 0..=10, 0..=10, 0, STONE);
    for y in 1..=6 {
        let _ = climb_world.set_voxel(WorldPos { x: 5, y, z: 5 }, Voxel::solid(STONE));
    }
    let mut climb_sched = PathfindingScheduler::new(50_000);
    climb_sched.request_path(
        12,
        WorldPos { x: 4, y: 1, z: 5 },
        WorldPos { x: 4, y: 6, z: 5 },
        LocomotionType::Climbing { max_angle: 1.57 },
    );
    let _ = climb_sched.step_tick(&climb_world, &mats, &frame);
    let climb_path = climb_sched.cached_path(12).expect("climbing path up wall");
    assert_eq!(
        climb_path.waypoints.last(),
        Some(&WorldPos { x: 4, y: 6, z: 5 })
    );

    // 4. Aquatic swimming inside a water basin.
    let mut aqua_world = VoxelWorld::new();
    let liquid = Voxel::new(0, WATER, u8::MAX, 293.15, 101_325.0);
    let frozen = WorldPos { x: 6, y: 2, z: 4 };
    let _ = aqua_world.set_voxel(frozen, Voxel::solid(WATER));
    assert!(!cosmos_engine::fauna::pathfinding::is_fluid_voxel(
        &aqua_world,
        &mats,
        frozen
    ));
    assert!(cosmos_engine::fauna::pathfinding::is_solid_voxel(
        &aqua_world,
        &mats,
        frozen
    ));
    for z in 0..=8 {
        for y in 1..=3 {
            for x in 0..=12 {
                let _ = aqua_world.set_voxel(WorldPos { x, y, z }, liquid);
            }
        }
    }
    let mut aqua_sched = PathfindingScheduler::new(50_000);
    aqua_sched.request_path(
        13,
        WorldPos { x: 2, y: 2, z: 4 },
        WorldPos { x: 10, y: 2, z: 4 },
        LocomotionType::Aquatic { surface_ok: true },
    );
    let _ = aqua_sched.step_tick(&aqua_world, &mats, &frame);
    let aqua_path = aqua_sched.cached_path(13).expect("aquatic path");
    assert_eq!(
        aqua_path.waypoints.last(),
        Some(&WorldPos { x: 10, y: 2, z: 4 })
    );

    // 5. Flying step completion check.
    let _ = sched.step_tick(&world, &mats, &frame);
    let fly_path = sched.cached_path(10).expect("flying path over wall");
    assert!(fly_path.waypoints.iter().any(|p| p.y >= 5));

    // 6. Radial gravity vertical direction on +X hemisphere of a spherical planet (no Y-up hardcoding).
    let radial_frame = PlanetaryFrame {
        planet_center: WorldPos { x: 0, y: 0, z: 0 },
        surface_radius_m: 100.0,
    };
    assert_eq!(
        radial_frame.radial_up_direction(WorldPos { x: 100, y: 2, z: 1 }),
        Direction::PosX
    );
    let mut side_world = VoxelWorld::new();
    for z in 0..=8 {
        for y in 0..=8 {
            let _ = side_world.set_voxel(WorldPos { x: 100, y, z }, Voxel::solid(STONE));
        }
    }
    let mut radial_sched = PathfindingScheduler::new(50_000);
    radial_sched.request_path(
        14,
        WorldPos { x: 101, y: 2, z: 2 },
        WorldPos { x: 101, y: 6, z: 6 },
        LocomotionType::Walking {
            jump_height: 1,
            can_swim: false,
        },
    );
    let _ = radial_sched.step_tick(&side_world, &mats, &radial_frame);
    let radial_path = radial_sched
        .cached_path(14)
        .expect("walking on +X radial planet face");
    assert_eq!(
        radial_path.waypoints.last(),
        Some(&WorldPos { x: 101, y: 6, z: 6 })
    );

    // 7. Strict round-robin budget & deterministic multi-tick frontier resumption.
    let mut tight_world = VoxelWorld::new();
    build_flat_floor(&mut tight_world, 0..=28, 0..=24, 0, STONE);
    for z in 3..=21 {
        let _ = tight_world.set_voxel(WorldPos { x: 14, y: 1, z }, Voxel::solid(STONE));
    }
    let mut tight_sched = PathfindingScheduler::new(10); // Very tight 10 expansions/tick cap!
    for id in 1..=5_u64 {
        tight_sched.request_path(
            id,
            WorldPos { x: 2, y: 1, z: 12 },
            WorldPos { x: 24, y: 1, z: 12 },
            LocomotionType::Walking {
                jump_height: 1,
                can_swim: false,
            },
        );
    }
    let mut ticks = 0;
    while (1..=5).any(|id| tight_sched.cached_path(id).is_none()) && ticks < 200 {
        let rep = tight_sched.step_tick(&tight_world, &mats, &frame);
        assert!(
            rep.total_expansions <= 10,
            "tick {ticks} exceeded strict global budget: {}",
            rep.total_expansions
        );
        ticks += 1;
    }
    for id in 1..=5 {
        assert!(
            tight_sched.cached_path(id).is_some(),
            "creature {id} must deterministically resume and complete across ticks"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn trait_based_behaviour_dags_cover_all_eight_templates_shared_subgraphs_and_custom_traits() {
    let reg = BehaviourDagRegistry::with_default_templates();
    for name in ALL_BEHAVIOUR_TEMPLATES {
        assert!(
            reg.get(name).is_some(),
            "missing canonical DAG template {name}"
        );
    }

    // Verify passive_herbivore uses a shared flee subgraph node (in-degree >= 2).
    let passive = reg.get("passive_herbivore").expect("passive_herbivore");
    assert!(
        (0..passive.node_count()).any(|i| passive.in_degree(NodeId(i)) >= 2),
        "passive_herbivore should share its flee node across multiple branches"
    );

    // Cycle detection rejects cyclic graphs cleanly.
    let cyclic = BehaviourDag::new(
        "bad_cycle",
        vec![
            DagNode::Composite(CompositeNode::Inverter(NodeId(1))),
            DagNode::Composite(CompositeNode::Inverter(NodeId(0))),
        ],
        NodeId(0),
    );
    assert!(matches!(cyclic, Err(BehaviourDagError::CycleDetected(_))));

    // Exercise all 8 templates with targeted contexts and verify expected emergent intents:
    // 1. passive_herbivore -> flees when scared, drinks when thirsty
    let mut ctx = default_context(WorldPos { x: 0, y: 1, z: 0 });
    ctx.needs.fear = 0.8;
    reg.get("passive_herbivore")
        .unwrap()
        .evaluate(&mut ctx, 0.05);
    assert!(
        ctx.intents
            .iter()
            .any(|i| matches!(i, BehaviourIntent::FleeFrom { .. }))
    );

    let mut ctx = default_context(WorldPos { x: 0, y: 1, z: 0 });
    ctx.needs.thirst = 0.9;
    reg.get("passive_herbivore")
        .unwrap()
        .evaluate(&mut ctx, 0.05);
    assert!(
        ctx.intents
            .iter()
            .any(|i| matches!(i, BehaviourIntent::Drink))
    );

    // 2. aggressive_herbivore -> attacks when cornered (health < 30%)
    let mut ctx = default_context(WorldPos { x: 0, y: 1, z: 0 });
    ctx.health = 20.0;
    ctx.sight.visible = true;
    reg.get("aggressive_herbivore")
        .unwrap()
        .evaluate(&mut ctx, 0.05);
    assert!(
        ctx.intents
            .iter()
            .any(|i| matches!(i, BehaviourIntent::MeleeAttack { .. }))
    );

    // 3. ambush_predator -> hides when no target in dark; strikes when target visible in range
    let mut ctx = default_context(WorldPos { x: 0, y: 1, z: 0 });
    ctx.light_level = 0.2;
    reg.get("ambush_predator").unwrap().evaluate(&mut ctx, 0.05);
    assert!(
        ctx.intents
            .iter()
            .any(|i| matches!(i, BehaviourIntent::Hide { .. }))
    );

    let mut ctx = default_context(WorldPos { x: 0, y: 1, z: 0 });
    ctx.sight.visible = true;
    reg.get("ambush_predator").unwrap().evaluate(&mut ctx, 0.05);
    assert!(
        ctx.intents
            .iter()
            .any(|i| matches!(i, BehaviourIntent::MeleeAttack { .. }))
    );

    // 4. pack_hunter -> calls allies and flanks/attacks when target seen
    let mut ctx = default_context(WorldPos { x: 0, y: 1, z: 0 });
    ctx.sight.visible = true;
    ctx.allies_nearby = 2;
    ctx.nearest_ally_pos = Some(WorldPos { x: -3, y: 1, z: 0 });
    ctx.target_pos = Some(WorldPos { x: 8, y: 1, z: 0 });
    reg.get("pack_hunter").unwrap().evaluate(&mut ctx, 0.05);
    assert!(ctx.intents.iter().any(|i| matches!(
        i,
        BehaviourIntent::MoveTo {
            reason: "flank",
            ..
        }
    )));

    // 5. territorial_guardian -> attacks visible intruder
    let mut ctx = default_context(WorldPos { x: 0, y: 1, z: 0 });
    ctx.sight.visible = true;
    reg.get("territorial_guardian")
        .unwrap()
        .evaluate(&mut ctx, 0.05);
    assert!(
        ctx.intents
            .iter()
            .any(|i| matches!(i, BehaviourIntent::MeleeAttack { .. }))
    );

    // 6. flying_scout -> flees when damaged, ranged dive attack when healthy & sees target
    let mut ctx = default_context(WorldPos { x: 0, y: 20, z: 0 });
    ctx.health = 25.0;
    reg.get("flying_scout").unwrap().evaluate(&mut ctx, 0.05);
    assert!(
        ctx.intents
            .iter()
            .any(|i| matches!(i, BehaviourIntent::FleeFrom { .. }))
    );

    let mut ctx = default_context(WorldPos { x: 0, y: 20, z: 0 });
    ctx.sight.visible = true;
    ctx.target_pos = Some(WorldPos { x: 10, y: 20, z: 0 });
    reg.get("flying_scout").unwrap().evaluate(&mut ctx, 0.05);
    assert!(
        ctx.intents
            .iter()
            .any(|i| matches!(i, BehaviourIntent::RangedAttack { .. }))
    );

    // 7. ambush_burrower -> digs upward & emerges to attack when hearing target
    let mut ctx = default_context(WorldPos { x: 0, y: 0, z: 0 });
    ctx.hearing.heard = true;
    reg.get("ambush_burrower").unwrap().evaluate(&mut ctx, 0.05);
    assert!(ctx.intents.iter().any(|i| matches!(
        i,
        BehaviourIntent::Dig {
            direction: Direction::PosY
        }
    )));
    assert!(
        ctx.intents
            .iter()
            .any(|i| matches!(i, BehaviourIntent::MeleeAttack { .. }))
    );

    // 8. swarm -> Parallel: flees when alone; follows ally AND attacks when allies are nearby!
    let mut alone_ctx = default_context(WorldPos { x: 0, y: 1, z: 0 });
    alone_ctx.allies_nearby = 0;
    reg.get("swarm").unwrap().evaluate(&mut alone_ctx, 0.05);
    assert!(
        alone_ctx
            .intents
            .iter()
            .any(|i| matches!(i, BehaviourIntent::FleeFrom { .. }))
    );

    let mut group_ctx = default_context(WorldPos { x: 0, y: 1, z: 0 });
    group_ctx.allies_nearby = 3;
    group_ctx.nearest_ally_pos = Some(WorldPos { x: 1, y: 1, z: 1 });
    group_ctx.sight.visible = true;
    reg.get("swarm").unwrap().evaluate(&mut group_ctx, 0.05);
    assert!(group_ctx.intents.iter().any(|i| matches!(
        i,
        BehaviourIntent::MoveTo {
            reason: "follow_ally",
            ..
        }
    )));
    assert!(
        group_ctx
            .intents
            .iter()
            .any(|i| matches!(i, BehaviourIntent::MeleeAttack { .. }))
    );

    // Also verify assets/behavior_trees.toml compiles cleanly without dropping ambush_predator/swarm.
    let asset_reg = BehaviourDagRegistry::from_asset_registry(&compiled_assets::behaviors());
    for name in ALL_BEHAVIOUR_TEMPLATES {
        assert!(
            asset_reg.get(name).is_some(),
            "missing {name} after compiling behavior_trees.toml"
        );
    }

    // Custom trait-based condition + action extension (zero core modification required!).
    let mut custom_b = BehaviourDagBuilder::new();
    let c = custom_b.condition(CustomFullMoonCond);
    let a = custom_b.action(CustomHowlAction);
    let root = custom_b.sequence(vec![c, a]);
    let custom_dag = custom_b
        .build("custom_howler", root)
        .expect("valid custom DAG");
    let mut custom_ctx = default_context(WorldPos { x: 0, y: 1, z: 0 });
    custom_ctx.is_nighttime = true;
    custom_ctx.tick = 200;
    assert_eq!(
        custom_dag.evaluate(&mut custom_ctx, 0.05),
        ActionStatus::Success
    );
    assert!(custom_ctx.intents.iter().any(
        |i| matches!(i, BehaviourIntent::CallAllies { radius } if (*radius - 64.0).abs() < 1e-4)
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn senses_enforce_fov_wall_acoustic_attenuation_wind_rain_scent_photophobia_and_thermal() {
    let mats = materials();
    let frame = PlanetaryFrame::default();
    let reg = creatures();
    let wolf = reg.get_by_name("wolf").expect("wolf");
    let worm = reg.get_by_name("sand_worm").expect("sand_worm");
    let mut world = VoxelWorld::new();

    let head = WorldPos { x: 0, y: 2, z: 0 };
    let front_target = WorldPos { x: 0, y: 2, z: 12 };
    let behind_target = WorldPos { x: 0, y: 2, z: -12 };

    // 1. FOV sight gating.
    let front = evaluate_sight(
        head,
        Vec3::Z,
        front_target,
        &wolf.senses,
        1.0,
        &world,
        &mats,
    );
    assert!(front.visible && front.in_fov && front.visibility_fraction > 0.9);

    let behind = evaluate_sight(
        head,
        Vec3::Z,
        behind_target,
        &wolf.senses,
        1.0,
        &world,
        &mats,
    );
    assert!(!behind.visible && !behind.in_fov);

    // Opaque stone wall blocks line of sight completely.
    for dy in -1..=1 {
        for dx in -1..=1 {
            let _ = world.set_voxel(
                WorldPos {
                    x: dx,
                    y: 2 + dy,
                    z: 6,
                },
                Voxel::solid(STONE),
            );
        }
    }
    let blocked = evaluate_sight(
        head,
        Vec3::Z,
        front_target,
        &wolf.senses,
        1.0,
        &world,
        &mats,
    );
    assert!(!blocked.visible && blocked.in_fov && blocked.obstructed_at.is_some());

    // 2. Acoustic hearing attenuation via MaterialDef::sound_absorption.
    let sound = SoundEvent {
        origin: WorldPos { x: 0, y: 2, z: 10 },
        base_range_m: 28.0,
        intensity: 1.0,
        source_id: 99,
        kind: SoundEventKind::Footstep,
    };
    let open_world = VoxelWorld::new();
    let open_hear = evaluate_hearing(head, &sound, &wolf.senses, 1.0, &open_world, &mats);
    assert!(open_hear.heard);
    assert_eq!(open_hear.solid_voxels_crossed, 0);

    // 3-metre thick dirt wall (high sound_absorption [0.3, 0.35, 0.42]) severely dampens sound.
    let mut dirt_wall_world = VoxelWorld::new();
    let mut stone_wall_world = VoxelWorld::new();
    for z in 4..=6 {
        let _ = dirt_wall_world.set_voxel(WorldPos { x: 0, y: 2, z }, Voxel::solid(DIRT));
        let _ = stone_wall_world.set_voxel(WorldPos { x: 0, y: 2, z }, Voxel::solid(STONE));
    }
    let (stone_trans, stone_solids) =
        compute_acoustic_wall_transmittance(head, sound.origin, &stone_wall_world, &mats);
    let (dirt_trans, dirt_solids) =
        compute_acoustic_wall_transmittance(head, sound.origin, &dirt_wall_world, &mats);
    assert_eq!(stone_solids, 3);
    assert_eq!(dirt_solids, 3);
    assert!(stone_trans < 0.25, "thick stone wall must attenuate sound");
    assert!(
        dirt_trans < stone_trans,
        "dirt (higher sound_absorption) must attenuate more than stone"
    );

    let behind_dirt = evaluate_hearing(head, &sound, &wolf.senses, 1.0, &dirt_wall_world, &mats);
    assert!(behind_dirt.perceived_intensity < open_hear.perceived_intensity * 0.1);
    assert!(
        !behind_dirt.heard,
        "quiet footsteps behind 3 m dirt wall should not be heard"
    );

    // 3. Wind/rain-modulated scent trail.
    let mut dry_trails = ScentTrailStore::new(16);
    let mut rainy_trails = ScentTrailStore::new(16);
    dry_trails.deposit(7, WorldPos { x: 0, y: 2, z: 0 }, 1);
    rainy_trails.deposit(7, WorldPos { x: 0, y: 2, z: 0 }, 1);

    let downwind_env = ScentEnvironment {
        wind_velocity_mps: Vec3::new(15.0, 0.0, 0.0),
        rain_intensity: 0.0,
    };
    // Creature at +26 m downwind vs -26 m upwind (base wolf smell_range = 20 m):
    let downwind = evaluate_smell(
        WorldPos { x: 26, y: 2, z: 0 },
        &wolf.senses,
        1.0,
        &dry_trails,
        downwind_env,
    );
    let upwind = evaluate_smell(
        WorldPos { x: -26, y: 2, z: 0 },
        &wolf.senses,
        1.0,
        &dry_trails,
        downwind_env,
    );
    assert!(
        downwind.detected,
        "downwind scent must carry beyond base range"
    );
    assert!(
        !upwind.detected,
        "upwind scent must not reach beyond base range"
    );

    for _ in 0..20 {
        dry_trails.step_decay(0.01, ScentEnvironment::default());
        rainy_trails.step_decay(
            0.01,
            ScentEnvironment {
                wind_velocity_mps: Vec3::ZERO,
                rain_intensity: 1.0,
            },
        );
    }
    let dry_strength = dry_trails.samples().front().map_or(0.0, |s| s.strength);
    let rainy_strength = rainy_trails.samples().front().map_or(0.0, |s| s.strength);
    assert!(
        rainy_strength < dry_strength,
        "rain must accelerate scent trail decay"
    );

    // 4. Photophobia & thermal comfort (SI kelvin).
    let open_light = estimate_light_level(head, 1.0, &open_world, &mats, &frame);
    assert!(is_photophobic_discomfort(open_light, &worm.senses));
    assert!(!is_photophobic_discomfort(0.05, &worm.senses));

    let mut hot_world = VoxelWorld::new();
    let _ = hot_world.set_voxel(head, Voxel::VACUUM.with_temperature_kelvin(360.0));
    assert!(matches!(
        evaluate_thermal_comfort(head, &wolf.senses, &hot_world),
        ThermalComfort::TooHot { .. }
    ));
}

#[test]
fn melee_damage_mitigates_against_target_armor_never_attacker_armor() {
    // Direct unit check:
    assert!((compute_melee_damage(20.0, 1.0, 0.0) - 20.0).abs() < 1e-5);
    assert!((compute_melee_damage(20.0, 1.0, 0.5) - 10.0).abs() < 1e-5);
    assert!((compute_melee_damage(20.0, 0.5, 0.5) - 5.0).abs() < 1e-5);

    // End-to-end FaunaManager check with a heavily armoured creature attacking:
    // (a) unarmoured player (armor = 0.0) -> full damage, unaffected by creature's 0.85 armor!
    // (b) armoured player (armor = 0.6) -> 40% damage!
    let mats = materials();
    let frame = PlanetaryFrame::default();
    let mut world = VoxelWorld::new();
    build_flat_floor(&mut world, -8..=8, -8..=8, 0, STONE);

    let mut armoured_guardian: CreatureDef = creatures()
        .get_by_name("ice_bear")
        .expect("ice_bear")
        .clone();
    armoured_guardian.stats.armor = 0.85; // Very high attacker armour!
    armoured_guardian.stats.damage = 24.0;

    let mut manager = FaunaManager::new(777);
    let creature_id = manager
        .spawn_creature(
            armoured_guardian.clone(),
            WorldPos { x: 0, y: 1, z: 0 },
            0,
            &mats,
        )
        .expect("spawn guardian");

    let registry = CreatureRegistry::new(vec![armoured_guardian]);

    // Case A: Unarmoured player right in front of the creature (+Z).
    let unarmoured_player = FaunaPlayerTarget {
        id: 1,
        position: WorldPos { x: 0, y: 1, z: 2 },
        armor: 0.0,
    };
    let rep_a = manager.step_tick(
        1,
        0.05,
        1.0,
        ScentEnvironment::default(),
        &[unarmoured_player],
        &mut world,
        &mats,
        &registry,
        &frame,
    );
    let hit_a = rep_a
        .damage_events
        .iter()
        .find(|e| e.is_melee && e.attacker_id == creature_id)
        .expect("expected melee hit against unarmoured player");
    assert!(
        (hit_a.final_damage - hit_a.base_damage).abs() < 1e-4,
        "unarmoured player must receive full damage ({}) regardless of attacker armor ({}), got {}",
        hit_a.base_damage,
        hit_a.attacker_armor,
        hit_a.final_damage
    );

    // Case B: Player wearing 60% armour.
    let armoured_player = FaunaPlayerTarget {
        id: 1,
        position: WorldPos { x: 0, y: 1, z: 2 },
        armor: 0.6,
    };
    let rep_b = manager.step_tick(
        2,
        0.05,
        1.0,
        ScentEnvironment::default(),
        &[armoured_player],
        &mut world,
        &mats,
        &registry,
        &frame,
    );
    let hit_b = rep_b
        .damage_events
        .iter()
        .find(|e| e.is_melee && e.attacker_id == creature_id)
        .expect("expected melee hit against armoured player");
    assert!(
        hit_b.base_damage.mul_add(-0.4, hit_b.final_damage).abs() < 1e-4,
        "60% target armour must mitigate damage to 40%, got {} vs expected {}",
        hit_b.final_damage,
        hit_b.base_damage * 0.4
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn four_tier_128_chunk_lod_and_deterministic_creature_table_freeze_restore() {
    // 1. Verify exact 4-tier LOD boundaries & tick rates (1 / 4 / 16 / Frozen).
    assert_eq!(LodTier::from_chunk_distance(0.0), LodTier::Full);
    assert_eq!(LodTier::from_chunk_distance(4.0), LodTier::Full);
    assert_eq!(LodTier::Full.ai_tick_interval(), Some(1));
    assert_eq!(LodTier::Full.physics_lod(), PhysicsLod::FullVoxelBody);
    assert_eq!(LodTier::Full.render_lod(), RenderLod::FullS64);

    assert_eq!(LodTier::from_chunk_distance(4.5), LodTier::Simplified);
    assert_eq!(LodTier::from_chunk_distance(16.0), LodTier::Simplified);
    assert_eq!(LodTier::Simplified.ai_tick_interval(), Some(4));
    assert_eq!(
        LodTier::Simplified.physics_lod(),
        PhysicsLod::SimplifiedAabb
    );
    assert_eq!(LodTier::Simplified.render_lod(), RenderLod::S64L1);

    assert_eq!(LodTier::from_chunk_distance(16.5), LodTier::Coarse);
    assert_eq!(LodTier::from_chunk_distance(127.9), LodTier::Coarse);
    assert_eq!(LodTier::Coarse.ai_tick_interval(), Some(16));
    assert_eq!(LodTier::Coarse.physics_lod(), PhysicsLod::PositionOnly);
    assert_eq!(LodTier::Coarse.render_lod(), RenderLod::S64L0);

    assert_eq!(LodTier::from_chunk_distance(128.0), LodTier::Frozen);
    assert_eq!(LodTier::Frozen.ai_tick_interval(), None);
    assert_eq!(LodTier::Frozen.physics_lod(), PhysicsLod::None);
    assert_eq!(LodTier::Frozen.render_lod(), RenderLod::None);

    // 2. End-to-end deterministic freeze at 128 chunks + bitcode & CREATURE_TABLE round-trip + restore.
    let mats = materials();
    let registry = creatures();
    let wolf = registry.get_by_name("wolf").expect("wolf").clone();
    let mut manager = FaunaManager::new(2026);
    let id = manager
        .spawn_creature(wolf.clone(), WorldPos { x: 10, y: 2, z: 10 }, 5, &mats)
        .expect("spawn wolf");

    // Damage some voxels and mutate needs before freezing to verify complete state preservation.
    let _ = manager.damage_creature_part(id, "front_legs", 4, &mats);
    {
        let ent = manager.get_creature_mut(id).expect("live wolf");
        ent.needs.hunger = 0.77;
        ent.needs.thirst = 0.42;
        ent.patrol_index = 3;
    }

    let pre_freeze_caps = manager.get_creature(id).unwrap().body.capabilities();
    let pre_freeze_voxels = manager.get_creature(id).unwrap().body.voxel_count();
    let pre_freeze_digest = manager
        .get_creature(id)
        .unwrap()
        .to_freeze_record(50)
        .state_digest();

    // Move player >= 128 chunks away (128 * 32 = 4096 m).
    let far_player = FaunaPlayerTarget {
        id: 1,
        position: WorldPos {
            x: 10 + 128 * CHUNK_SIZE_I64,
            y: 2,
            z: 10,
        },
        armor: 0.0,
    };
    let freeze_report = manager.sync_lod_and_freeze(50, &[far_player], &registry, &mats);
    assert_eq!(freeze_report.frozen_ids, vec![id]);
    assert!(
        manager.get_creature(id).is_none(),
        "VoxelBody must be deallocated while frozen"
    );

    let frozen_record = manager
        .frozen_creatures()
        .get(&id)
        .expect("frozen record")
        .clone();
    assert_eq!(frozen_record.state_digest(), pre_freeze_digest);

    // Verify bitcode round-trip and cosmos-storage CREATURE_TABLE persistence round-trip!
    let encoded = frozen_record.encode_bitcode();
    let decoded = CreatureFreezeRecord::decode_bitcode(&encoded).expect("decode freeze record");
    assert_eq!(decoded, frozen_record);

    let dir = tempdir().expect("tempdir");
    let db = StorageDatabase::open(dir.path().join("fauna.redb")).expect("open storage db");
    let storage_rec = frozen_record.to_storage_record(
        wolf.stats.speed,
        wolf.senses.sight_range,
        wolf.body_plan.variation,
    );
    db.replace_creatures(std::slice::from_ref(&storage_rec))
        .expect("persist CREATURE_TABLE");
    let loaded = db.load_creatures().expect("load CREATURE_TABLE");
    assert_eq!(loaded, vec![storage_rec]);

    // Move player back within 10 chunks -> creature deterministically restores with identical state!
    let near_player = FaunaPlayerTarget {
        id: 1,
        position: WorldPos {
            x: 10 + 5 * CHUNK_SIZE_I64,
            y: 2,
            z: 10,
        },
        armor: 0.0,
    };
    let restore_report = manager.sync_lod_and_freeze(51, &[near_player], &registry, &mats);
    assert_eq!(restore_report.restored_ids, vec![id]);
    assert!(manager.frozen_creatures().is_empty());

    let restored = manager.get_creature(id).expect("restored wolf");
    assert_eq!(restored.lod, LodTier::Simplified);
    assert_eq!(restored.body.voxel_count(), pre_freeze_voxels);
    assert_eq!(restored.body.capabilities(), pre_freeze_caps);
    assert_eq!(restored.patrol_index, 3);
    assert!((restored.needs.hunger - 0.77).abs() < 1e-5);
    assert!((restored.needs.thirst - 0.42).abs() < 1e-5);
    assert_eq!(
        restored.to_freeze_record(50).state_digest(),
        pre_freeze_digest,
        "freeze -> restore -> freeze digest must be bit-identical"
    );
}

#[tokio::test]
async fn engine_world_steps_fauna_emits_body_snapshots_and_persists_creature_table() {
    let mut cfg = cosmos_engine::EngineConfig::default();
    cfg.streaming.prewarm_spawn_area = false;
    let mut world = cosmos_engine::EngineWorld::new(cfg).expect("init EngineWorld");

    let wolf = world
        .creatures()
        .get_by_name("wolf")
        .expect("wolf in registry")
        .clone();
    let mats = world.materials().clone();
    let id = world
        .fauna_mut()
        .spawn_creature(wolf, WorldPos { x: 4, y: 1, z: 4 }, 0, &mats)
        .expect("spawn wolf in EngineWorld");

    let out = world.step_tick(vec![
        cosmos_engine::EngineCommand::RegisterPlayer {
            player_id: cosmos_net::PlayerId(1),
            name: "p1".to_owned(),
            position: WorldPos { x: 4, y: 1, z: 12 },
        },
        cosmos_engine::EngineCommand::FlushPersistence,
    ]);

    // Multi-voxel creature body is exposed in RenderSnapshot.bodies for dynamic body rendering.
    assert!(
        out.render_snapshot
            .bodies
            .iter()
            .any(|b| b.body_id == ((1_u64 << 48) | id) && b.mass_kg > 0.0 && b.chunk_count >= 1),
        "active creature VoxelBody must appear in RenderSnapshot.bodies"
    );

    // PersistenceBatch carries CreatureRecord and run_persistence_worker commits it to CREATURE_TABLE.
    let batch = out
        .persistence_batch
        .expect("persistence batch flushed with fauna record");
    assert_eq!(batch.creatures.len(), 1);
    assert_eq!(batch.creatures[0].id, id);

    let dir = tempdir().expect("tempdir");
    let db = StorageDatabase::open(dir.path().join("engine_fauna.redb")).expect("open db");
    let (tx, rx) = tokio::sync::mpsc::channel(4);
    tx.send(batch).await.expect("send persistence batch");
    drop(tx);
    let stats = cosmos_engine::run_persistence_worker(rx, db)
        .await
        .expect("run persistence worker");
    assert_eq!(stats.creatures_persisted, 1);

    let reopened = StorageDatabase::open(dir.path().join("engine_fauna.redb")).expect("reopen db");
    let persisted = reopened.load_creatures().expect("load CREATURE_TABLE");
    assert_eq!(persisted.len(), 1);
    assert_eq!(persisted[0].id, id);
    assert_eq!(persisted[0].species_name, "wolf");
}
