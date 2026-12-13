//! End-to-end integration tests across signals, power brownouts, logistics, machines,
//! mechanical joints, greenhouse lighting, and offline catch-up.

use glam::DVec3;
use rustc_hash::FxHashMap;
use smallvec::smallvec;

use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
use cosmos_core::crop::CropRegistry;
use cosmos_core::direction::Direction;
use cosmos_core::item::{ItemId, ItemRegistry, ItemStack};
use cosmos_core::material::{MaterialDef, MaterialRegistry, Phase, StaticMaterialEntry};
use cosmos_core::recipe::{RecipeDef, RecipeRegistry, RecipeSlot};
use cosmos_core::signal::{ActuatorKind, GateKind, SignalBehavior};
use cosmos_core::text::GameStr;
use cosmos_core::voxel::Voxel;
use cosmos_industry::{
    AgriEnvSummary, AgricultureConfig, AgricultureContext, ChunkAgriData, CropState, GateConfig,
    GeneratorKind, GeneratorState, HopperRouteConfig, JointCouplingMode, LogisticsKind,
    LogisticsNetwork, LogisticsRegistries, LogisticsState, MachineRegistry, MachineState,
    MachineStatus, MechanicalJoint, MechanicalKind, MechanicalState, MechanicalStepConfig,
    PowerConsumer, PowerGridState, PumpRouteConfig, SignalActuatorEvent, SignalNetworkState,
    SignalWorldInputs, SoilState, SorterRouteConfig, apply_joint_constraints,
    apply_signal_events_to_mechanical, catch_up_chunk_agriculture, step_agriculture_with_context,
    step_machines_with_power, step_mechanical, step_signals,
};
use cosmos_physics::{BodyRegistry, VoxelBody};
use cosmos_voxel::VoxelWorld;

const MAT_AIR: u16 = 1;
const MAT_STONE: u16 = 2;
const MAT_DIRT: u16 = 3;
const MAT_IRON: u16 = 4;
const MAT_WATER: u16 = 5;
const MAT_GLASS: u16 = 6;
const MAT_ORE: u16 = 7;
const MAT_WIRE: u16 = 8;
const MAT_SOURCE: u16 = 9;
const MAT_AND: u16 = 10;
const MAT_LAMP: u16 = 11;
const MAT_VALVE: u16 = 12;
const MAT_PISTON_ACT: u16 = 13;

fn si_air_def() -> MaterialDef {
    let mut air = MaterialDef::vacuum();
    air.display_name_key = GameStr::Borrowed("material.air");
    air.phase_at_293k = Phase::Gas;
    air.density = 1.225;
    air.molar_mass = 0.029;
    air.melting_point = 55.0;
    air.boiling_point = 79.0;
    air.specific_heat = 1005.0;
    air.viscosity = 1.8e-5;
    air.sound_speed = 343.0;
    air
}

fn si_water_def() -> MaterialDef {
    let mut water = MaterialDef::vacuum();
    water.display_name_key = GameStr::Borrowed("material.water");
    water.phase_at_293k = Phase::Liquid;
    water.density = 1000.0;
    water.molar_mass = 0.018;
    water.melting_point = 273.15;
    water.boiling_point = 373.15;
    water.specific_heat = 4184.0;
    water.viscosity = 0.001;
    water.sound_speed = 1480.0;
    water.optical.opacity = 0.4;
    water
}

fn si_solid_def(
    name_key: &'static str,
    opacity: f32,
    is_soil: bool,
    signal: SignalBehavior,
) -> MaterialDef {
    let mut def = MaterialDef::vacuum();
    def.display_name_key = GameStr::Borrowed(name_key);
    def.phase_at_293k = Phase::Solid;
    def.density = 2500.0;
    def.molar_mass = 0.06;
    def.melting_point = 1500.0;
    def.boiling_point = 3000.0;
    def.specific_heat = 800.0;
    def.sound_speed = 4000.0;
    def.optical.opacity = opacity;
    def.is_soil = is_soil;
    def.signal = signal;
    def
}

fn test_materials() -> MaterialRegistry {
    MaterialRegistry::from_static_entries(Box::leak(Box::new([
        StaticMaterialEntry {
            name: "air",
            id: MAT_AIR,
            def: si_air_def(),
        },
        StaticMaterialEntry {
            name: "stone",
            id: MAT_STONE,
            def: si_solid_def("material.stone", 1.0, false, SignalBehavior::None),
        },
        StaticMaterialEntry {
            name: "dirt",
            id: MAT_DIRT,
            def: si_solid_def("material.dirt", 1.0, true, SignalBehavior::None),
        },
        StaticMaterialEntry {
            name: "iron",
            id: MAT_IRON,
            def: si_solid_def("material.iron", 1.0, false, SignalBehavior::None),
        },
        StaticMaterialEntry {
            name: "water",
            id: MAT_WATER,
            def: si_water_def(),
        },
        StaticMaterialEntry {
            name: "glass",
            id: MAT_GLASS,
            def: si_solid_def("material.glass", 0.1, false, SignalBehavior::None),
        },
        StaticMaterialEntry {
            name: "iron_ore",
            id: MAT_ORE,
            def: si_solid_def("material.iron_ore", 1.0, false, SignalBehavior::None),
        },
        StaticMaterialEntry {
            name: "wire",
            id: MAT_WIRE,
            def: si_solid_def(
                "material.wire",
                1.0,
                false,
                SignalBehavior::Wire { max_channels: 16 },
            ),
        },
        StaticMaterialEntry {
            name: "source",
            id: MAT_SOURCE,
            def: si_solid_def(
                "material.source",
                1.0,
                false,
                SignalBehavior::Source { strength: 15 },
            ),
        },
        StaticMaterialEntry {
            name: "and_gate",
            id: MAT_AND,
            def: si_solid_def(
                "material.and_gate",
                1.0,
                false,
                SignalBehavior::Gate(GateKind::And),
            ),
        },
        StaticMaterialEntry {
            name: "lamp",
            id: MAT_LAMP,
            def: si_solid_def(
                "material.lamp",
                1.0,
                false,
                SignalBehavior::Actuator(ActuatorKind::Lamp),
            ),
        },
        StaticMaterialEntry {
            name: "valve",
            id: MAT_VALVE,
            def: si_solid_def(
                "material.valve",
                1.0,
                false,
                SignalBehavior::Actuator(ActuatorKind::Valve),
            ),
        },
        StaticMaterialEntry {
            name: "piston_act",
            id: MAT_PISTON_ACT,
            def: si_solid_def(
                "material.piston_act",
                1.0,
                false,
                SignalBehavior::Actuator(ActuatorKind::Piston),
            ),
        },
    ])))
}

struct E2eFixture {
    world: VoxelWorld,
    signals: SignalNetworkState,
    power: PowerGridState,
    logistics: LogisticsNetwork,
    machine_states: FxHashMap<WorldPos, MachineState>,
    machine_work: FxHashMap<WorldPos, f32>,
    machine_mats: FxHashMap<WorldPos, u16>,
    mechanical: FxHashMap<WorldPos, MechanicalState>,
    bodies: BodyRegistry,
    joints: Vec<MechanicalJoint>,
    agriculture: FxHashMap<ChunkCoord, ChunkAgriData>,
    crusher_pos: WorldPos,
    in_chest: WorldPos,
    out_hopper: WorldPos,
    out_chest: WorldPos,
    pump_pos: WorldPos,
    crop_local: LocalPos,
}

fn setup_signal_and_mechanical(
    world: &mut VoxelWorld,
    signals: &mut SignalNetworkState,
) -> (
    FxHashMap<WorldPos, MechanicalState>,
    BodyRegistry,
    Vec<MechanicalJoint>,
) {
    let s1 = WorldPos { x: 0, y: 1, z: 0 };
    let s2 = WorldPos { x: 1, y: 1, z: 1 };
    let gate = WorldPos { x: 1, y: 1, z: 0 };
    let w1 = WorldPos { x: 2, y: 1, z: 0 };
    let w2 = WorldPos { x: 3, y: 1, z: 0 };
    let valve_pos = WorldPos { x: 4, y: 1, z: 0 };
    let lamp_pos = WorldPos { x: 3, y: 2, z: 0 };
    let piston_pos = WorldPos { x: 3, y: 0, z: 0 };

    for (pos, mat) in [
        (s1, MAT_SOURCE),
        (s2, MAT_SOURCE),
        (gate, MAT_AND),
        (w1, MAT_WIRE),
        (w2, MAT_WIRE),
        (valve_pos, MAT_VALVE),
        (lamp_pos, MAT_LAMP),
        (piston_pos, MAT_PISTON_ACT),
    ] {
        let _ = world.set_voxel(pos, Voxel::solid(mat));
    }
    signals.configure_source(s1, 0, 15);
    signals.configure_source(s2, 0, 15);
    signals.configure_gate(
        gate,
        GateConfig {
            output_dir: Direction::PosX,
            channel: Some(0),
        },
    );

    let mechanical = FxHashMap::from_iter([(
        piston_pos,
        MechanicalState {
            kind: MechanicalKind::Piston { max_extension: 3 },
            signal_input: 0,
            current_value: 0.0,
            target_value: 0.0,
        },
    )]);
    let mut bodies = BodyRegistry::new();
    bodies.insert(VoxelBody::new(1));
    let joints = vec![MechanicalJoint {
        block_pos: piston_pos,
        parent_body_id: None,
        child_body_id: 1,
        anchor_offset: DVec3::new(3.0, 0.0, 0.0),
        child_local_offset: DVec3::ZERO,
        axis: DVec3::Y,
        mode: JointCouplingMode::Kinematic,
    }];
    (mechanical, bodies, joints)
}

fn setup_power_and_machines(
    world: &mut VoxelWorld,
    power: &mut PowerGridState,
) -> (
    FxHashMap<WorldPos, MachineState>,
    FxHashMap<WorldPos, u16>,
    WorldPos,
) {
    let gen_pos = WorldPos { x: 29, y: 1, z: 10 };
    for x in 30..=33 {
        let _ = world.set_voxel(WorldPos { x, y: 1, z: 10 }, Voxel::solid(MAT_WIRE));
    }
    let crusher_pos = WorldPos { x: 34, y: 1, z: 10 };
    power.generators.insert(
        gen_pos,
        GeneratorState::new(GeneratorKind::Fuel {
            max_output_watts: 50.0,
            fuel_energy_joules: 10_000.0,
            burn_rate_watts: 50.0,
            efficiency: 1.0,
        }),
    );
    power.consumers.insert(
        crusher_pos,
        PowerConsumer {
            demand_watts: 100.0,
            active: true,
        },
    );
    let machine_states = FxHashMap::from_iter([(
        crusher_pos,
        MachineState {
            recipe: Some(0),
            progress: 0,
            input_buffer: smallvec![],
            output_buffer: smallvec![],
            powered: true,
            temperature: 293,
        },
    )]);
    let machine_mats = FxHashMap::from_iter([(crusher_pos, 4)]);
    (machine_states, machine_mats, crusher_pos)
}

fn setup_logistics_lines(
    world: &mut VoxelWorld,
    logistics: &mut LogisticsNetwork,
    ore_item: u16,
) -> [WorldPos; 4] {
    let in_chest = WorldPos { x: 34, y: 3, z: 10 };
    let in_hopper = WorldPos { x: 34, y: 2, z: 10 };
    let out_hopper = WorldPos { x: 34, y: 0, z: 10 };
    let out_chest = WorldPos {
        x: 34,
        y: -1,
        z: 10,
    };
    logistics.nodes.insert(
        in_chest,
        LogisticsState {
            kind: LogisticsKind::Container { capacity: 16 },
            items: smallvec![ItemStack {
                item: ore_item,
                count: 4,
                durability: None,
            }],
            powered: true,
        },
    );
    for hopper_pos in [in_hopper, out_hopper] {
        logistics.nodes.insert(
            hopper_pos,
            LogisticsState {
                kind: LogisticsKind::Hopper,
                items: smallvec![],
                powered: true,
            },
        );
        logistics
            .hopper_routes
            .insert(hopper_pos, HopperRouteConfig::default());
    }
    logistics.nodes.insert(
        out_chest,
        LogisticsState {
            kind: LogisticsKind::Container { capacity: 16 },
            items: smallvec![],
            powered: true,
        },
    );

    let fluid_src = WorldPos { x: 3, y: 1, z: 5 };
    let pump_pos = WorldPos { x: 4, y: 1, z: 5 };
    let pipe_pos = WorldPos { x: 5, y: 1, z: 5 };
    let _ = world.set_voxel(
        fluid_src,
        Voxel::solid(MAT_WATER).with_fluid(MAT_WATER, 200),
    );
    logistics.nodes.insert(
        pump_pos,
        LogisticsState {
            kind: LogisticsKind::Pump { rate: 10.0 },
            items: smallvec![],
            powered: true,
        },
    );
    logistics.pump_routes.insert(
        pump_pos,
        PumpRouteConfig {
            intake_dir: Direction::NegX,
            output_dir: Direction::PosX,
        },
    );
    logistics.nodes.insert(
        pipe_pos,
        LogisticsState {
            kind: LogisticsKind::Pipe { fluid_only: true },
            items: smallvec![],
            powered: true,
        },
    );

    [in_chest, out_hopper, out_chest, pump_pos]
}

fn setup_e2e_fixture(ore_item: u16) -> E2eFixture {
    let mut world = VoxelWorld::new();
    let mut signals = SignalNetworkState::default();
    let mut power = PowerGridState::default();
    let mut logistics = LogisticsNetwork::default();

    let (mechanical, bodies, joints) = setup_signal_and_mechanical(&mut world, &mut signals);
    let (machine_states, machine_mats, crusher_pos) =
        setup_power_and_machines(&mut world, &mut power);
    let [in_chest, out_hopper, out_chest, pump_pos] =
        setup_logistics_lines(&mut world, &mut logistics, ore_item);

    let chunk0 = ChunkCoord { x: 0, y: 0, z: 0 };
    let crop_local = LocalPos::new(4, 2, 0);
    let _ = world.set_voxel(
        chunk0.to_world_pos(crop_local),
        Voxel::solid(3).with_temperature_kelvin(293.0),
    );
    let _ = world.set_voxel(WorldPos { x: 4, y: 4, z: 0 }, Voxel::solid(MAT_STONE));
    let agriculture = FxHashMap::from_iter([(
        chunk0,
        ChunkAgriData {
            crops: FxHashMap::from_iter([(
                crop_local,
                CropState {
                    crop_id: 0,
                    resting_material: 2,
                    stage: 0,
                    progress: 0,
                    water_deficit: 0.0,
                    nutrient_deficit: 0.0,
                    harvestable: false,
                },
            )]),
            soils: FxHashMap::from_iter([(
                crop_local,
                SoilState {
                    moisture: 0.85,
                    nutrient: 0.9,
                },
            )]),
        },
    )]);

    E2eFixture {
        world,
        signals,
        power,
        logistics,
        machine_states,
        machine_work: FxHashMap::default(),
        machine_mats,
        mechanical,
        bodies,
        joints,
        agriculture,
        crusher_pos,
        in_chest,
        out_hopper,
        out_chest,
        pump_pos,
        crop_local,
    }
}

#[allow(clippy::too_many_arguments)]
fn step_e2e_tick(
    fixture: &mut E2eFixture,
    active_chunks: &[ChunkCoord],
    chunk0: ChunkCoord,
    materials: &MaterialRegistry,
    items: &ItemRegistry,
    machines_reg: &MachineRegistry,
    recipes: &RecipeRegistry,
    crops: &CropRegistry,
) {
    let sig_stats = step_signals(
        &mut fixture.signals,
        &fixture.world,
        active_chunks,
        materials,
        &SignalWorldInputs::default(),
    );
    for event in &sig_stats.actuator_events {
        if let SignalActuatorEvent::Valve {
            open,
            flow_fraction,
            ..
        } = *event
        {
            fixture
                .logistics
                .valve_open_fraction
                .insert(fixture.pump_pos, if open { flow_fraction } else { 0.0 });
        }
    }
    apply_signal_events_to_mechanical(&sig_stats.actuator_events, &mut fixture.mechanical);
    step_mechanical(
        &mut fixture.mechanical,
        0.05,
        MechanicalStepConfig::default(),
    );
    let _ = apply_joint_constraints(
        &fixture.mechanical,
        &fixture.joints,
        &mut fixture.bodies,
        0.05,
    );
    let _ = fixture
        .power
        .step(&fixture.world, active_chunks, materials, None, 1.0, 0.05);
    let _ = fixture.logistics.step(
        &mut fixture.world,
        &mut fixture.machine_states,
        LogisticsRegistries {
            machines: machines_reg,
            machine_materials: &fixture.machine_mats,
            items,
            materials,
        },
        0.05,
    );
    step_machines_with_power(
        &mut fixture.machine_states,
        &mut fixture.machine_work,
        &fixture.machine_mats,
        &fixture.power,
        machines_reg,
        recipes,
        items,
    );
    let _ = step_agriculture_with_context(
        &mut fixture.world,
        &mut fixture.agriculture,
        &[chunk0],
        crops,
        materials,
        AgricultureContext {
            planet_center: None,
            lamp_emissions: Some(&fixture.signals.lamp_emissions),
        },
        AgricultureConfig::default(),
    );
}

fn assert_e2e_results(
    fixture: &mut E2eFixture,
    chunk0: ChunkCoord,
    iron_item: ItemId,
    crops: &CropRegistry,
    materials: &MaterialRegistry,
) {
    assert!((fixture.power.satisfaction_at(fixture.crusher_pos) - 0.5).abs() < 1e-4);
    assert!(
        fixture
            .power
            .wire_emission_at(WorldPos { x: 30, y: 1, z: 10 })
            > 0.0
    );

    let produced_iron = fixture.logistics.nodes[&fixture.out_chest]
        .items
        .iter()
        .chain(fixture.logistics.nodes[&fixture.out_hopper].items.iter())
        .chain(
            fixture.machine_states[&fixture.crusher_pos]
                .output_buffer
                .iter(),
        )
        .filter(|s| s.item == iron_item)
        .map(|s| s.count)
        .sum::<u16>();
    assert_eq!(produced_iron, 4);
    assert!(fixture.logistics.nodes[&fixture.in_chest].items.is_empty());

    let expected_ext = 3.0 * (14.0 / 15.0);
    assert!((fixture.bodies.get(1).expect("piston body").position.y - expected_ext).abs() < 1e-4);
    assert!(fixture.agriculture[&chunk0].crops[&fixture.crop_local].harvestable);

    let _ = SorterRouteConfig::default();
    let env = FxHashMap::from_iter([(
        fixture.crop_local,
        AgriEnvSummary {
            light: 1.0,
            temperature_k: 293.0,
            irrigated: true,
        },
    )]);
    let catch_up = catch_up_chunk_agriculture(
        &mut fixture.world,
        &mut fixture.agriculture,
        chunk0,
        100,
        crops,
        materials,
        Some(&env),
        None,
        AgricultureConfig::default(),
    );
    assert_eq!(catch_up.crops_evaluated, 1);
}

#[test]
fn end_to_end_signal_gate_power_logistics_machine_and_greenhouse() {
    let materials = test_materials();
    let items = ItemRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/items.toml"
    )))
    .expect("parse items.toml");
    let machines_reg = MachineRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/machines.toml"
    )))
    .expect("parse machines.toml");
    let crops = CropRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/crops.toml"
    )))
    .expect("parse crops.toml");

    let ore_item = items.item_for_material(9).expect("iron_ore_block");
    let iron_item = items.item_for_material(4).expect("iron_block");
    let recipes = RecipeRegistry::new(vec![RecipeDef {
        name: "electric_smelt".into(),
        machine_material: 4,
        inputs: vec![RecipeSlot {
            material: 9,
            count: 1,
        }],
        outputs: vec![RecipeSlot {
            material: 4,
            count: 1,
        }],
        duration_ticks: 4,
        energy_per_tick: 5.0,
        min_temperature: None,
    }]);

    let mut fixture = setup_e2e_fixture(ore_item);
    assert_eq!(
        fixture.machine_states[&fixture.crusher_pos].status(),
        MachineStatus::Idle
    );

    let chunk0 = ChunkCoord { x: 0, y: 0, z: 0 };
    let active_chunks = [
        chunk0,
        ChunkCoord { x: 1, y: 0, z: 0 },
        ChunkCoord { x: 1, y: -1, z: 0 },
    ];

    for _ in 0..40 {
        step_e2e_tick(
            &mut fixture,
            &active_chunks,
            chunk0,
            &materials,
            &items,
            &machines_reg,
            &recipes,
            &crops,
        );
    }

    assert_e2e_results(&mut fixture, chunk0, iron_item, &crops, &materials);
}
