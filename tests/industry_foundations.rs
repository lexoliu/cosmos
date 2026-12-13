//! Integration tests for industry machines, recipes, agriculture, and signal networks.

use cosmos_core::coord::LocalPos;
use cosmos_core::crop::{CropDef, CropRegistry, CropStageDef};
use cosmos_core::recipe::{RecipeDef, RecipeRegistry, RecipeSlot};
use cosmos_core::signal::{ActuatorKind, GateKind, SignalBehavior};
use cosmos_industry::{
    ChunkAgriData, CropState, ItemStack, LogisticsKind, LogisticsState, MachineRegistry,
    MachineState, MachineStatus, MechanicalKind, MechanicalState, PowerNetwork, SignalNetworkState,
    SignalVoxelState, SoilState,
};
use smallvec::smallvec;

#[test]
fn machine_status_tracks_power_and_buffers() {
    let machine = MachineState {
        recipe: Some(1),
        progress: 10,
        input_buffer: smallvec![ItemStack {
            item: 1,
            count: 1,
            durability: None,
        }],
        output_buffer: smallvec![],
        powered: true,
        temperature: 300,
    };
    assert_eq!(machine.status(), MachineStatus::Working);
}

#[test]
fn crop_and_soil_overlay_store_sparse_positions() {
    let mut agri = ChunkAgriData::default();
    agri.crops.insert(
        LocalPos::new(1, 2, 3),
        CropState {
            crop_id: 0,
            resting_material: 1,
            stage: 1,
            progress: 20,
            water_deficit: 0.0,
            nutrient_deficit: 0.0,
            harvestable: false,
        },
    );
    agri.soils.insert(
        LocalPos::new(1, 2, 3),
        SoilState {
            moisture: 0.6,
            nutrient: 0.7,
        },
    );
    assert_eq!(agri.crops.len(), 1);
    assert_eq!(agri.soils.len(), 1);
}

#[test]
fn core_registries_and_signal_types_exist() {
    let crops = CropRegistry::new(vec![CropDef {
        name: "wheat".into(),
        stages: vec![CropStageDef {
            duration_ticks: 10,
            model_material: 1,
            min_light: 0.5,
            min_temperature: 280,
            max_temperature: 320,
            water_per_tick: 0.1,
            nutrient_per_tick: 0.1,
        }],
        yield_material: 2,
        yield_count: 3,
        seed_material: 4,
        can_ratoon: false,
    }]);
    assert_eq!(crops.get(0).expect("crop").name, "wheat");

    let recipes = RecipeRegistry::new(vec![RecipeDef {
        name: "iron".into(),
        machine_material: 1,
        inputs: vec![RecipeSlot {
            material: 2,
            count: 1,
        }],
        outputs: vec![RecipeSlot {
            material: 3,
            count: 1,
        }],
        duration_ticks: 20,
        energy_per_tick: 5.0,
        min_temperature: Some(1000),
    }]);
    assert_eq!(recipes.get(0).expect("recipe").name, "iron");

    let machines = MachineRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/assets/machines.toml"
    )))
    .expect("parse machines.toml");
    assert_eq!(machines.get(0).expect("machine").name, "furnace");

    assert_eq!(
        SignalBehavior::Gate(GateKind::And),
        SignalBehavior::Gate(GateKind::And)
    );
    assert_eq!(
        SignalBehavior::Actuator(ActuatorKind::Lamp),
        SignalBehavior::Actuator(ActuatorKind::Lamp)
    );
}

#[test]
fn industry_state_types_construct_cleanly() {
    let logistics = LogisticsState {
        kind: LogisticsKind::Container { capacity: 64 },
        items: smallvec![ItemStack {
            item: 1,
            count: 8,
            durability: None,
        }],
        powered: true,
    };
    assert!(matches!(logistics.kind, LogisticsKind::Container { .. }));

    let mechanical = MechanicalState {
        kind: MechanicalKind::Motor {
            max_angular_velocity_rad_per_s: 100.0,
        },
        signal_input: 12,
        current_value: 5.0,
        target_value: 10.0,
    };
    assert!(matches!(mechanical.kind, MechanicalKind::Motor { .. }));

    let power = PowerNetwork {
        id: 1,
        generators: smallvec![],
        consumers: smallvec![],
        total_supply: 10.0,
        total_demand: 5.0,
        satisfaction: 1.0,
    };
    assert_eq!(power.satisfaction, 1.0);

    let mut signal = SignalNetworkState::default();
    signal.voxels.insert(
        cosmos_core::coord::WorldPos { x: 0, y: 0, z: 0 },
        SignalVoxelState {
            channel: 0,
            strength: 15,
        },
    );
    assert_eq!(signal.voxels.len(), 1);
}
