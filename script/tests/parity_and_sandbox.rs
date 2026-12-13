//! Integration tests covering 1:1 canonical WIT Python↔Wasm parity, deterministic
//! sandboxing, Wasm `ResourceLimiter`, local AOT cache isolation, circuit breaker, and
//! dedicated script worker pool scheduling.

use std::collections::{BTreeSet, VecDeque};

use cosmos_core::coord::WorldPos;
use cosmos_core::script::ScriptLanguage;
use cosmos_physics::KeplerOrbit;
use cosmos_script::{
    CIRCUIT_BREAKER_WINDOW_TICKS, CellOffset, ComputeChip, ContainerItemSample,
    CreatureSensorSample, GlobalScriptBudget, LocalAotCache, MachineStatus, MechanicalSample,
    MechanicalSampleKind, OrbitContextSample, ProcessorEnvironmentState, ProcessorId,
    ProcessorInstance, RadarContact, ScriptEffect, ScriptLogLevel, ScriptModule, ScriptPriority,
    ScriptQuota, ScriptRuntime, ScriptSource, ScriptTickContext, ScriptTickResult, ScriptValidator,
    ScriptVec3, SignalSampleKey, ThrusterSample, WIT_CAPABILITIES, compile_wasm_component,
};
use rustc_hash::FxHashMap;

const AUTOPILOT_PY: &str = include_str!("../../assets/scripts/examples/autopilot.py");
const DEFAULT_PY: &str = include_str!("../../assets/scripts/default_processor.py");
const DEFAULT_WAT: &str = include_str!("../../assets/scripts/default_processor.wat");
const BENCHMARK_PY: &str = include_str!("../../assets/scripts/benchmark_processor.py");
const BENCHMARK_WAT: &str = include_str!("../../assets/scripts/benchmark_processor.wat");

fn python_instance(id: u64, pos: WorldPos, chip: ComputeChip, source: &str) -> ProcessorInstance {
    ProcessorInstance::new(
        ProcessorId(id),
        pos,
        chip,
        ScriptSource {
            processor_pos: pos,
            language: ScriptLanguage::Python,
            source_code: source.as_bytes().to_vec(),
        },
        ScriptModule {
            processor_pos: pos,
            language: ScriptLanguage::Python,
            wasm_bytes: None,
        },
    )
}

fn wasm_instance(id: u64, pos: WorldPos, chip: ComputeChip, wat_source: &str) -> ProcessorInstance {
    let component_bytes = compile_wasm_component(wat_source).expect("compile wat component");
    ProcessorInstance::new(
        ProcessorId(id),
        pos,
        chip,
        ScriptSource {
            processor_pos: pos,
            language: ScriptLanguage::Wasm,
            source_code: wat_source.as_bytes().to_vec(),
        },
        ScriptModule {
            processor_pos: pos,
            language: ScriptLanguage::Wasm,
            wasm_bytes: Some(component_bytes),
        },
    )
}

fn run_single_tick(instance: ProcessorInstance, context: ScriptTickContext) -> ScriptTickResult {
    let validator = ScriptValidator::new().expect("validator");
    let mut runtime = ScriptRuntime::with_worker_count(validator.engine().clone(), 2);
    let id = instance.id;
    runtime
        .validate_and_upsert(&validator, instance)
        .expect("validate and upsert");
    runtime.start(id).expect("start processor");
    let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
    let mut results = runtime.tick(&budgets, FxHashMap::from_iter([(id, context)]));
    assert_eq!(results.len(), 1);
    results.pop().expect("single tick result")
}

#[allow(clippy::too_many_lines)]
fn full_parity_context() -> ScriptTickContext {
    let mut ctx = ScriptTickContext {
        world_seed: 0xC051_055E_ED12_3456,
        tick: 42,
        sensor_distance_m: 12.5,
        velocity_m_per_s: ScriptVec3::new(1.5, -2.25, 3.75),
        temperature_k: 298.5,
        pressure_pa: 101_250.0,
        radar_contacts: vec![
            RadarContact {
                id: 901,
                pos: ScriptVec3::new(10.0, 20.0, 30.0),
                velocity: ScriptVec3::new(0.5, 1.0, -0.5),
            },
            RadarContact {
                id: 902,
                pos: ScriptVec3::new(500.0, 0.0, 0.0),
                velocity: ScriptVec3::new(0.0, 0.0, 0.0),
            },
        ],
        creature_samples: vec![
            CreatureSensorSample {
                id: 77,
                species: "moss_hopper".to_owned(),
                pos: WorldPos {
                    x: 13,
                    y: 20,
                    z: 30,
                },
                health: 84.5,
                hostile: false,
            },
            CreatureSensorSample {
                id: 88,
                species: "void_stalker".to_owned(),
                pos: WorldPos {
                    x: 12,
                    y: 20,
                    z: 30,
                },
                health: 50.0,
                hostile: true,
            },
        ],
        thruster_sample: Some(ThrusterSample {
            current_power: 0.0,
            target_power: 0.0,
        }),
        orbit_sample: Some(OrbitContextSample {
            orbit: KeplerOrbit {
                semi_major_axis: 700_000.0,
                eccentricity: 0.1,
                inclination: 0.25,
                longitude_ascending: 0.0,
                argument_periapsis: 0.0,
                mean_anomaly_epoch: 0.0,
            },
            current_radius_m: 630_000.0,
            mu: 3.986e14,
            body_radius_m: 500_000.0,
        }),
        ..ScriptTickContext::default()
    };

    ctx.sensed_voxels.insert(CellOffset::new(1, 0, 0), 7);
    ctx.soil_moisture.insert(CellOffset::new(2, 0, 0), 0.75);
    ctx.soil_nutrient.insert(CellOffset::new(2, 0, 0), 0.5);
    ctx.crop_stage.insert(CellOffset::new(2, 0, 0), 3);
    ctx.crop_harvestable.insert(CellOffset::new(2, 0, 0), true);
    ctx.soil_moisture.insert(CellOffset::new(2, 0, 1), 0.6);
    ctx.soil_nutrient.insert(CellOffset::new(2, 0, 1), 0.4);

    ctx.signal_values.insert(
        SignalSampleKey {
            offset: CellOffset::new(3, 0, 0),
            channel: 5,
        },
        11,
    );

    ctx.container_items.insert(
        CellOffset::new(4, 0, 0),
        vec![ContainerItemSample {
            material: 9,
            count: 6,
        }],
    );
    ctx.container_capacities
        .insert(CellOffset::new(4, 0, 0), 10);
    ctx.belt_speeds.insert(CellOffset::new(4, 0, 1), 2.5);

    ctx.mechanical_samples.insert(
        CellOffset::new(1, 1, 0),
        MechanicalSample {
            kind: MechanicalSampleKind::Motor,
            current_value: 0.0,
            target_value: 0.0,
        },
    );
    ctx.mechanical_samples.insert(
        CellOffset::new(1, 2, 0),
        MechanicalSample {
            kind: MechanicalSampleKind::Piston,
            current_value: 0.0,
            target_value: 0.0,
        },
    );
    ctx.mechanical_samples.insert(
        CellOffset::new(1, 3, 0),
        MechanicalSample {
            kind: MechanicalSampleKind::Hinge,
            current_value: 0.0,
            target_value: 0.0,
        },
    );

    ctx.machine_statuses
        .insert(CellOffset::new(5, 0, 0), MachineStatus::Working);
    ctx.machine_progress.insert(CellOffset::new(5, 0, 0), 0.5);

    ctx.power_supply_w.insert(CellOffset::new(6, 0, 0), 1_500.0);
    ctx.power_demand_w.insert(CellOffset::new(6, 0, 0), 1_000.0);
    ctx.power_satisfaction.insert(CellOffset::new(6, 0, 0), 1.0);

    ctx.radio_messages
        .insert(7, VecDeque::from([b"hi".to_vec()]));
    ctx.disk_pages.insert(1, b"seed".to_vec());
    ctx
}

// ============================================================================
// 1. Asset Scripts (autopilot.py, default_processor.*, benchmark_processor.*)
// ============================================================================

#[test]
fn autopilot_py_executes_cleanly_across_ascent_circularize_and_coast_phases() {
    let validator = ScriptValidator::new().expect("validator");
    let mut runtime = ScriptRuntime::with_worker_count(validator.engine().clone(), 1);
    let pos = WorldPos { x: 0, y: 0, z: 0 };
    let id = ProcessorId(1);
    let inst = python_instance(1, pos, ComputeChip::SiliconControl, AUTOPILOT_PY);
    runtime
        .validate_and_upsert(&validator, inst)
        .expect("autopilot.py must validate cleanly");
    runtime.start(id).expect("start autopilot");
    let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());

    // Phase 1: apoapsis < 100_000 m, with a queued radio command on channel 0 -> full throttle + log.
    let mut ctx1 = ScriptTickContext {
        tick: 1,
        thruster_sample: Some(ThrusterSample {
            current_power: 0.0,
            target_power: 0.0,
        }),
        orbit_sample: Some(OrbitContextSample {
            orbit: KeplerOrbit::circular(550_000.0),
            current_radius_m: 550_000.0,
            mu: 3.986e14,
            body_radius_m: 500_000.0, // apoapsis_m = 50_000 m < 100_000 m
        }),
        ..ScriptTickContext::default()
    };
    ctx1.radio_messages
        .insert(0, VecDeque::from([b"launch".to_vec()]));
    let res1 = runtime.tick(&budgets, FxHashMap::from_iter([(id, ctx1)]));
    let ScriptTickResult::Output(out1) = &res1[0] else {
        panic!("expected autopilot phase 1 output, got {:?}", res1[0]);
    };
    assert_eq!(
        out1.effects,
        vec![
            ScriptEffect::RadioConsume { channel: 0 },
            ScriptEffect::Log {
                level: ScriptLogLevel::Info,
                message: "cmd len=6".to_owned(),
            },
            ScriptEffect::SetThrusterPower { fraction: 1.0 },
        ]
    );

    // Phase 2: apoapsis >= 100_000 m, periapsis < 100_000 m, no radio msg -> 0.3 throttle.
    let ctx2 = ScriptTickContext {
        tick: 2,
        thruster_sample: Some(ThrusterSample {
            current_power: 1.0,
            target_power: 1.0,
        }),
        orbit_sample: Some(OrbitContextSample {
            orbit: KeplerOrbit {
                semi_major_axis: 600_000.0,
                eccentricity: 0.1, // periapsis_r = 540_000 (alt 40k), apoapsis_r = 660_000 (alt 160k)
                inclination: 0.0,
                longitude_ascending: 0.0,
                argument_periapsis: 0.0,
                mean_anomaly_epoch: 0.0,
            },
            current_radius_m: 660_000.0,
            mu: 3.986e14,
            body_radius_m: 500_000.0,
        }),
        ..ScriptTickContext::default()
    };
    let res2 = runtime.tick(&budgets, FxHashMap::from_iter([(id, ctx2)]));
    let ScriptTickResult::Output(out2) = &res2[0] else {
        panic!("expected autopilot phase 2 output, got {:?}", res2[0]);
    };
    assert_eq!(
        out2.effects,
        vec![ScriptEffect::SetThrusterPower { fraction: 0.3 }]
    );

    // Phase 3: both apoapsis and periapsis >= 100_000 m -> throttle 0.0.
    let ctx3 = ScriptTickContext {
        tick: 3,
        thruster_sample: Some(ThrusterSample {
            current_power: 0.3,
            target_power: 0.3,
        }),
        orbit_sample: Some(OrbitContextSample {
            orbit: KeplerOrbit::circular(650_000.0), // alt 150k
            current_radius_m: 650_000.0,
            mu: 3.986e14,
            body_radius_m: 500_000.0,
        }),
        ..ScriptTickContext::default()
    };
    let res3 = runtime.tick(&budgets, FxHashMap::from_iter([(id, ctx3)]));
    let ScriptTickResult::Output(out3) = &res3[0] else {
        panic!("expected autopilot phase 3 output, got {:?}", res3[0]);
    };
    assert_eq!(
        out3.effects,
        vec![ScriptEffect::SetThrusterPower { fraction: 0.0 }]
    );
}

#[test]
fn default_and_benchmark_asset_scripts_match_across_python_and_wasm() {
    let pos = WorldPos { x: 0, y: 0, z: 0 };
    let py_def = run_single_tick(
        python_instance(1, pos, ComputeChip::StoneLogic, DEFAULT_PY),
        ScriptTickContext::default(),
    );
    let wasm_def = run_single_tick(
        wasm_instance(1, pos, ComputeChip::StoneLogic, DEFAULT_WAT),
        ScriptTickContext::default(),
    );
    assert_eq!(py_def, wasm_def);

    let py_bench = run_single_tick(
        python_instance(2, pos, ComputeChip::StoneLogic, BENCHMARK_PY),
        ScriptTickContext::default(),
    );
    let wasm_bench = run_single_tick(
        wasm_instance(2, pos, ComputeChip::StoneLogic, BENCHMARK_WAT),
        ScriptTickContext::default(),
    );
    assert_eq!(py_bench, wasm_bench);
    let ScriptTickResult::Output(out) = py_bench else {
        panic!("benchmark should complete");
    };
    assert_eq!(out.effects, vec![ScriptEffect::Print("bench".to_owned())]);
}

// ============================================================================
// 2. Automated 1:1 Python <-> Wasm Parity Across ALL 52 Canonical WIT Methods
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn parity_all_52_canonical_wit_methods_python_and_wasm() {
    let mut covered: BTreeSet<(&str, &str)> = BTreeSet::new();
    let pos = WorldPos {
        x: 10,
        y: 20,
        z: 30,
    };

    // --- Group A: sensor (8) + system (3) + display (3) = 14 methods ---
    for &(iface, func) in &[
        ("sensor", "distance"),
        ("sensor", "gps"),
        ("sensor", "velocity"),
        ("sensor", "temperature"),
        ("sensor", "pressure"),
        ("sensor", "voxel"),
        ("sensor", "radar"),
        ("sensor", "creatures"),
        ("system", "tick"),
        ("system", "self-id"),
        ("system", "log"),
        ("display", "print"),
        ("display", "clear"),
        ("display", "pixel"),
    ] {
        covered.insert((iface, func));
    }

    let py_group_a = r#"
import display
import sensor
import system

def tick():
    d = sensor.distance()
    g = sensor.gps()
    v = sensor.velocity()
    t = sensor.temperature()
    p = sensor.pressure()
    vox = sensor.voxel(1, 0, 0)
    r = sensor.radar(100.0)
    c = sensor.creatures(10.0)
    tk = system.tick()
    sid = system.self_id()
    assert d == 12.5
    assert g.x == 10 and g.y == 20 and g.z == 30
    assert v.x == 1.5 and v.y == -2.25 and v.z == 3.75
    assert t == 298.5
    assert p == 101250.0
    assert vox == 7
    assert len(r) == 1 and r[0].id == 901 and r[0].pos.x == 10.0 and r[0].velocity.y == 1.0
    assert len(c) == 2 and c[0].id == 77 and c[0].species == "moss_hopper" and c[0].health == 84.5
    assert tk == 42 and sid == 100
    system.log("warn", "sensor-ok")
    display.clear()
    display.pixel(4, 8, 0xFF00FF00)
    display.print("group-a-ok")
"#;

    let wat_group_a = r#"
(module
  (import "cosmos:processor/sensor@0.1.0" "distance" (func $distance (result f32)))
  (import "cosmos:processor/sensor@0.1.0" "gps" (func $gps (param i32)))
  (import "cosmos:processor/sensor@0.1.0" "velocity" (func $velocity (param i32)))
  (import "cosmos:processor/sensor@0.1.0" "temperature" (func $temperature (result f32)))
  (import "cosmos:processor/sensor@0.1.0" "pressure" (func $pressure (result f32)))
  (import "cosmos:processor/sensor@0.1.0" "voxel" (func $voxel (param i32 i32 i32) (result i32)))
  (import "cosmos:processor/sensor@0.1.0" "radar" (func $radar (param f32 i32)))
  (import "cosmos:processor/sensor@0.1.0" "creatures" (func $creatures (param f32 i32)))
  (import "cosmos:processor/system@0.1.0" "tick" (func $sys_tick (result i64)))
  (import "cosmos:processor/system@0.1.0" "self-id" (func $self_id (result i64)))
  (import "cosmos:processor/system@0.1.0" "log" (func $sys_log (param i32 i32 i32)))
  (import "cosmos:processor/display@0.1.0" "print" (func $disp_print (param i32 i32)))
  (import "cosmos:processor/display@0.1.0" "clear" (func $disp_clear))
  (import "cosmos:processor/display@0.1.0" "pixel" (func $disp_pixel (param i32 i32 i32)))
  (memory (export "memory") 1)
  (data (i32.const 0) "sensor-ok")
  (data (i32.const 32) "group-a-ok")
  (global $heap (mut i32) (i32.const 4096))
  (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
    (local $ptr i32)
    (local.set $ptr (global.get $heap))
    (global.set $heap (i32.add (global.get $heap) (i32.and (i32.add (local.get 3) (i32.const 7)) (i32.const -8))))
    (local.get $ptr))
  (func (export "tick")
    ;; distance == 12.5
    (if (f32.ne (call $distance) (f32.const 12.5)) (then (unreachable)))
    ;; gps == (10, 20, 30) at ret=256
    (call $gps (i32.const 256))
    (if (i64.ne (i64.load (i32.const 256)) (i64.const 10)) (then (unreachable)))
    (if (i64.ne (i64.load (i32.const 264)) (i64.const 20)) (then (unreachable)))
    (if (i64.ne (i64.load (i32.const 272)) (i64.const 30)) (then (unreachable)))
    ;; velocity == (1.5, -2.25, 3.75) at ret=304
    (call $velocity (i32.const 304))
    (if (f32.ne (f32.load (i32.const 304)) (f32.const 1.5)) (then (unreachable)))
    (if (f32.ne (f32.load (i32.const 308)) (f32.const -2.25)) (then (unreachable)))
    (if (f32.ne (f32.load (i32.const 312)) (f32.const 3.75)) (then (unreachable)))
    ;; temperature == 298.5, pressure == 101250.0, voxel(1,0,0) == 7
    (if (f32.ne (call $temperature) (f32.const 298.5)) (then (unreachable)))
    (if (f32.ne (call $pressure) (f32.const 101250.0)) (then (unreachable)))
    (if (i32.ne (call $voxel (i32.const 1) (i32.const 0) (i32.const 0)) (i32.const 7)) (then (unreachable)))
    ;; radar(100.0) -> len == 1, id == 901
    (call $radar (f32.const 100.0) (i32.const 320))
    (if (i32.ne (i32.load (i32.const 324)) (i32.const 1)) (then (unreachable)))
    (if (i64.ne (i64.load (i32.load (i32.const 320))) (i64.const 901)) (then (unreachable)))
    ;; creatures(10.0) -> len == 2, first id == 77, health == 84.5 (at +28)
    (call $creatures (f32.const 10.0) (i32.const 336))
    (if (i32.ne (i32.load (i32.const 340)) (i32.const 2)) (then (unreachable)))
    (if (i64.ne (i64.load (i32.load (i32.const 336))) (i64.const 77)) (then (unreachable)))
    (if (f32.ne (f32.load (i32.add (i32.load (i32.const 336)) (i32.const 28))) (f32.const 84.5)) (then (unreachable)))
    ;; system.tick == 42, self-id == 100
    (if (i64.ne (call $sys_tick) (i64.const 42)) (then (unreachable)))
    (if (i64.ne (call $self_id) (i64.const 100)) (then (unreachable)))
    ;; log(warn=3, "sensor-ok"), display.clear, display.pixel, display.print
    (call $sys_log (i32.const 3) (i32.const 0) (i32.const 9))
    (call $disp_clear)
    (call $disp_pixel (i32.const 4) (i32.const 8) (i32.const 0xFF00FF00))
    (call $disp_print (i32.const 32) (i32.const 10))
  )
)
"#;

    let py_a = run_single_tick(
        python_instance(100, pos, ComputeChip::SiliconControl, py_group_a),
        full_parity_context(),
    );
    let wasm_a = run_single_tick(
        wasm_instance(100, pos, ComputeChip::SiliconControl, wat_group_a),
        full_parity_context(),
    );
    assert_eq!(
        py_a, wasm_a,
        "Group A (sensor/system/display) parity mismatch"
    );
    assert!(matches!(py_a, ScriptTickResult::Output(_)));

    // --- Group B: actuator (9 methods) ---
    for &(iface, func) in &[
        ("actuator", "motor-set-angular-velocity"),
        ("actuator", "piston-set-target"),
        ("actuator", "hinge-set-angle"),
        ("actuator", "thruster-set-power"),
        ("actuator", "weapon-fire"),
        ("actuator", "weapon-target-nearest-creature"),
        ("actuator", "weapon-target-creature"),
        ("actuator", "builder-place"),
        ("actuator", "builder-remove"),
    ] {
        covered.insert((iface, func));
    }

    let py_group_b = r"
import actuator

def tick():
    actuator.motor_set_angular_velocity(1, 1, 0, 6.25)
    actuator.piston_set_target(1, 2, 0, 2.5)
    actuator.hinge_set_angle(1, 3, 0, 1.25)
    actuator.thruster_set_power(0.75)
    actuator.weapon_target_nearest_creature(10.0)
    actuator.weapon_target_creature(77)
    actuator.weapon_fire()
    actuator.builder_place(0, 1, 0, 4)
    actuator.builder_remove(0, 2, 0)
";

    let wat_group_b = r#"
(module
  (import "cosmos:processor/actuator@0.1.0" "motor-set-angular-velocity" (func $motor (param i32 i32 i32 f32)))
  (import "cosmos:processor/actuator@0.1.0" "piston-set-target" (func $piston (param i32 i32 i32 f32)))
  (import "cosmos:processor/actuator@0.1.0" "hinge-set-angle" (func $hinge (param i32 i32 i32 f32)))
  (import "cosmos:processor/actuator@0.1.0" "thruster-set-power" (func $thruster (param f32)))
  (import "cosmos:processor/actuator@0.1.0" "weapon-target-nearest-creature" (func $target_nearest (param f32)))
  (import "cosmos:processor/actuator@0.1.0" "weapon-target-creature" (func $target_id (param i64)))
  (import "cosmos:processor/actuator@0.1.0" "weapon-fire" (func $fire))
  (import "cosmos:processor/actuator@0.1.0" "builder-place" (func $place (param i32 i32 i32 i32)))
  (import "cosmos:processor/actuator@0.1.0" "builder-remove" (func $remove (param i32 i32 i32)))
  (func (export "tick")
    (call $motor (i32.const 1) (i32.const 1) (i32.const 0) (f32.const 6.25))
    (call $piston (i32.const 1) (i32.const 2) (i32.const 0) (f32.const 2.5))
    (call $hinge (i32.const 1) (i32.const 3) (i32.const 0) (f32.const 1.25))
    (call $thruster (f32.const 0.75))
    (call $target_nearest (f32.const 10.0))
    (call $target_id (i64.const 77))
    (call $fire)
    (call $place (i32.const 0) (i32.const 1) (i32.const 0) (i32.const 4))
    (call $remove (i32.const 0) (i32.const 2) (i32.const 0))
  )
)
"#;

    let py_b = run_single_tick(
        python_instance(101, pos, ComputeChip::SiliconControl, py_group_b),
        full_parity_context(),
    );
    let wasm_b = run_single_tick(
        wasm_instance(101, pos, ComputeChip::SiliconControl, wat_group_b),
        full_parity_context(),
    );
    assert_eq!(py_b, wasm_b, "Group B (actuator) parity mismatch");
    assert!(matches!(py_b, ScriptTickResult::Output(_)));

    // --- Group C: radio (2) + disk (2) + random (2) = 6 methods ---
    for &(iface, func) in &[
        ("radio", "send"),
        ("radio", "recv"),
        ("disk", "read"),
        ("disk", "write"),
        ("random", "next-u64"),
        ("random", "next-f32"),
    ] {
        covered.insert((iface, func));
    }

    let py_group_c = r#"
import display
import disk
import radio
import random

def tick():
    msg = radio.recv(7)
    empty = radio.recv(7)
    assert msg == b"hi"
    assert empty is None
    radio.send(3, msg)
    seed_page = disk.read(1)
    assert seed_page == b"seed"
    disk.write(2, b"page2")
    assert disk.read(2) == b"page2"
    r_u64 = random.next_u64()
    r_f32 = random.next_f32()
    # Encode deterministic PRNG outputs into radio payload so parity checks exact bit equality!
    payload = r_u64.to_bytes(8, "little") + int(r_f32 * 1000000.0).to_bytes(4, "little")
    radio.send(9, payload)
    display.print("group-c-ok")
"#;

    let wat_group_c = r#"
(module
  (import "cosmos:processor/radio@0.1.0" "recv" (func $radio_recv (param i32 i32)))
  (import "cosmos:processor/radio@0.1.0" "send" (func $radio_send (param i32 i32 i32)))
  (import "cosmos:processor/disk@0.1.0" "read" (func $disk_read (param i32 i32)))
  (import "cosmos:processor/disk@0.1.0" "write" (func $disk_write (param i32 i32 i32)))
  (import "cosmos:processor/random@0.1.0" "next-u64" (func $rand_u64 (result i64)))
  (import "cosmos:processor/random@0.1.0" "next-f32" (func $rand_f32 (result f32)))
  (import "cosmos:processor/display@0.1.0" "print" (func $disp_print (param i32 i32)))
  (memory (export "memory") 1)
  (data (i32.const 0) "page2")
  (data (i32.const 16) "group-c-ok")
  (global $heap (mut i32) (i32.const 4096))
  (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
    (local $ptr i32)
    (local.set $ptr (global.get $heap))
    (global.set $heap (i32.add (global.get $heap) (i32.and (i32.add (local.get 3) (i32.const 7)) (i32.const -8))))
    (local.get $ptr))
  (func (export "tick")
    (local $ptr i32)
    (local $len i32)
    ;; radio.recv(7) -> Some("hi") at ret=256
    (call $radio_recv (i32.const 7) (i32.const 256))
    (if (i32.ne (i32.load (i32.const 256)) (i32.const 1)) (then (unreachable)))
    (local.set $ptr (i32.load (i32.const 260)))
    (local.set $len (i32.load (i32.const 264)))
    (if (i32.ne (local.get $len) (i32.const 2)) (then (unreachable)))
    ;; second radio.recv(7) -> None (discriminant 0)
    (call $radio_recv (i32.const 7) (i32.const 280))
    (if (i32.ne (i32.load (i32.const 280)) (i32.const 0)) (then (unreachable)))
    ;; radio.send(3, msg)
    (call $radio_send (i32.const 3) (local.get $ptr) (local.get $len))
    ;; disk.read(1) -> len 4
    (call $disk_read (i32.const 1) (i32.const 300))
    (if (i32.ne (i32.load (i32.const 304)) (i32.const 4)) (then (unreachable)))
    ;; disk.write(2, "page2") and read back
    (call $disk_write (i32.const 2) (i32.const 0) (i32.const 5))
    (call $disk_read (i32.const 2) (i32.const 316))
    (if (i32.ne (i32.load (i32.const 320)) (i32.const 5)) (then (unreachable)))
    ;; deterministic random -> pack into 12-byte radio payload on channel 9
    (i64.store (i32.const 512) (call $rand_u64))
    (i32.store (i32.const 520) (i32.trunc_f64_u (f64.mul (f64.promote_f32 (call $rand_f32)) (f64.const 1000000.0))))
    (call $radio_send (i32.const 9) (i32.const 512) (i32.const 12))
    (call $disp_print (i32.const 16) (i32.const 10))
  )
)
"#;

    let py_c = run_single_tick(
        python_instance(102, pos, ComputeChip::SiliconControl, py_group_c),
        full_parity_context(),
    );
    let wasm_c = run_single_tick(
        wasm_instance(102, pos, ComputeChip::SiliconControl, wat_group_c),
        full_parity_context(),
    );
    assert_eq!(py_c, wasm_c, "Group C (radio/disk/random) parity mismatch");
    assert!(matches!(py_c, ScriptTickResult::Output(_)));

    // --- Group D: agri (7) + signal-io (2) + logistics-io (5) + machine-io (3) + power-io (3) + orbit (3) = 23 methods ---
    for &(iface, func) in &[
        ("agri", "soil-moisture"),
        ("agri", "soil-nutrient"),
        ("agri", "crop-stage"),
        ("agri", "crop-harvestable"),
        ("agri", "harvest"),
        ("agri", "plant"),
        ("agri", "fertilize"),
        ("signal-io", "read"),
        ("signal-io", "write"),
        ("logistics-io", "container-list"),
        ("logistics-io", "container-insert"),
        ("logistics-io", "container-extract"),
        ("logistics-io", "belt-speed"),
        ("logistics-io", "sorter-set-filter"),
        ("machine-io", "status"),
        ("machine-io", "progress"),
        ("machine-io", "set-recipe"),
        ("power-io", "supply"),
        ("power-io", "demand"),
        ("power-io", "satisfaction"),
        ("orbit", "current"),
        ("orbit", "hohmann"),
        ("orbit", "circularize"),
    ] {
        covered.insert((iface, func));
    }

    let py_group_d = r#"
import agri
import display
import logistics_io
import machine_io
import orbit
import power_io
import signal_io

def tick():
    assert agri.soil_moisture(2, 0, 0) == 0.75
    assert agri.soil_nutrient(2, 0, 0) == 0.5
    assert agri.crop_stage(2, 0, 0) == 3
    assert agri.crop_harvestable(2, 0, 0) is True
    agri.harvest(2, 0, 0)
    agri.plant(2, 0, 1, 15)
    agri.fertilize(2, 0, 1)

    sig = signal_io.read(3, 0, 0, 5)
    assert sig == 11
    signal_io.write(3, 0, 0, 5, 14)

    items = logistics_io.container_list(4, 0, 0)
    assert len(items) == 1 and items[0] == (9, 6)
    inserted = logistics_io.container_insert(4, 0, 0, 9, 8)
    assert inserted == 4
    extracted = logistics_io.container_extract(4, 0, 0, 9, 3)
    assert extracted == 3
    assert logistics_io.belt_speed(4, 0, 1) == 2.5
    logistics_io.sorter_set_filter(4, 0, 1, 9)

    assert machine_io.status(5, 0, 0) == "working"
    assert machine_io.progress(5, 0, 0) == 0.5
    machine_io.set_recipe(5, 0, 0, "steel_ingot")

    assert power_io.supply(6, 0, 0) == 1500.0
    assert power_io.demand(6, 0, 0) == 1000.0
    assert power_io.satisfaction(6, 0, 0) == 1.0

    el = orbit.current()
    assert el.semi_major_axis_m == 700000.0
    assert el.eccentricity == 0.1
    assert el.inclination_rad == 0.25
    assert abs(el.periapsis_m - 130000.0) < 1e-6
    assert abs(el.apoapsis_m - 270000.0) < 1e-6
    plan = orbit.hohmann(400000.0)
    assert plan.burn1_dv > 0.0 and plan.burn2_dv > 0.0 and plan.transfer_time_s > 0.0
    dv = orbit.circularize()
    assert dv > 0.0
    display.print("group-d-ok")
"#;

    let wat_group_d = r#"
(module
  (import "cosmos:processor/agri@0.1.0" "soil-moisture" (func $moisture (param i32 i32 i32) (result f32)))
  (import "cosmos:processor/agri@0.1.0" "soil-nutrient" (func $nutrient (param i32 i32 i32) (result f32)))
  (import "cosmos:processor/agri@0.1.0" "crop-stage" (func $stage (param i32 i32 i32) (result i32)))
  (import "cosmos:processor/agri@0.1.0" "crop-harvestable" (func $harvestable (param i32 i32 i32) (result i32)))
  (import "cosmos:processor/agri@0.1.0" "harvest" (func $harvest (param i32 i32 i32)))
  (import "cosmos:processor/agri@0.1.0" "plant" (func $plant (param i32 i32 i32 i32)))
  (import "cosmos:processor/agri@0.1.0" "fertilize" (func $fertilize (param i32 i32 i32)))
  (import "cosmos:processor/signal-io@0.1.0" "read" (func $sig_read (param i32 i32 i32 i32) (result i32)))
  (import "cosmos:processor/signal-io@0.1.0" "write" (func $sig_write (param i32 i32 i32 i32 i32)))
  (import "cosmos:processor/logistics-io@0.1.0" "container-list" (func $c_list (param i32 i32 i32 i32)))
  (import "cosmos:processor/logistics-io@0.1.0" "container-insert" (func $c_ins (param i32 i32 i32 i32 i32) (result i32)))
  (import "cosmos:processor/logistics-io@0.1.0" "container-extract" (func $c_ext (param i32 i32 i32 i32 i32) (result i32)))
  (import "cosmos:processor/logistics-io@0.1.0" "belt-speed" (func $belt_spd (param i32 i32 i32) (result f32)))
  (import "cosmos:processor/logistics-io@0.1.0" "sorter-set-filter" (func $sorter (param i32 i32 i32 i32)))
  (import "cosmos:processor/machine-io@0.1.0" "status" (func $m_status (param i32 i32 i32) (result i32)))
  (import "cosmos:processor/machine-io@0.1.0" "progress" (func $m_prog (param i32 i32 i32) (result f32)))
  (import "cosmos:processor/machine-io@0.1.0" "set-recipe" (func $m_recipe (param i32 i32 i32 i32 i32)))
  (import "cosmos:processor/power-io@0.1.0" "supply" (func $p_sup (param i32 i32 i32) (result f32)))
  (import "cosmos:processor/power-io@0.1.0" "demand" (func $p_dem (param i32 i32 i32) (result f32)))
  (import "cosmos:processor/power-io@0.1.0" "satisfaction" (func $p_sat (param i32 i32 i32) (result f32)))
  (import "cosmos:processor/orbit@0.1.0" "current" (func $orb_cur (param i32)))
  (import "cosmos:processor/orbit@0.1.0" "hohmann" (func $orb_hoh (param f64 i32)))
  (import "cosmos:processor/orbit@0.1.0" "circularize" (func $orb_circ (result f64)))
  (import "cosmos:processor/display@0.1.0" "print" (func $disp_print (param i32 i32)))
  (memory (export "memory") 1)
  (data (i32.const 0) "steel_ingot")
  (data (i32.const 32) "group-d-ok")
  (global $heap (mut i32) (i32.const 4096))
  (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
    (local $ptr i32)
    (local.set $ptr (global.get $heap))
    (global.set $heap (i32.add (global.get $heap) (i32.and (i32.add (local.get 3) (i32.const 7)) (i32.const -8))))
    (local.get $ptr))
  (func (export "tick")
    ;; agri
    (if (f32.ne (call $moisture (i32.const 2) (i32.const 0) (i32.const 0)) (f32.const 0.75)) (then (unreachable)))
    (if (f32.ne (call $nutrient (i32.const 2) (i32.const 0) (i32.const 0)) (f32.const 0.5)) (then (unreachable)))
    (if (i32.ne (call $stage (i32.const 2) (i32.const 0) (i32.const 0)) (i32.const 3)) (then (unreachable)))
    (if (i32.ne (call $harvestable (i32.const 2) (i32.const 0) (i32.const 0)) (i32.const 1)) (then (unreachable)))
    (call $harvest (i32.const 2) (i32.const 0) (i32.const 0))
    (call $plant (i32.const 2) (i32.const 0) (i32.const 1) (i32.const 15))
    (call $fertilize (i32.const 2) (i32.const 0) (i32.const 1))
    ;; signal-io (dx, dy, dz, channel, value)
    (if (i32.ne (call $sig_read (i32.const 3) (i32.const 0) (i32.const 0) (i32.const 5)) (i32.const 11)) (then (unreachable)))
    (call $sig_write (i32.const 3) (i32.const 0) (i32.const 0) (i32.const 5) (i32.const 14))
    ;; logistics-io
    (call $c_list (i32.const 4) (i32.const 0) (i32.const 0) (i32.const 256))
    (if (i32.ne (i32.load (i32.const 260)) (i32.const 1)) (then (unreachable)))
    (if (i32.ne (call $c_ins (i32.const 4) (i32.const 0) (i32.const 0) (i32.const 9) (i32.const 8)) (i32.const 4)) (then (unreachable)))
    (if (i32.ne (call $c_ext (i32.const 4) (i32.const 0) (i32.const 0) (i32.const 9) (i32.const 3)) (i32.const 3)) (then (unreachable)))
    (if (f32.ne (call $belt_spd (i32.const 4) (i32.const 0) (i32.const 1)) (f32.const 2.5)) (then (unreachable)))
    (call $sorter (i32.const 4) (i32.const 0) (i32.const 1) (i32.const 9))
    ;; machine-io (working == 1)
    (if (i32.ne (call $m_status (i32.const 5) (i32.const 0) (i32.const 0)) (i32.const 1)) (then (unreachable)))
    (if (f32.ne (call $m_prog (i32.const 5) (i32.const 0) (i32.const 0)) (f32.const 0.5)) (then (unreachable)))
    (call $m_recipe (i32.const 5) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 11))
    ;; power-io
    (if (f32.ne (call $p_sup (i32.const 6) (i32.const 0) (i32.const 0)) (f32.const 1500.0)) (then (unreachable)))
    (if (f32.ne (call $p_dem (i32.const 6) (i32.const 0) (i32.const 0)) (f32.const 1000.0)) (then (unreachable)))
    (if (f32.ne (call $p_sat (i32.const 6) (i32.const 0) (i32.const 0)) (f32.const 1.0)) (then (unreachable)))
    ;; orbit
    (call $orb_cur (i32.const 304))
    (if (f64.ne (f64.load (i32.const 304)) (f64.const 700000.0)) (then (unreachable)))
    (if (f64.ne (f64.load (i32.const 312)) (f64.const 0.1)) (then (unreachable)))
    (if (f64.ne (f64.load (i32.const 320)) (f64.const 0.25)) (then (unreachable)))
    (call $orb_hoh (f64.const 400000.0) (i32.const 352))
    (if (f64.le (f64.load (i32.const 352)) (f64.const 0.0)) (then (unreachable)))
    (if (f64.le (call $orb_circ) (f64.const 0.0)) (then (unreachable)))
    (call $disp_print (i32.const 32) (i32.const 10))
  )
)
"#;

    let py_d = run_single_tick(
        python_instance(103, pos, ComputeChip::SiliconControl, py_group_d),
        full_parity_context(),
    );
    let wasm_d = run_single_tick(
        wasm_instance(103, pos, ComputeChip::SiliconControl, wat_group_d),
        full_parity_context(),
    );
    assert_eq!(
        py_d, wasm_d,
        "Group D (agri/signal/logistics/machine/power/orbit) parity mismatch"
    );
    assert!(matches!(py_d, ScriptTickResult::Output(_)));

    // Verify our automated parity test exercised EVERY SINGLE WIT method in WIT_CAPABILITIES!
    let expected: BTreeSet<(&str, &str)> = WIT_CAPABILITIES
        .iter()
        .map(|cap| (cap.wit_interface, cap.wit_function))
        .collect();
    assert_eq!(
        covered, expected,
        "parity test must cover 100% of canonical processor.wit methods"
    );
}

// ============================================================================
// 3. Deterministic Infinite Loop & Memory Bomb Halting (Top-Level AND tick())
// ============================================================================

#[test]
fn python_top_level_and_tick_infinite_loops_halt_deterministically() {
    let validator = ScriptValidator::new().expect("validator");
    let mut runtime = ScriptRuntime::with_worker_count(validator.engine().clone(), 1);
    let pos = WorldPos { x: 0, y: 0, z: 0 };

    // Top-level infinite loop halts deterministically during module load (no watchdog thread!).
    let top_loop = python_instance(
        1,
        pos,
        ComputeChip::StoneLogic,
        "while True:\n    pass\ndef tick():\n    pass\n",
    );
    let err = runtime
        .validate_and_upsert(&validator, top_loop)
        .expect_err("top-level infinite loop must halt deterministically");
    assert!(
        err.to_string().contains("step budget"),
        "unexpected error: {err}"
    );

    // tick() infinite loop halts deterministically.
    let tick_loop = python_instance(
        2,
        pos,
        ComputeChip::StoneLogic,
        "def tick():\n    while True:\n        pass\n",
    );
    let res = run_single_tick(tick_loop, ScriptTickContext::default());
    let ScriptTickResult::Trap(trap) = res else {
        panic!("expected tick infinite loop trap, got {res:?}");
    };
    assert!(
        trap.error.contains("step budget"),
        "unexpected trap: {}",
        trap.error
    );

    // Malicious try/except BaseException loop cannot escape step metering!
    let try_except_loop = python_instance(
        3,
        pos,
        ComputeChip::StoneLogic,
        "def tick():\n    while True:\n        try:\n            while True:\n                pass\n        except BaseException:\n            pass\n",
    );
    let res = run_single_tick(try_except_loop, ScriptTickContext::default());
    assert!(matches!(res, ScriptTickResult::Trap(_)));

    // Bulk builtin CPU/iteration loop `sum(range(10_000_000))` halts deterministically.
    let range_bomb = python_instance(
        4,
        pos,
        ComputeChip::StoneLogic,
        "def tick():\n    _ = sum(range(10_000_000))\n",
    );
    let res = run_single_tick(range_bomb, ScriptTickContext::default());
    assert!(matches!(res, ScriptTickResult::Trap(_)));

    // Infinite recursion halts deterministically.
    let recursion_bomb = python_instance(
        5,
        pos,
        ComputeChip::StoneLogic,
        "def f():\n    return f()\ndef tick():\n    f()\n",
    );
    let res = run_single_tick(recursion_bomb, ScriptTickContext::default());
    assert!(matches!(res, ScriptTickResult::Trap(_)));
}

#[test]
fn python_top_level_and_tick_memory_bombs_halt_deterministically() {
    let validator = ScriptValidator::new().expect("validator");
    let mut runtime = ScriptRuntime::with_worker_count(validator.engine().clone(), 1);
    let pos = WorldPos { x: 0, y: 0, z: 0 };

    // Top-level string multiply memory bomb halts during module load.
    let top_mem = python_instance(
        10,
        pos,
        ComputeChip::StoneLogic,
        "x = 'a' * 100_000_000\ndef tick():\n    pass\n",
    );
    let err = runtime
        .validate_and_upsert(&validator, top_mem)
        .expect_err("top-level memory bomb must fail load");
    assert!(
        err.to_string().contains("memory limit") || err.to_string().contains("MemoryError"),
        "unexpected error: {err}"
    );

    // Various tick() memory bombs: str*N, bytearray(N), list append loop, str doubling, bigint pow/shift.
    let bombs = [
        ("str_mul", "def tick():\n    x = 'a' * 50_000_000\n"),
        ("bytearray", "def tick():\n    b = bytearray(50_000_000)\n"),
        ("bytes_alloc", "def tick():\n    b = bytes(50_000_000)\n"),
        (
            "list_range",
            "def tick():\n    xs = list(range(5_000_000))\n",
        ),
        (
            "str_double",
            "def tick():\n    s = 'x' * 1024\n    for _ in range(30):\n        s = s + s\n",
        ),
        (
            "append_loop",
            "buf = []\ndef tick():\n    for _ in range(200):\n        buf.append(b'x' * 65536)\n",
        ),
        ("bigint_pow", "def tick():\n    x = 2 ** 10_000_000\n"),
        ("bigint_shift", "def tick():\n    x = 1 << 10_000_000\n"),
    ];

    for (idx, (label, src)) in bombs.iter().enumerate() {
        let mut inst = python_instance(20 + idx as u64, pos, ComputeChip::StoneLogic, src);
        inst.quota = ScriptQuota {
            fuel_per_tick: 100_000,
            max_memory_bytes: 256 * 1024,
            max_table_elements: 128,
        };
        let res = run_single_tick(inst, ScriptTickContext::default());
        assert!(
            matches!(res, ScriptTickResult::Trap(_)),
            "python memory bomb '{label}' must trap, got {res:?}"
        );
    }
}

#[test]
fn wasm_top_level_and_tick_infinite_loops_and_memory_table_bombs_halt_deterministically() {
    let validator = ScriptValidator::new().expect("validator");
    let mut runtime = ScriptRuntime::with_worker_count(validator.engine().clone(), 1);
    let pos = WorldPos { x: 0, y: 0, z: 0 };

    // Top-level (start $init) infinite loop halts deterministically during instantiation!
    let top_loop = wasm_instance(
        1,
        pos,
        ComputeChip::StoneLogic,
        r#"
(module
  (func $init (loop $l (br $l)))
  (start $init)
  (func (export "tick"))
)
"#,
    );
    runtime
        .validate_and_upsert(&validator, top_loop)
        .expect_err("wasm top-level start infinite loop must halt deterministically");

    // Top-level initial memory > max_memory_bytes rejected by Store::limiter!
    let top_mem = wasm_instance(
        2,
        pos,
        ComputeChip::StoneLogic,
        r#"
(module
  (memory 200) ;; 200 * 64 KiB = 12.8 MiB > StoneLogic 2 MiB
  (func (export "tick"))
)
"#,
    );
    let err = runtime
        .validate_and_upsert(&validator, top_mem)
        .expect_err("wasm oversized initial memory must be rejected by ResourceLimiter");
    assert!(
        err.to_string().contains("memory limit") || err.to_string().contains("memory"),
        "unexpected error: {err}"
    );

    // tick() infinite loop halts deterministically via fuel.
    let tick_loop = wasm_instance(
        3,
        pos,
        ComputeChip::StoneLogic,
        r#"
(module
  (func (export "tick")
    (loop $l (br $l)))
)
"#,
    );
    let res = run_single_tick(tick_loop, ScriptTickContext::default());
    assert!(matches!(res, ScriptTickResult::Trap(_)));

    // tick() memory.grow bomb trapped immediately by Store::limiter!
    let grow_bomb = wasm_instance(
        4,
        pos,
        ComputeChip::StoneLogic,
        r#"
(module
  (memory 1)
  (func (export "tick")
    (drop (memory.grow (i32.const 1024))))
)
"#,
    );
    let res = run_single_tick(grow_bomb, ScriptTickContext::default());
    let ScriptTickResult::Trap(trap) = res else {
        panic!("wasm memory.grow bomb must trap via ResourceLimiter");
    };
    assert!(
        trap.error.contains("memory limit"),
        "expected ResourceLimiter memory limit error, got: {}",
        trap.error
    );

    // tick() table.grow bomb trapped immediately by Store::limiter!
    let table_bomb = wasm_instance(
        5,
        pos,
        ComputeChip::StoneLogic,
        r#"
(module
  (table $t 1 funcref)
  (func (export "tick")
    (drop (table.grow $t (ref.null func) (i32.const 1024))))
)
"#,
    );
    let res = run_single_tick(table_bomb, ScriptTickContext::default());
    let ScriptTickResult::Trap(trap) = res else {
        panic!("wasm table.grow bomb must trap via ResourceLimiter");
    };
    assert!(
        trap.error.contains("table limit"),
        "expected ResourceLimiter table limit error, got: {}",
        trap.error
    );
}

// ============================================================================
// 4. Python Sandbox Hardening (Forbidden Modules & Builtins)
// ============================================================================

#[test]
fn python_sandbox_blocks_forbidden_imports_and_dangerous_builtins() {
    let validator = ScriptValidator::new().expect("validator");
    let mut runtime = ScriptRuntime::with_worker_count(validator.engine().clone(), 1);
    let pos = WorldPos { x: 0, y: 0, z: 0 };

    let forbidden_imports = [
        "import os\ndef tick(): pass\n",
        "import sys\ndef tick(): pass\n",
        "import builtins\ndef tick(): pass\n",
        "import socket\ndef tick(): pass\n",
        "import io\ndef tick(): pass\n",
        "import subprocess\ndef tick(): pass\n",
        "from os import system\ndef tick(): pass\n",
    ];
    for (i, src) in forbidden_imports.iter().enumerate() {
        let inst = python_instance(100 + i as u64, pos, ComputeChip::StoneLogic, src);
        let err = runtime
            .validate_and_upsert(&validator, inst)
            .expect_err("forbidden import must be rejected");
        assert!(
            err.to_string().contains("ImportError") || err.to_string().contains("not allowed"),
            "unexpected error for `{src}`: {err}"
        );
    }

    let forbidden_builtins = [
        "def tick():\n    eval('1 + 1')\n",
        "def tick():\n    exec('x = 1')\n",
        "def tick():\n    compile('1', 'a', 'eval')\n",
        "def tick():\n    open('/etc/passwd')\n",
        "def tick():\n    globals()\n",
        "def tick():\n    locals()\n",
        "def tick():\n    vars()\n",
    ];
    for (i, src) in forbidden_builtins.iter().enumerate() {
        let inst = python_instance(200 + i as u64, pos, ComputeChip::StoneLogic, src);
        let res = run_single_tick(inst, ScriptTickContext::default());
        let ScriptTickResult::Trap(trap) = res else {
            panic!("forbidden builtin `{src}` must trap");
        };
        assert!(
            trap.error.contains("NameError"),
            "expected NameError for `{src}`, got: {}",
            trap.error
        );
    }

    // Legitimate `from sensor import gps` works cleanly.
    let allowed_from = python_instance(
        250,
        pos,
        ComputeChip::StoneLogic,
        "from sensor import gps\nimport display\ndef tick():\n    p = gps()\n    display.print(str(p.x))\n",
    );
    let res = run_single_tick(allowed_from, ScriptTickContext::default());
    assert!(matches!(res, ScriptTickResult::Output(_)));
}

// ============================================================================
// 5. Security: Untrusted Save Data Cannot Reach Component::deserialize
// ============================================================================

#[test]
fn untrusted_wasm_payload_and_foreign_cache_cannot_reach_deserialize() {
    let dir =
        std::env::temp_dir().join(format!("cosmos-untrusted-aot-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let validator =
        ScriptValidator::with_aot_cache(LocalAotCache::with_dir(dir.clone())).expect("validator");

    // Raw/garbage/untrusted bytes passed as component_bytes must fail safe validation, NEVER
    // hitting Component::deserialize.
    let bad_module = ScriptModule {
        processor_pos: WorldPos { x: 0, y: 0, z: 0 },
        language: ScriptLanguage::Wasm,
        wasm_bytes: Some(b"ELF_NATIVE_SHELLCODE_FROM_SAVE_FILE".to_vec()),
    };
    assert!(
        validator
            .validate_component(&bad_module, ScriptQuota::default())
            .is_err()
    );

    // Valid component compiles cleanly into the local ephemeral cache dir.
    let valid_bytes = compile_wasm_component(DEFAULT_WAT).expect("compile");
    let valid_module = ScriptModule {
        processor_pos: WorldPos { x: 0, y: 0, z: 0 },
        language: ScriptLanguage::Wasm,
        wasm_bytes: Some(valid_bytes.clone()),
    };
    assert!(
        validator
            .validate_component(&valid_module, ScriptQuota::default())
            .is_ok()
    );

    let key = LocalAotCache::cache_key(validator.engine(), &valid_bytes);
    let artifact = validator.aot_cache().artifact_path(&key);
    assert!(
        artifact.exists(),
        "local ephemeral AOT artifact should exist"
    );

    // Overwrite cache file with malicious save bytes -> validator detects blake3 digest mismatch
    // and recompiles safely without ever passing foreign bytes to Component::deserialize!
    std::fs::write(&artifact, b"MALICIOUS_EXTERNAL_CACHE_INJECTION").expect("tamper");
    assert!(
        validator
            .validate_component(&valid_module, ScriptQuota::default())
            .is_ok()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// ============================================================================
// 6. Circuit Breaker (3 Traps in 60s / 1 200 Ticks) + State Preservation
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn circuit_breaker_discards_uncommitted_effects_preserves_state_and_trips_on_third_trap() {
    let validator = ScriptValidator::new().expect("validator");
    let mut runtime = ScriptRuntime::with_worker_count(validator.engine().clone(), 2);
    let pos = WorldPos { x: 0, y: 0, z: 0 };

    // Python script: increments persistent global `runs`, writes a display print & disk page,
    // and traps on runs 1, 2, 4 (while succeeding on run 3 to prove persistent state survived!).
    let py_src = r#"
import display
import disk

runs = 0

def tick():
    global runs
    runs += 1
    display.print(f"attempt-{runs}")
    disk.write(1, f"v{runs}".encode())
    if runs in (1, 2, 4):
        raise RuntimeError(f"boom-{runs}")
"#;
    let id = ProcessorId(1);
    runtime
        .validate_and_upsert(
            &validator,
            python_instance(1, pos, ComputeChip::SiliconControl, py_src),
        )
        .expect("upsert");
    runtime.start(id).expect("start");
    let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());

    // Tick 10: Trap #1 -> uncommitted effects discarded, still running!
    let r1 = runtime.tick(
        &budgets,
        FxHashMap::from_iter([(
            id,
            ScriptTickContext {
                tick: 10,
                ..ScriptTickContext::default()
            },
        )]),
    );
    match &r1[0] {
        ScriptTickResult::Trap(t) => {
            assert_eq!(t.recent_trap_count, 1);
            assert!(!t.circuit_breaker_tripped);
        }
        ScriptTickResult::Output(other) => panic!("expected trap #1, got {other:?}"),
    }
    assert!(runtime.is_running(id));

    // Tick 20: Trap #2 -> uncommitted effects discarded, still running!
    let r2 = runtime.tick(
        &budgets,
        FxHashMap::from_iter([(
            id,
            ScriptTickContext {
                tick: 20,
                ..ScriptTickContext::default()
            },
        )]),
    );
    match &r2[0] {
        ScriptTickResult::Trap(t) => {
            assert_eq!(t.recent_trap_count, 2);
            assert!(!t.circuit_breaker_tripped);
        }
        ScriptTickResult::Output(other) => panic!("expected trap #2, got {other:?}"),
    }
    assert!(runtime.is_running(id));

    // Tick 30: Run #3 succeeds! Persistent global `runs == 3` survived earlier traps!
    let r3 = runtime.tick(
        &budgets,
        FxHashMap::from_iter([(
            id,
            ScriptTickContext {
                tick: 30,
                ..ScriptTickContext::default()
            },
        )]),
    );
    match &r3[0] {
        ScriptTickResult::Output(o) => {
            assert_eq!(
                o.effects,
                vec![
                    ScriptEffect::Print("attempt-3".to_owned()),
                    ScriptEffect::DiskWrite {
                        addr: 1,
                        data: b"v3".to_vec(),
                    },
                ]
            );
        }
        ScriptTickResult::Trap(other) => panic!("expected output on run #3, got {other:?}"),
    }
    assert!(runtime.is_running(id));

    // Tick 40: Trap #3 within 1 200 ticks -> trips circuit breaker, running becomes false!
    let r4 = runtime.tick(
        &budgets,
        FxHashMap::from_iter([(
            id,
            ScriptTickContext {
                tick: 40,
                ..ScriptTickContext::default()
            },
        )]),
    );
    match &r4[0] {
        ScriptTickResult::Trap(t) => {
            assert_eq!(t.recent_trap_count, 3);
            assert!(t.circuit_breaker_tripped);
        }
        ScriptTickResult::Output(other) => {
            panic!("expected circuit-breaker trap #3, got {other:?}")
        }
    }
    assert!(!runtime.is_running(id));

    // Wasm script: tests same 3-trap circuit breaker + linear memory preservation + expiry > 1200 ticks.
    let wasm_wat = r#"
(module
  (import "cosmos:processor/display@0.1.0" "print" (func $print (param i32 i32)))
  (memory (export "memory") 1)
  (data (i32.const 0) "wasm-ok")
  (global $count (mut i32) (i32.const 0))
  (func (export "tick")
    (global.set $count (i32.add (global.get $count) (i32.const 1)))
    (call $print (i32.const 0) (i32.const 7))
    ;; trap on calls 1, 2, 3, 4
    (if (i32.le_s (global.get $count) (i32.const 4)) (then (unreachable)))
  )
)
"#;
    let wid = ProcessorId(2);
    runtime
        .validate_and_upsert(
            &validator,
            wasm_instance(2, pos, ComputeChip::SiliconControl, wasm_wat),
        )
        .expect("upsert wasm");
    runtime.start(wid).expect("start wasm");
    let wbudgets = runtime.allocated_budgets(GlobalScriptBudget::default());

    // Traps at ticks 100 and 200 (2 traps).
    for t in [100u64, 200] {
        let r = runtime.tick(
            &wbudgets,
            FxHashMap::from_iter([(
                wid,
                ScriptTickContext {
                    tick: t,
                    ..ScriptTickContext::default()
                },
            )]),
        );
        assert!(matches!(
            &r[0],
            ScriptTickResult::Trap(tr) if !tr.circuit_breaker_tripped
        ));
    }
    // Trap at tick 100 + 1200 + 1: trap at tick 100 expired, so count is STILL 2 (not tripped!).
    let r_exp = runtime.tick(
        &wbudgets,
        FxHashMap::from_iter([(
            wid,
            ScriptTickContext {
                tick: 100 + CIRCUIT_BREAKER_WINDOW_TICKS + 1,
                ..ScriptTickContext::default()
            },
        )]),
    );
    assert!(matches!(
        &r_exp[0],
        ScriptTickResult::Trap(tr) if tr.recent_trap_count == 2 && !tr.circuit_breaker_tripped
    ));
    assert!(runtime.is_running(wid));

    // Trap 4 just 5 ticks later -> 3rd trap inside window -> trips circuit breaker!
    let r_trip = runtime.tick(
        &wbudgets,
        FxHashMap::from_iter([(
            wid,
            ScriptTickContext {
                tick: 100 + CIRCUIT_BREAKER_WINDOW_TICKS + 6,
                ..ScriptTickContext::default()
            },
        )]),
    );
    assert!(matches!(
        &r_trip[0],
        ScriptTickResult::Trap(tr) if tr.recent_trap_count == 3 && tr.circuit_breaker_tripped
    ));
    assert!(!runtime.is_running(wid));
}

// ============================================================================
// 7. Priority-Sorted Global Budget & Dedicated Worker Pool Determinism
// ============================================================================

#[test]
fn runtime_priority_budget_and_worker_pool_determinism() {
    let validator = ScriptValidator::new().expect("validator");
    let mut rt1 = ScriptRuntime::with_worker_count(validator.engine().clone(), 1);
    let mut rt4 = ScriptRuntime::with_worker_count(validator.engine().clone(), 4);

    let py_active = r"
import display
import random
def tick():
    display.print(str(random.next_u64()))
";
    let py_idle = "def tick():\n    x = 1 + 1\n";

    // Install 8 mixed Python + Wasm processors into both 1-worker and 4-worker runtimes.
    for i in 1u64..=8 {
        let pos = WorldPos {
            x: i.cast_signed() * 4,
            y: 0,
            z: 0,
        };
        let inst = if i % 2 == 0 {
            wasm_instance(i, pos, ComputeChip::SiliconControl, BENCHMARK_WAT)
        } else if i == 1 {
            python_instance(i, pos, ComputeChip::SiliconControl, py_idle)
        } else {
            python_instance(i, pos, ComputeChip::SiliconControl, py_active)
        };
        rt1.validate_and_upsert(&validator, inst.clone())
            .expect("rt1 upsert");
        rt4.validate_and_upsert(&validator, inst)
            .expect("rt4 upsert");
        if i != 8 {
            // Keep processor 8 stopped so we also verify stopped processors consume 0 budget.
            rt1.start(ProcessorId(i)).expect("start rt1");
            rt4.start(ProcessorId(i)).expect("start rt4");
        }
    }

    rt1.set_life_support(ProcessorId(3), true)
        .expect("life support");
    rt4.set_life_support(ProcessorId(3), true)
        .expect("life support");

    // Tick 1: run all 7 active processors with plenty of budget so Active vs Idle classifies.
    let mut ctxs1 = FxHashMap::default();
    let mut ctxs4 = FxHashMap::default();
    for i in 1u64..=7 {
        let c = ScriptTickContext {
            world_seed: 9999,
            tick: 10,
            ..ScriptTickContext::default()
        };
        ctxs1.insert(ProcessorId(i), c.clone());
        ctxs4.insert(ProcessorId(i), c);
    }

    let b1 = rt1.allocated_budgets(GlobalScriptBudget::default());
    let b4 = rt4.allocated_budgets(GlobalScriptBudget::default());
    assert_eq!(b1, b4);
    assert_eq!(b1[&ProcessorId(8)].granted_fuel_per_tick, 0);

    let out1 = rt1.tick(&b1, ctxs1);
    let out4 = rt4.tick(&b4, ctxs4);
    assert_eq!(
        out1, out4,
        "1-worker and 4-worker script pools must yield bit-for-bit identical deterministic results"
    );
    assert_eq!(out1.len(), 7);

    // Check priority classification at tick 20:
    // Processor 3 -> LifeSupport, Processor 5 -> Active (emitted display.print), Processor 1 -> Idle.
    assert_eq!(
        rt4.priority_of(ProcessorId(3), 20),
        Some(ScriptPriority::LifeSupport)
    );
    assert_eq!(
        rt4.priority_of(ProcessorId(5), 20),
        Some(ScriptPriority::Active)
    );
    assert_eq!(
        rt4.priority_of(ProcessorId(1), 20),
        Some(ScriptPriority::Idle)
    );

    // Under tight ceiling + brownout on processor 5: LifeSupport keeps 10_000, brownout Active
    // starts at 5_000, Idle gets trimmed to 0!
    let mut envs = FxHashMap::default();
    envs.insert(
        ProcessorId(5),
        ProcessorEnvironmentState {
            power_satisfaction: 0.25, // < 0.5 -> 50% derating (5_000)
            temperature_k: 293.15,
            player_within_128_chunks: true,
        },
    );
    let tight = rt4.allocated_budgets_for_tick(
        20,
        GlobalScriptBudget {
            fuel_ceiling_per_tick: 15_000,
        },
        &envs,
    );
    assert_eq!(tight[&ProcessorId(3)].granted_fuel_per_tick, 10_000);
    assert!(!tight[&ProcessorId(3)].throttled);
    assert_eq!(tight[&ProcessorId(1)].granted_fuel_per_tick, 0);
    assert!(tight[&ProcessorId(1)].throttled);
    assert_eq!(tight[&ProcessorId(8)].granted_fuel_per_tick, 0);
    assert!(tight.values().map(|b| b.granted_fuel_per_tick).sum::<u64>() <= 15_000);
}
