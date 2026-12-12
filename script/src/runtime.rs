use std::cell::RefCell;
use std::collections::VecDeque;
use std::convert::Infallible;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use bitcode::{Decode, Encode};
use rustc_hash::FxHashMap;
use rustpython_ast::{Ranged, fold::Fold};
use rustpython_compiler::codegen::compile::compile_top as compile_python_ast;
use rustpython_compiler::{
    CodeObject as PythonCodeObject, CompileOpts as PythonCompileOpts, LinearLocator,
    Mode as PythonCompileMode,
};
use rustpython_parser::Mode as PythonParseMode;
use rustpython_parser::{ast as pyast, parse as parse_python_module, source_code::SourceRange};
use rustpython_vm::builtins::PyBaseExceptionRef;
use rustpython_vm::protocol::{PyIter, PyIterReturn};
use rustpython_vm::scope::Scope as PythonScope;
use rustpython_vm::{
    Interpreter as PythonInterpreter, PyObjectRef, TryFromObject, VirtualMachine as PythonVm,
};
use wasmtime::component::{Component, HasSelf, Linker};
use wasmtime::{Engine, Store};

use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::script::ScriptLanguage;
use cosmos_core::signal::{SignalChannel, SignalStrength};
use cosmos_core::voxel::MaterialId;
use cosmos_physics::KeplerOrbit;

use crate::api::CellOffset;
use crate::quota::{
    ComputeChip, GlobalScriptBudget, ScriptQuota, ScriptRuntimeBudget, allocate_budget,
};
use crate::script::{ScriptModule, ScriptSource};
use crate::validate::ScriptValidator;

mod processor_component {
    wasmtime::component::bindgen!({
        path: "wit",
        world: "processor",
        imports: { default: trappable },
    });
}

pub const SCRIPT_SENSOR_RANGE: i16 = 16;
/// A sensor reach beyond this would let a script see outside the chunks the
/// simulation guarantees are loaded. Checked at compile time rather than in a
/// test, so raising the constant fails the build rather than a test run.
const _: () = assert!(SCRIPT_SENSOR_RANGE < 17);
pub const SCRIPT_ACTION_RANGE: i16 = 8;
const PYTHON_BLOCKING_HOST_SOURCE: &str = include_str!("../python/blocking_host.py");

#[derive(Debug, Encode, Decode)]
struct WasmCompiledCacheRecord {
    module_hash: [u8; 32],
    serialized_component: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProcessorId(pub u64);

#[derive(Debug, Clone)]
pub struct ProcessorInstance {
    pub id: ProcessorId,
    pub pos: WorldPos,
    pub chip: ComputeChip,
    pub quota: ScriptQuota,
    pub source: ScriptSource,
    pub module: ScriptModule,
}

impl ProcessorInstance {
    #[must_use]
    pub fn new(
        id: ProcessorId,
        pos: WorldPos,
        chip: ComputeChip,
        source: ScriptSource,
        module: ScriptModule,
    ) -> Self {
        assert_eq!(
            source.processor_pos, pos,
            "script source position must match processor position"
        );
        assert_eq!(
            module.processor_pos, pos,
            "script module position must match processor position"
        );
        assert_eq!(
            source.language, module.language,
            "script source and module language must match"
        );
        match module.language {
            ScriptLanguage::Python => {
                assert!(
                    module.wasm_bytes.is_none(),
                    "python runtime instances must not carry wasm module bytes"
                );
            }
            ScriptLanguage::Wasm => {
                assert!(
                    module.wasm_bytes.is_some(),
                    "wasm runtime instances require wasm module bytes"
                );
            }
        }
        Self {
            id,
            pos,
            chip,
            quota: chip.quota(),
            source,
            module,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ScriptEffect {
    Print(String),
    PlaceVoxel {
        offset: CellOffset,
        material: MaterialId,
    },
    RemoveVoxel {
        offset: CellOffset,
    },
    MoveRobot {
        target: CellOffset,
    },
    TargetCreature {
        id: u64,
    },
    FireWeapon,
    SetMachineRecipe {
        offset: CellOffset,
        recipe_name: String,
    },
    AgricultureHarvest {
        offset: CellOffset,
    },
    AgriculturePlant {
        offset: CellOffset,
        seed_material: MaterialId,
    },
    AgricultureFertilize {
        offset: CellOffset,
    },
    SetMotorSpeed {
        offset: CellOffset,
        rpm: f32,
    },
    SetPistonTarget {
        offset: CellOffset,
        position: f32,
    },
    SetThrusterPower {
        power: f32,
    },
    RadioSend {
        channel: u8,
        data: Vec<u8>,
    },
    RadioConsume {
        channel: u8,
    },
    DiskWrite {
        addr: u64,
        data: Vec<u8>,
    },
    ContainerInsert {
        offset: CellOffset,
        material: MaterialId,
        count: u16,
    },
    ContainerExtract {
        offset: CellOffset,
        material: MaterialId,
        count: u16,
    },
    SorterSetFilter {
        offset: CellOffset,
        material: MaterialId,
    },
    SignalWrite {
        offset: CellOffset,
        value: SignalStrength,
        channel: SignalChannel,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SignalSampleKey {
    pub offset: CellOffset,
    pub channel: SignalChannel,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreatureSensorSample {
    pub id: u64,
    pub species_name: String,
    pub pos: WorldPos,
    pub health_percent: i32,
    pub hostile: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContainerItemSample {
    pub material: MaterialId,
    pub count: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MechanicalSampleKind {
    Piston,
    Motor,
    Hinge,
    Rotator,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MechanicalSample {
    pub kind: MechanicalSampleKind,
    pub current_value: f32,
    pub target_value: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThrusterSample {
    pub current_power: f32,
    pub target_power: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitContextSample {
    pub orbit: KeplerOrbit,
    pub current_radius: f64,
    pub mu: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitTransferSample {
    pub burn1_dv: f64,
    pub burn2_dv: f64,
    pub transfer_time_seconds: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BlockingRequestState {
    RadioRecv { channel: u8 },
    DiskRead { addr: u64, requested_tick: u64 },
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScriptTickContext {
    pub tick: u64,
    pub sensor_distance: i32,
    pub soil_moisture: FxHashMap<CellOffset, f32>,
    pub soil_nutrient: FxHashMap<CellOffset, f32>,
    pub crop_stage: FxHashMap<CellOffset, u8>,
    pub crop_harvestable: FxHashMap<CellOffset, bool>,
    pub container_items: FxHashMap<CellOffset, Vec<ContainerItemSample>>,
    pub container_capacities: FxHashMap<CellOffset, u16>,
    pub belt_speeds: FxHashMap<CellOffset, f32>,
    pub mechanical_samples: FxHashMap<CellOffset, MechanicalSample>,
    pub thruster_sample: Option<ThrusterSample>,
    pub orbit_sample: Option<OrbitContextSample>,
    pub processor_temperature_kelvin: i32,
    pub creature_samples: Vec<CreatureSensorSample>,
    pub sensed_voxels: FxHashMap<CellOffset, MaterialId>,
    pub signal_values: FxHashMap<SignalSampleKey, SignalStrength>,
    pub machine_status_codes: FxHashMap<CellOffset, i32>,
    pub machine_recipe_names: FxHashMap<CellOffset, String>,
    pub machine_progress_milli: FxHashMap<CellOffset, u16>,
    pub power_supply_milliwatts: FxHashMap<CellOffset, i32>,
    pub power_demand_milliwatts: FxHashMap<CellOffset, i32>,
    pub power_satisfaction_milli: FxHashMap<CellOffset, u16>,
    pub radio_messages: FxHashMap<u8, VecDeque<Vec<u8>>>,
    pub disk_pages: FxHashMap<u64, Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScriptTickOutput {
    pub processor: ProcessorId,
    pub pos: WorldPos,
    pub effects: Vec<ScriptEffect>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptTrap {
    pub processor: ProcessorId,
    pub pos: WorldPos,
    pub error: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ScriptTickResult {
    Output(ScriptTickOutput),
    Pending(ScriptTickOutput),
    Trap(ScriptTrap),
}

#[derive(Debug, Clone, Default)]
struct HostBridgeState {
    processor_id: Option<ProcessorId>,
    processor_pos: Option<WorldPos>,
    tick: u64,
    sensor_distance: i32,
    soil_moisture: FxHashMap<CellOffset, f32>,
    soil_nutrient: FxHashMap<CellOffset, f32>,
    crop_stage: FxHashMap<CellOffset, u8>,
    crop_harvestable: FxHashMap<CellOffset, bool>,
    container_items: FxHashMap<CellOffset, Vec<ContainerItemSample>>,
    container_capacities: FxHashMap<CellOffset, u16>,
    belt_speeds: FxHashMap<CellOffset, f32>,
    mechanical_samples: FxHashMap<CellOffset, MechanicalSample>,
    thruster_sample: Option<ThrusterSample>,
    orbit_sample: Option<OrbitContextSample>,
    processor_temperature_kelvin: i32,
    creature_samples: Vec<CreatureSensorSample>,
    sensed_voxels: FxHashMap<CellOffset, MaterialId>,
    signal_values: FxHashMap<SignalSampleKey, SignalStrength>,
    machine_status_codes: FxHashMap<CellOffset, i32>,
    machine_recipe_names: FxHashMap<CellOffset, String>,
    machine_progress_milli: FxHashMap<CellOffset, u16>,
    power_supply_milliwatts: FxHashMap<CellOffset, i32>,
    power_demand_milliwatts: FxHashMap<CellOffset, i32>,
    power_satisfaction_milli: FxHashMap<CellOffset, u16>,
    radio_messages: FxHashMap<u8, VecDeque<Vec<u8>>>,
    disk_pages: FxHashMap<u64, Vec<u8>>,
    next_request_id: u64,
    blocking_requests: FxHashMap<u64, BlockingRequestState>,
    effects: Vec<ScriptEffect>,
}

impl HostBridgeState {
    #[must_use]
    fn for_instance(instance: &ProcessorInstance) -> Self {
        Self {
            processor_id: Some(instance.id),
            processor_pos: Some(instance.pos),
            tick: 0,
            sensor_distance: -1,
            soil_moisture: FxHashMap::default(),
            soil_nutrient: FxHashMap::default(),
            crop_stage: FxHashMap::default(),
            crop_harvestable: FxHashMap::default(),
            container_items: FxHashMap::default(),
            container_capacities: FxHashMap::default(),
            belt_speeds: FxHashMap::default(),
            mechanical_samples: FxHashMap::default(),
            thruster_sample: None,
            orbit_sample: None,
            processor_temperature_kelvin: 293,
            creature_samples: Vec::new(),
            sensed_voxels: FxHashMap::default(),
            signal_values: FxHashMap::default(),
            machine_status_codes: FxHashMap::default(),
            machine_recipe_names: FxHashMap::default(),
            machine_progress_milli: FxHashMap::default(),
            power_supply_milliwatts: FxHashMap::default(),
            power_demand_milliwatts: FxHashMap::default(),
            power_satisfaction_milli: FxHashMap::default(),
            radio_messages: FxHashMap::default(),
            disk_pages: FxHashMap::default(),
            next_request_id: 1,
            blocking_requests: FxHashMap::default(),
            effects: Vec::new(),
        }
    }

    fn prepare_tick(&mut self, context: &ScriptTickContext) {
        self.tick = context.tick;
        self.sensor_distance = context.sensor_distance;
        self.soil_moisture = context.soil_moisture.clone();
        self.soil_nutrient = context.soil_nutrient.clone();
        self.crop_stage = context.crop_stage.clone();
        self.crop_harvestable = context.crop_harvestable.clone();
        self.container_items = context.container_items.clone();
        self.container_capacities = context.container_capacities.clone();
        self.belt_speeds = context.belt_speeds.clone();
        self.mechanical_samples = context.mechanical_samples.clone();
        self.thruster_sample = context.thruster_sample;
        self.orbit_sample = context.orbit_sample;
        self.processor_temperature_kelvin = context.processor_temperature_kelvin;
        self.creature_samples = context.creature_samples.clone();
        self.sensed_voxels = context.sensed_voxels.clone();
        self.signal_values = context.signal_values.clone();
        self.machine_status_codes = context.machine_status_codes.clone();
        self.machine_recipe_names = context.machine_recipe_names.clone();
        self.machine_progress_milli = context.machine_progress_milli.clone();
        self.power_supply_milliwatts = context.power_supply_milliwatts.clone();
        self.power_demand_milliwatts = context.power_demand_milliwatts.clone();
        self.power_satisfaction_milli = context.power_satisfaction_milli.clone();
        self.radio_messages = context.radio_messages.clone();
        self.disk_pages = context.disk_pages.clone();
        self.effects.clear();
    }

    fn take_output(&mut self) -> ScriptTickOutput {
        ScriptTickOutput {
            processor: self.processor_id(),
            pos: self.processor_pos(),
            effects: std::mem::take(&mut self.effects),
        }
    }

    fn processor_id(&self) -> ProcessorId {
        self.processor_id.expect("host bridge missing processor id")
    }

    fn processor_pos(&self) -> WorldPos {
        self.processor_pos
            .expect("host bridge missing processor position")
    }

    fn trap(&self, error: impl Into<String>) -> ScriptTrap {
        ScriptTrap {
            processor: self.processor_id(),
            pos: self.processor_pos(),
            error: error.into(),
        }
    }

    fn system_tick(&self) -> anyhow::Result<i64> {
        i64::try_from(self.tick).map_err(|_| anyhow!("system.tick overflowed i64"))
    }

    fn system_self_id(&self) -> anyhow::Result<i64> {
        i64::try_from(self.processor_id().0).map_err(|_| anyhow!("system.self_id overflowed i64"))
    }

    fn sensor_distance(&self) -> anyhow::Result<i32> {
        Ok(self.sensor_distance)
    }

    fn sensor_voxel(&self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<MaterialId> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "sensor.voxel")?;
        self.sensed_voxels
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("sensor.voxel missing sampled offset {offset:?}"))
    }

    fn sensor_gps(&self) -> anyhow::Result<(i64, i64, i64)> {
        let pos = self.processor_pos();
        Ok((pos.x, pos.y, pos.z))
    }

    fn sensor_temperature(&self) -> anyhow::Result<i32> {
        Ok(self.processor_temperature_kelvin)
    }

    fn agriculture_soil_moisture(&self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<f32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "agri.soil_moisture")?;
        self.soil_moisture
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("agri.soil_moisture missing sampled offset {offset:?}"))
    }

    fn agriculture_soil_nutrient(&self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<f32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "agri.soil_nutrient")?;
        self.soil_nutrient
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("agri.soil_nutrient missing sampled offset {offset:?}"))
    }

    fn agriculture_crop_stage(&self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<i32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "agri.crop_stage")?;
        self.crop_stage
            .get(&offset)
            .copied()
            .map(i32::from)
            .ok_or_else(|| anyhow!("agri.crop_stage missing sampled offset {offset:?}"))
    }

    fn agriculture_crop_harvestable(&self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<bool> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "agri.crop_harvestable")?;
        self.crop_harvestable
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("agri.crop_harvestable missing sampled offset {offset:?}"))
    }

    fn agriculture_harvest(&mut self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "agri.harvest")?;
        let Some(harvestable) = self.crop_harvestable.get(&offset).copied() else {
            bail!("agri.harvest missing sampled offset {offset:?}");
        };
        if !harvestable {
            bail!("agri.harvest target {offset:?} is not harvestable");
        }
        self.effects
            .push(ScriptEffect::AgricultureHarvest { offset });
        Ok(())
    }

    fn agriculture_plant(
        &mut self,
        dx: i32,
        dy: i32,
        dz: i32,
        seed_material: i32,
    ) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "agri.plant")?;
        let seed_material = validated_material_id(seed_material, "agri.plant")?;
        if !self.soil_nutrient.contains_key(&offset) && !self.soil_moisture.contains_key(&offset) {
            bail!("agri.plant target {offset:?} is missing sampled soil");
        }
        if self.crop_stage.contains_key(&offset) || self.crop_harvestable.contains_key(&offset) {
            bail!("agri.plant target {offset:?} already contains a crop");
        }
        self.effects.push(ScriptEffect::AgriculturePlant {
            offset,
            seed_material,
        });
        Ok(())
    }

    fn agriculture_fertilize(&mut self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "agri.fertilize")?;
        if !self.soil_nutrient.contains_key(&offset) && !self.soil_moisture.contains_key(&offset) {
            bail!("agri.fertilize target {offset:?} is missing sampled soil");
        }
        self.effects
            .push(ScriptEffect::AgricultureFertilize { offset });
        Ok(())
    }

    fn motor_set_speed(&mut self, dx: i32, dy: i32, dz: i32, rpm: f32) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "motor.set_speed")?;
        let Some(sample) = self.mechanical_samples.get(&offset).copied() else {
            bail!("motor.set_speed missing sampled offset {offset:?}");
        };
        if sample.kind != MechanicalSampleKind::Motor {
            bail!("motor.set_speed target {offset:?} is not a motor");
        }
        self.effects
            .push(ScriptEffect::SetMotorSpeed { offset, rpm });
        Ok(())
    }

    fn piston_set_target(
        &mut self,
        dx: i32,
        dy: i32,
        dz: i32,
        position: f32,
    ) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "piston.set_target")?;
        let Some(sample) = self.mechanical_samples.get(&offset).copied() else {
            bail!("piston.set_target missing sampled offset {offset:?}");
        };
        if sample.kind != MechanicalSampleKind::Piston {
            bail!("piston.set_target target {offset:?} is not a piston");
        }
        self.effects
            .push(ScriptEffect::SetPistonTarget { offset, position });
        Ok(())
    }

    fn thruster_set_power(&mut self, power: f32) -> anyhow::Result<()> {
        let Some(_) = self.thruster_sample else {
            bail!("thruster.set_power requires sampled thruster state");
        };
        if !(0.0..=1.0).contains(&power) {
            bail!("thruster.set_power value {power} is outside supported range [0.0, 1.0]");
        }
        self.effects.push(ScriptEffect::SetThrusterPower { power });
        Ok(())
    }

    fn orbit_current(&self) -> anyhow::Result<OrbitContextSample> {
        self.orbit_sample
            .ok_or_else(|| anyhow!("orbit.current requires sampled orbit state"))
    }

    fn orbit_hohmann(&self, target_alt: f64) -> anyhow::Result<OrbitTransferSample> {
        let sample = self
            .orbit_sample
            .ok_or_else(|| anyhow!("orbit.hohmann requires sampled orbit state"))?;
        let transfer = sample.orbit.hohmann_to_radius(sample.mu, target_alt);
        Ok(OrbitTransferSample {
            burn1_dv: transfer.burn1_dv,
            burn2_dv: transfer.burn2_dv,
            transfer_time_seconds: transfer.transfer_time_seconds,
        })
    }

    fn orbit_circularize(&self) -> anyhow::Result<f64> {
        let sample = self
            .orbit_sample
            .ok_or_else(|| anyhow!("orbit.circularize requires sampled orbit state"))?;
        Ok(sample
            .orbit
            .circularize_delta_v(sample.mu, sample.current_radius))
    }

    fn radio_send(&mut self, channel: u8, data: Vec<u8>) {
        self.effects.push(ScriptEffect::RadioSend { channel, data });
    }

    fn radio_recv_now(&mut self, channel: u8) -> anyhow::Result<Vec<u8>> {
        let queue = self
            .radio_messages
            .get_mut(&channel)
            .ok_or_else(|| anyhow!("radio.recv channel {channel} has no queued messages"))?;
        let data = queue
            .pop_front()
            .ok_or_else(|| anyhow!("radio.recv channel {channel} has no queued messages"))?;
        self.effects.push(ScriptEffect::RadioConsume { channel });
        Ok(data)
    }

    fn disk_read_now(&self, addr: u64) -> Vec<u8> {
        self.disk_pages.get(&addr).cloned().unwrap_or_default()
    }

    fn disk_write(&mut self, addr: u64, data: Vec<u8>) {
        self.disk_pages.insert(addr, data.clone());
        self.effects.push(ScriptEffect::DiskWrite { addr, data });
    }

    fn begin_radio_recv(&mut self, channel: u8) -> u64 {
        let request_id = self.next_request_id;
        self.next_request_id = self
            .next_request_id
            .checked_add(1)
            .expect("blocking request id overflowed");
        let replaced = self
            .blocking_requests
            .insert(request_id, BlockingRequestState::RadioRecv { channel });
        assert!(
            replaced.is_none(),
            "blocking request id must not be reused while active"
        );
        request_id
    }

    fn begin_disk_read(&mut self, addr: u64) -> u64 {
        let request_id = self.next_request_id;
        self.next_request_id = self
            .next_request_id
            .checked_add(1)
            .expect("blocking request id overflowed");
        let replaced = self.blocking_requests.insert(
            request_id,
            BlockingRequestState::DiskRead {
                addr,
                requested_tick: self.tick,
            },
        );
        assert!(
            replaced.is_none(),
            "blocking request id must not be reused while active"
        );
        request_id
    }

    fn poll_blocking_request(&mut self, request_id: u64) -> anyhow::Result<Option<Vec<u8>>> {
        let request = self
            .blocking_requests
            .get(&request_id)
            .cloned()
            .ok_or_else(|| anyhow!("blocking request {request_id} is missing"))?;
        match request {
            BlockingRequestState::RadioRecv { channel } => {
                let Some(queue) = self.radio_messages.get_mut(&channel) else {
                    return Ok(None);
                };
                let Some(data) = queue.pop_front() else {
                    return Ok(None);
                };
                let removed = self.blocking_requests.remove(&request_id);
                assert!(
                    removed.is_some(),
                    "blocking radio request must exist when resolved"
                );
                self.effects.push(ScriptEffect::RadioConsume { channel });
                Ok(Some(data))
            }
            BlockingRequestState::DiskRead {
                addr,
                requested_tick,
            } => {
                if self.tick == requested_tick {
                    return Ok(None);
                }
                let removed = self.blocking_requests.remove(&request_id);
                assert!(
                    removed.is_some(),
                    "blocking disk request must exist when resolved"
                );
                Ok(Some(self.disk_read_now(addr)))
            }
        }
    }

    fn container_list(
        &self,
        dx: i32,
        dy: i32,
        dz: i32,
    ) -> anyhow::Result<Vec<ContainerItemSample>> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "container.list")?;
        self.container_items
            .get(&offset)
            .cloned()
            .ok_or_else(|| anyhow!("container.list missing sampled offset {offset:?}"))
    }

    fn container_insert(
        &mut self,
        dx: i32,
        dy: i32,
        dz: i32,
        material: i32,
        count: i32,
    ) -> anyhow::Result<bool> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "container.insert")?;
        let material = validated_material_id(material, "container.insert")?;
        let count = validated_stack_count(count, "container.insert")?;
        let capacity = self
            .container_capacities
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("container.insert missing sampled offset {offset:?}"))?;
        let items = self
            .container_items
            .get_mut(&offset)
            .ok_or_else(|| anyhow!("container.insert missing sampled offset {offset:?}"))?;
        let occupied = items.iter().map(|item| u32::from(item.count)).sum::<u32>();
        if occupied + u32::from(count) > u32::from(capacity) {
            return Ok(false);
        }
        if let Some(existing) = items.iter_mut().find(|item| item.material == material) {
            existing.count = existing.count.saturating_add(count);
        } else {
            items.push(ContainerItemSample { material, count });
        }
        self.effects.push(ScriptEffect::ContainerInsert {
            offset,
            material,
            count,
        });
        Ok(true)
    }

    fn container_extract(
        &mut self,
        dx: i32,
        dy: i32,
        dz: i32,
        material: i32,
        count: i32,
    ) -> anyhow::Result<i32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "container.extract")?;
        let material = validated_material_id(material, "container.extract")?;
        let count = validated_stack_count(count, "container.extract")?;
        let items = self
            .container_items
            .get_mut(&offset)
            .ok_or_else(|| anyhow!("container.extract missing sampled offset {offset:?}"))?;
        let Some(index) = items.iter().position(|item| item.material == material) else {
            return Ok(0);
        };
        let extracted = items[index].count.min(count);
        items[index].count -= extracted;
        if items[index].count == 0 {
            items.remove(index);
        }
        if extracted > 0 {
            self.effects.push(ScriptEffect::ContainerExtract {
                offset,
                material,
                count: extracted,
            });
        }
        Ok(i32::from(extracted))
    }

    fn belt_speed(&self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<f32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "belt.speed")?;
        self.belt_speeds
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("belt.speed missing sampled offset {offset:?}"))
    }

    fn sorter_set_filter(
        &mut self,
        dx: i32,
        dy: i32,
        dz: i32,
        material: i32,
    ) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "sorter.set_filter")?;
        let material = validated_material_id(material, "sorter.set_filter")?;
        self.effects
            .push(ScriptEffect::SorterSetFilter { offset, material });
        Ok(())
    }

    fn sensor_creature_type(&self, id: i64) -> anyhow::Result<String> {
        let id = u64::try_from(id).map_err(|_| anyhow!("sensor.creature_type id must fit u64"))?;
        self.creature_samples
            .iter()
            .find(|sample| sample.id == id)
            .map(|sample| sample.species_name.clone())
            .ok_or_else(|| anyhow!("sensor.creature_type missing creature id {id}"))
    }

    fn sensor_creature_health(&self, id: i64) -> anyhow::Result<i32> {
        let id =
            u64::try_from(id).map_err(|_| anyhow!("sensor.creature_health id must fit u64"))?;
        self.creature_samples
            .iter()
            .find(|sample| sample.id == id)
            .map(|sample| sample.health_percent)
            .ok_or_else(|| anyhow!("sensor.creature_health missing creature id {id}"))
    }

    fn sensor_creatures(&self, range: i64) -> anyhow::Result<Vec<CreatureSensorSample>> {
        if range < 0 {
            bail!("sensor.creatures range must be non-negative");
        }
        let origin = self.processor_pos();
        let range = i128::from(range);
        let max_distance_sq = range * range;
        let mut samples = self
            .creature_samples
            .iter()
            .filter(|sample| squared_distance(origin, sample.pos) <= max_distance_sq)
            .cloned()
            .collect::<Vec<_>>();
        samples.sort_by_key(|sample| sample.id);
        Ok(samples)
    }

    fn weapon_target_creature(&mut self, id: i64) -> anyhow::Result<()> {
        let id =
            u64::try_from(id).map_err(|_| anyhow!("weapon.target_creature id must fit u64"))?;
        if self.creature_samples.iter().all(|sample| sample.id != id) {
            bail!("weapon.target_creature missing creature id {id}");
        }
        self.effects.push(ScriptEffect::TargetCreature { id });
        Ok(())
    }

    fn weapon_target_nearest_creature(&mut self, range: i64) -> anyhow::Result<()> {
        if range < 0 {
            bail!("weapon.target_nearest_creature range must be non-negative");
        }
        let origin = self.processor_pos();
        let range = i128::from(range);
        let max_distance_sq = range * range;
        let selected = self
            .creature_samples
            .iter()
            .filter(|sample| sample.hostile)
            .filter_map(|sample| {
                let distance_sq = squared_distance(origin, sample.pos);
                (distance_sq <= max_distance_sq).then_some((distance_sq, sample.id))
            })
            .min_by_key(|(distance_sq, id)| (*distance_sq, *id))
            .map(|(_, id)| id);
        if let Some(id) = selected {
            self.effects.push(ScriptEffect::TargetCreature { id });
        }
        Ok(())
    }

    fn weapon_fire(&mut self) {
        self.effects.push(ScriptEffect::FireWeapon);
    }

    fn builder_place(&mut self, dx: i32, dy: i32, dz: i32, material: i32) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "builder.place")?;
        let material = u16::try_from(material)
            .map_err(|_| anyhow!("builder.place material must fit within MaterialId"))?;
        self.effects
            .push(ScriptEffect::PlaceVoxel { offset, material });
        Ok(())
    }

    fn builder_remove(&mut self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "builder.remove")?;
        self.effects.push(ScriptEffect::RemoveVoxel { offset });
        Ok(())
    }

    fn robot_move(&mut self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<()> {
        let target = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "robot.move")?;
        self.effects.push(ScriptEffect::MoveRobot { target });
        Ok(())
    }

    fn signal_read(&self, dx: i32, dy: i32, dz: i32, channel: i32) -> anyhow::Result<i32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "signal.read")?;
        let channel = validated_signal_channel(channel, "signal.read")?;
        Ok(i32::from(
            self.signal_values
                .get(&SignalSampleKey { offset, channel })
                .copied()
                .unwrap_or(0),
        ))
    }

    fn signal_write(
        &mut self,
        dx: i32,
        dy: i32,
        dz: i32,
        value: i32,
        channel: i32,
    ) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "signal.write")?;
        let value = validated_signal_strength(value, "signal.write")?;
        let channel = validated_signal_channel(channel, "signal.write")?;
        self.effects.push(ScriptEffect::SignalWrite {
            offset,
            value,
            channel,
        });
        Ok(())
    }

    fn machine_status(&self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<i32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "machine.status")?;
        self.machine_status_codes
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("machine.status missing sampled offset {offset:?}"))
    }

    fn machine_recipe(&self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<String> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "machine.recipe")?;
        self.machine_recipe_names
            .get(&offset)
            .cloned()
            .ok_or_else(|| anyhow!("machine.recipe missing sampled offset {offset:?}"))
    }

    fn machine_progress(&self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<i32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "machine.progress")?;
        self.machine_progress_milli
            .get(&offset)
            .copied()
            .map(i32::from)
            .ok_or_else(|| anyhow!("machine.progress missing sampled offset {offset:?}"))
    }

    fn machine_set_recipe(
        &mut self,
        dx: i32,
        dy: i32,
        dz: i32,
        recipe_name: String,
    ) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "machine.set_recipe")?;
        self.effects.push(ScriptEffect::SetMachineRecipe {
            offset,
            recipe_name,
        });
        Ok(())
    }

    fn power_supply(&self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<i32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "power.supply")?;
        self.power_supply_milliwatts
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("power.supply missing sampled offset {offset:?}"))
    }

    fn power_demand(&self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<i32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "power.demand")?;
        self.power_demand_milliwatts
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("power.demand missing sampled offset {offset:?}"))
    }

    fn power_satisfaction(&self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<i32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "power.satisfaction")?;
        self.power_satisfaction_milli
            .get(&offset)
            .copied()
            .map(i32::from)
            .ok_or_else(|| anyhow!("power.satisfaction missing sampled offset {offset:?}"))
    }

    fn display_print(&mut self, text: String) {
        self.effects.push(ScriptEffect::Print(text));
    }
}

#[derive(Debug, Default)]
struct WasmStoreData {
    host: HostBridgeState,
}

impl WasmStoreData {
    #[must_use]
    fn for_instance(instance: &ProcessorInstance) -> Self {
        Self {
            host: HostBridgeState::for_instance(instance),
        }
    }
}

impl processor_component::cosmos::processor::system::Host for WasmStoreData {
    fn tick(&mut self) -> wasmtime::Result<u64> {
        u64::try_from(
            self.host
                .system_tick()
                .map_err(|error| wasmtime::Error::msg(error.to_string()))?,
        )
        .map_err(|_| wasmtime::Error::msg("system.tick overflowed u64"))
    }

    fn self_id(&mut self) -> wasmtime::Result<u64> {
        u64::try_from(
            self.host
                .system_self_id()
                .map_err(|error| wasmtime::Error::msg(error.to_string()))?,
        )
        .map_err(|_| wasmtime::Error::msg("system.self-id overflowed u64"))
    }
}

impl processor_component::cosmos::processor::sensor::Host for WasmStoreData {
    fn distance(&mut self) -> wasmtime::Result<i32> {
        self.host
            .sensor_distance()
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn creatures(
        &mut self,
        range: i64,
    ) -> wasmtime::Result<Vec<processor_component::cosmos::processor::sensor::CreatureSample>> {
        self.host
            .sensor_creatures(range)
            .map(|samples| {
                samples
                    .into_iter()
                    .map(
                        |sample| processor_component::cosmos::processor::sensor::CreatureSample {
                            id: sample.id,
                            species_name: sample.species_name,
                            pos: (sample.pos.x, sample.pos.y, sample.pos.z),
                            health: sample.health_percent,
                        },
                    )
                    .collect()
            })
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn creature_type(&mut self, id: u64) -> wasmtime::Result<String> {
        let id = i64::try_from(id)
            .map_err(|_| wasmtime::Error::msg("sensor.creature-type id overflowed i64"))?;
        self.host
            .sensor_creature_type(id)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn creature_health(&mut self, id: u64) -> wasmtime::Result<i32> {
        let id = i64::try_from(id)
            .map_err(|_| wasmtime::Error::msg("sensor.creature-health id overflowed i64"))?;
        self.host
            .sensor_creature_health(id)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn gps(&mut self) -> wasmtime::Result<(i64, i64, i64)> {
        self.host
            .sensor_gps()
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn temperature(&mut self) -> wasmtime::Result<i32> {
        self.host
            .sensor_temperature()
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn voxel(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<u16> {
        self.host
            .sensor_voxel(i32::from(dx), i32::from(dy), i32::from(dz))
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::agriculture::Host for WasmStoreData {
    fn soil_moisture(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<f32> {
        self.host
            .agriculture_soil_moisture(i32::from(dx), i32::from(dy), i32::from(dz))
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn soil_nutrient(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<f32> {
        self.host
            .agriculture_soil_nutrient(i32::from(dx), i32::from(dy), i32::from(dz))
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn crop_stage(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<i32> {
        self.host
            .agriculture_crop_stage(i32::from(dx), i32::from(dy), i32::from(dz))
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn crop_harvestable(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<bool> {
        self.host
            .agriculture_crop_harvestable(i32::from(dx), i32::from(dy), i32::from(dz))
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn harvest(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<()> {
        self.host
            .agriculture_harvest(i32::from(dx), i32::from(dy), i32::from(dz))
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn plant(&mut self, dx: i16, dy: i16, dz: i16, seed: u16) -> wasmtime::Result<()> {
        self.host
            .agriculture_plant(i32::from(dx), i32::from(dy), i32::from(dz), i32::from(seed))
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn fertilize(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<()> {
        self.host
            .agriculture_fertilize(i32::from(dx), i32::from(dy), i32::from(dz))
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::container::Host for WasmStoreData {
    fn list(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
    ) -> wasmtime::Result<Vec<processor_component::cosmos::processor::container::Entry>> {
        self.host
            .container_list(i32::from(dx), i32::from(dy), i32::from(dz))
            .map(|items| {
                items
                    .into_iter()
                    .map(
                        |item| processor_component::cosmos::processor::container::Entry {
                            material: item.material,
                            count: item.count,
                        },
                    )
                    .collect()
            })
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn insert(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        material: u16,
        count: u16,
    ) -> wasmtime::Result<bool> {
        self.host
            .container_insert(
                i32::from(dx),
                i32::from(dy),
                i32::from(dz),
                i32::from(material),
                i32::from(count),
            )
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn extract(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        material: u16,
        count: u16,
    ) -> wasmtime::Result<u16> {
        u16::try_from(
            self.host
                .container_extract(
                    i32::from(dx),
                    i32::from(dy),
                    i32::from(dz),
                    i32::from(material),
                    i32::from(count),
                )
                .map_err(|error| wasmtime::Error::msg(error.to_string()))?,
        )
        .map_err(|_| wasmtime::Error::msg("container.extract returned value outside u16 range"))
    }
}

impl processor_component::cosmos::processor::belt::Host for WasmStoreData {
    fn speed(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<f32> {
        self.host
            .belt_speed(i32::from(dx), i32::from(dy), i32::from(dz))
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::motor::Host for WasmStoreData {
    fn set_speed(&mut self, dx: i16, dy: i16, dz: i16, rpm: f32) -> wasmtime::Result<()> {
        self.host
            .motor_set_speed(i32::from(dx), i32::from(dy), i32::from(dz), rpm)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::piston::Host for WasmStoreData {
    fn set_target(&mut self, dx: i16, dy: i16, dz: i16, position: f32) -> wasmtime::Result<()> {
        self.host
            .piston_set_target(i32::from(dx), i32::from(dy), i32::from(dz), position)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::thruster::Host for WasmStoreData {
    fn set_power(&mut self, power: f32) -> wasmtime::Result<()> {
        self.host
            .thruster_set_power(power)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::orbit::Host for WasmStoreData {
    fn current(
        &mut self,
    ) -> wasmtime::Result<processor_component::cosmos::processor::orbit::State> {
        let sample = self
            .host
            .orbit_current()
            .map_err(|error| wasmtime::Error::msg(error.to_string()))?;
        Ok(processor_component::cosmos::processor::orbit::State {
            semi_major_axis: sample.orbit.semi_major_axis,
            eccentricity: sample.orbit.eccentricity,
            inclination: sample.orbit.inclination,
            longitude_ascending: sample.orbit.longitude_ascending,
            argument_periapsis: sample.orbit.argument_periapsis,
            mean_anomaly_epoch: sample.orbit.mean_anomaly_epoch,
        })
    }

    fn hohmann(
        &mut self,
        target_alt: f64,
    ) -> wasmtime::Result<processor_component::cosmos::processor::orbit::Transfer> {
        let transfer = self
            .host
            .orbit_hohmann(target_alt)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))?;
        Ok(processor_component::cosmos::processor::orbit::Transfer {
            burn1_dv: transfer.burn1_dv,
            burn2_dv: transfer.burn2_dv,
            transfer_time_seconds: transfer.transfer_time_seconds,
        })
    }

    fn circularize(&mut self) -> wasmtime::Result<f64> {
        self.host
            .orbit_circularize()
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::radio::Host for WasmStoreData {
    fn send(&mut self, channel: u8, data: Vec<u8>) -> wasmtime::Result<()> {
        self.host.radio_send(channel, data);
        Ok(())
    }

    fn recv(&mut self, channel: u8) -> wasmtime::Result<Vec<u8>> {
        self.host
            .radio_recv_now(channel)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::disk::Host for WasmStoreData {
    fn read(&mut self, addr: u64) -> wasmtime::Result<Vec<u8>> {
        Ok(self.host.disk_read_now(addr))
    }

    fn write(&mut self, addr: u64, data: Vec<u8>) -> wasmtime::Result<()> {
        self.host.disk_write(addr, data);
        Ok(())
    }
}

impl processor_component::cosmos::processor::sorter::Host for WasmStoreData {
    fn set_filter(&mut self, dx: i16, dy: i16, dz: i16, material: u16) -> wasmtime::Result<()> {
        self.host
            .sorter_set_filter(
                i32::from(dx),
                i32::from(dy),
                i32::from(dz),
                i32::from(material),
            )
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::builder::Host for WasmStoreData {
    fn place(&mut self, dx: i16, dy: i16, dz: i16, material: u16) -> wasmtime::Result<()> {
        self.host
            .builder_place(
                i32::from(dx),
                i32::from(dy),
                i32::from(dz),
                i32::from(material),
            )
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn remove(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<()> {
        self.host
            .builder_remove(i32::from(dx), i32::from(dy), i32::from(dz))
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::robot::Host for WasmStoreData {
    fn move_by(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<()> {
        self.host
            .robot_move(i32::from(dx), i32::from(dy), i32::from(dz))
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::weapon::Host for WasmStoreData {
    fn fire(&mut self) -> wasmtime::Result<()> {
        self.host.weapon_fire();
        Ok(())
    }

    fn target_nearest_creature(&mut self, range: i64) -> wasmtime::Result<()> {
        self.host
            .weapon_target_nearest_creature(range)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn target_creature(&mut self, id: u64) -> wasmtime::Result<()> {
        let id = i64::try_from(id)
            .map_err(|_| wasmtime::Error::msg("weapon.target-creature id overflowed i64"))?;
        self.host
            .weapon_target_creature(id)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::signal::Host for WasmStoreData {
    fn read(&mut self, dx: i16, dy: i16, dz: i16, channel: u8) -> wasmtime::Result<u8> {
        u8::try_from(
            self.host
                .signal_read(
                    i32::from(dx),
                    i32::from(dy),
                    i32::from(dz),
                    i32::from(channel),
                )
                .map_err(|error| wasmtime::Error::msg(error.to_string()))?,
        )
        .map_err(|_| wasmtime::Error::msg("signal.read returned value outside u8 range"))
    }

    fn write(&mut self, dx: i16, dy: i16, dz: i16, value: u8, channel: u8) -> wasmtime::Result<()> {
        self.host
            .signal_write(
                i32::from(dx),
                i32::from(dy),
                i32::from(dz),
                i32::from(value),
                i32::from(channel),
            )
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::machine::Host for WasmStoreData {
    fn status(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<i32> {
        self.host
            .machine_status(i32::from(dx), i32::from(dy), i32::from(dz))
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn recipe(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<String> {
        self.host
            .machine_recipe(i32::from(dx), i32::from(dy), i32::from(dz))
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn progress(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<u16> {
        u16::try_from(
            self.host
                .machine_progress(i32::from(dx), i32::from(dy), i32::from(dz))
                .map_err(|error| wasmtime::Error::msg(error.to_string()))?,
        )
        .map_err(|_| wasmtime::Error::msg("machine.progress returned value outside u16 range"))
    }

    fn set_recipe(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        recipe_name: String,
    ) -> wasmtime::Result<()> {
        self.host
            .machine_set_recipe(i32::from(dx), i32::from(dy), i32::from(dz), recipe_name)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::power::Host for WasmStoreData {
    fn supply(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<i32> {
        self.host
            .power_supply(i32::from(dx), i32::from(dy), i32::from(dz))
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn demand(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<i32> {
        self.host
            .power_demand(i32::from(dx), i32::from(dy), i32::from(dz))
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn satisfaction(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<u16> {
        u16::try_from(
            self.host
                .power_satisfaction(i32::from(dx), i32::from(dy), i32::from(dz))
                .map_err(|error| wasmtime::Error::msg(error.to_string()))?,
        )
        .map_err(|_| wasmtime::Error::msg("power.satisfaction returned value outside u16 range"))
    }
}

impl processor_component::cosmos::processor::display::Host for WasmStoreData {
    fn print(&mut self, text: String) -> wasmtime::Result<()> {
        self.host.display_print(text);
        Ok(())
    }
}

trait RunningProcessor {
    fn instance(&self) -> &ProcessorInstance;
    fn is_active(&self) -> bool;
    fn set_active(&mut self, active: bool);
    fn tick(
        &mut self,
        budget: ScriptRuntimeBudget,
        context: &ScriptTickContext,
    ) -> ScriptTickResult;
    fn serialize_compiled_module(&self) -> anyhow::Result<Option<Vec<u8>>>;
}

struct WasmProcessorRuntime {
    instance: ProcessorInstance,
    component: Component,
    store: Store<WasmStoreData>,
    bindings: processor_component::Processor,
    active: bool,
}

impl RunningProcessor for WasmProcessorRuntime {
    fn instance(&self) -> &ProcessorInstance {
        &self.instance
    }

    fn is_active(&self) -> bool {
        self.active
    }

    fn set_active(&mut self, active: bool) {
        self.active = active;
    }

    fn tick(
        &mut self,
        budget: ScriptRuntimeBudget,
        context: &ScriptTickContext,
    ) -> ScriptTickResult {
        {
            let store_data = self.store.data_mut();
            store_data.host.prepare_tick(context);
        }
        self.store
            .set_fuel(budget.granted_fuel_per_tick)
            .unwrap_or_else(|error| panic!("set processor fuel quota: {error}"));
        match self
            .bindings
            .cosmos_processor_guest()
            .call_tick(&mut self.store)
        {
            Ok(()) => ScriptTickResult::Output(self.store.data_mut().host.take_output()),
            Err(error) => {
                self.active = false;
                ScriptTickResult::Trap(self.store.data().host.trap(format!("{error:#}")))
            }
        }
    }

    fn serialize_compiled_module(&self) -> anyhow::Result<Option<Vec<u8>>> {
        let module_bytes =
            self.instance.module.wasm_bytes.as_deref().ok_or_else(|| {
                anyhow!("wasm processor missing module bytes for cache serialize")
            })?;
        Ok(Some(serialize_wasm_compiled_cache(
            &self.component,
            module_bytes,
        )?))
    }
}

struct PythonProcessorRuntime {
    instance: ProcessorInstance,
    interpreter: PythonInterpreter,
    _scope: PythonScope,
    tick_function: PyObjectRef,
    tick_kind: PythonTickKind,
    pending_generator: Option<PyObjectRef>,
    pending_token: Option<PyObjectRef>,
    host: Rc<RefCell<HostBridgeState>>,
    watchdog: PythonWatchdog,
    active: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PythonTickKind {
    Plain,
    BlockingGenerator,
}

impl RunningProcessor for PythonProcessorRuntime {
    fn instance(&self) -> &ProcessorInstance {
        &self.instance
    }

    fn is_active(&self) -> bool {
        self.active
    }

    fn set_active(&mut self, active: bool) {
        self.active = active;
    }

    fn tick(
        &mut self,
        budget: ScriptRuntimeBudget,
        context: &ScriptTickContext,
    ) -> ScriptTickResult {
        self.host.borrow_mut().prepare_tick(context);
        self.watchdog.arm(python_budget_timeout(budget));
        match self.tick_kind {
            PythonTickKind::Plain => {
                let result = self.interpreter.enter(|vm| self.tick_function.call((), vm));
                self.watchdog.disarm();
                match result {
                    Ok(_) => ScriptTickResult::Output(self.host.borrow_mut().take_output()),
                    Err(error) => {
                        self.active = false;
                        let error = self
                            .interpreter
                            .enter(|vm| format_python_exception(vm, &error));
                        ScriptTickResult::Trap(self.host.borrow().trap(error))
                    }
                }
            }
            PythonTickKind::BlockingGenerator => {
                let tick_function = self.tick_function.clone();
                let pending_token = self
                    .pending_token
                    .clone()
                    .expect("blocking python tick missing pending token");
                let result = self.interpreter.enter(|vm| {
                    resume_or_start_blocking_tick(
                        vm,
                        &tick_function,
                        &mut self.pending_generator,
                        &pending_token,
                    )
                });
                self.watchdog.disarm();
                match result {
                    Ok(PythonTickStep::Completed) => {
                        self.pending_generator = None;
                        ScriptTickResult::Output(self.host.borrow_mut().take_output())
                    }
                    Ok(PythonTickStep::Pending) => {
                        ScriptTickResult::Pending(self.host.borrow_mut().take_output())
                    }
                    Err(error) => {
                        self.active = false;
                        self.pending_generator = None;
                        let error = self
                            .interpreter
                            .enter(|vm| format_python_exception(vm, &error));
                        ScriptTickResult::Trap(self.host.borrow().trap(error))
                    }
                }
            }
        }
    }

    fn serialize_compiled_module(&self) -> anyhow::Result<Option<Vec<u8>>> {
        Ok(None)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PythonTickStep {
    Completed,
    Pending,
}

fn resume_or_start_blocking_tick(
    vm: &PythonVm,
    tick_function: &PyObjectRef,
    pending_generator: &mut Option<PyObjectRef>,
    pending_token: &PyObjectRef,
) -> rustpython_vm::PyResult<PythonTickStep> {
    if pending_generator.is_none() {
        let generator = tick_function.call((), vm)?;
        let iter = PyIter::try_from_object(vm, generator).map_err(|_| {
            vm.new_type_error(
                "tick with blocking host calls must return an iterator-backed generator".to_owned(),
            )
        })?;
        *pending_generator = Some(iter.into());
    }

    let generator = pending_generator
        .clone()
        .expect("blocking python tick must have an active generator");
    let step = PyIter::new(generator).next(vm)?;
    match step {
        PyIterReturn::Return(value) => {
            if value.as_raw() != pending_token.as_raw() {
                return Err(
                    vm.new_runtime_error("blocking tick yielded an unexpected value".to_owned())
                );
            }
            Ok(PythonTickStep::Pending)
        }
        PyIterReturn::StopIteration(_) => Ok(PythonTickStep::Completed),
    }
}

enum PythonWatchdogCommand {
    Arm { generation: u64, timeout: Duration },
    Disarm,
    Shutdown,
}

struct PythonWatchdog {
    tx: Sender<PythonWatchdogCommand>,
    generation: Arc<AtomicU64>,
    next_generation: u64,
    join: Option<JoinHandle<()>>,
}

impl PythonWatchdog {
    fn new(signal_tx: rustpython_vm::signal::UserSignalSender) -> Self {
        let (tx, rx) = mpsc::channel();
        let generation = Arc::new(AtomicU64::new(0));
        let generation_for_thread = Arc::clone(&generation);
        let join = thread::spawn(move || {
            let mut armed: Option<(u64, Duration)> = None;
            loop {
                match armed {
                    Some((generation_id, timeout)) => match rx.recv_timeout(timeout) {
                        Ok(PythonWatchdogCommand::Arm {
                            generation,
                            timeout,
                        }) => {
                            armed = Some((generation, timeout));
                        }
                        Ok(PythonWatchdogCommand::Disarm) => {
                            armed = None;
                        }
                        Ok(PythonWatchdogCommand::Shutdown) => break,
                        Err(RecvTimeoutError::Timeout) => {
                            let stale_guard = Arc::clone(&generation_for_thread);
                            let _ = signal_tx.send(Box::new(move |vm| {
                                if stale_guard.load(Ordering::Acquire) == generation_id {
                                    Err(vm.new_runtime_error(
                                        "python script exceeded per-tick budget".to_owned(),
                                    ))
                                } else {
                                    Ok(())
                                }
                            }));
                            armed = None;
                        }
                        Err(RecvTimeoutError::Disconnected) => break,
                    },
                    None => match rx.recv() {
                        Ok(PythonWatchdogCommand::Arm {
                            generation,
                            timeout,
                        }) => {
                            armed = Some((generation, timeout));
                        }
                        Ok(PythonWatchdogCommand::Disarm) => {
                            generation_for_thread.store(0, Ordering::Release);
                        }
                        Ok(PythonWatchdogCommand::Shutdown) | Err(_) => break,
                    },
                }
            }
        });
        Self {
            tx,
            generation,
            next_generation: 1,
            join: Some(join),
        }
    }

    fn arm(&mut self, timeout: Duration) {
        let generation = self.next_generation;
        self.next_generation = self
            .next_generation
            .checked_add(1)
            .expect("python watchdog generation overflowed");
        self.generation.store(generation, Ordering::Release);
        self.tx
            .send(PythonWatchdogCommand::Arm {
                generation,
                timeout,
            })
            .expect("python watchdog thread exited unexpectedly");
    }

    fn disarm(&self) {
        self.generation.store(0, Ordering::Release);
        self.tx
            .send(PythonWatchdogCommand::Disarm)
            .expect("python watchdog thread exited unexpectedly");
    }
}

impl Drop for PythonWatchdog {
    fn drop(&mut self) {
        let _ = self.tx.send(PythonWatchdogCommand::Shutdown);
        if let Some(join) = self.join.take() {
            join.join()
                .expect("python watchdog thread panicked during shutdown");
        }
    }
}

pub struct ScriptRuntime {
    engine: Engine,
    linker: Linker<WasmStoreData>,
    processors: FxHashMap<ProcessorId, Box<dyn RunningProcessor>>,
}

impl std::fmt::Debug for ScriptRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScriptRuntime")
            .field("processor_count", &self.processors.len())
            .finish()
    }
}

impl ScriptRuntime {
    #[must_use]
    pub fn new(engine: Engine) -> Self {
        let mut linker = Linker::new(&engine);
        processor_component::Processor::add_to_linker::<WasmStoreData, HasSelf<WasmStoreData>>(
            &mut linker,
            |state| state,
        )
        .expect("register WIT processor host interfaces");
        Self {
            engine,
            linker,
            processors: FxHashMap::default(),
        }
    }

    pub fn validate_and_upsert(
        &mut self,
        validator: &ScriptValidator,
        instance: ProcessorInstance,
    ) -> anyhow::Result<()> {
        self.validate_and_upsert_with_cache(validator, instance, None)?;
        Ok(())
    }

    pub fn validate_and_upsert_with_cache(
        &mut self,
        validator: &ScriptValidator,
        instance: ProcessorInstance,
        compiled_cache: Option<&[u8]>,
    ) -> anyhow::Result<Option<Vec<u8>>> {
        match instance.module.language {
            ScriptLanguage::Python => {
                self.upsert_python(instance)?;
                Ok(None)
            }
            ScriptLanguage::Wasm => {
                let module_bytes = instance
                    .module
                    .wasm_bytes
                    .as_deref()
                    .ok_or_else(|| anyhow!("wasm processor missing module bytes"))?;
                let compiled = if let Some(cache) = compiled_cache {
                    match deserialize_wasm_compiled_cache(
                        validator,
                        cache,
                        module_bytes,
                        instance.quota,
                    ) {
                        Ok(component) => component,
                        Err(_) => validator
                            .validate_component(&instance.module, instance.quota)
                            .context("script component validation failed")?,
                    }
                } else {
                    validator
                        .validate_component(&instance.module, instance.quota)
                        .context("script component validation failed")?
                };
                let serialized = serialize_wasm_compiled_cache(&compiled, module_bytes)?;
                self.upsert_wasm_compiled(instance, compiled)?;
                Ok(Some(serialized))
            }
        }
    }

    pub fn upsert(&mut self, instance: ProcessorInstance) {
        match instance.module.language {
            ScriptLanguage::Python => self
                .upsert_python(instance)
                .unwrap_or_else(|error| panic!("compile python runtime for upsert: {error}")),
            ScriptLanguage::Wasm => {
                let wasm_bytes = instance
                    .module
                    .wasm_bytes
                    .as_deref()
                    .unwrap_or_else(|| panic!("wasm processor missing module bytes"));
                let component = Component::from_binary(&self.engine, wasm_bytes)
                    .unwrap_or_else(|error| panic!("compile script component for upsert: {error}"));
                self.upsert_wasm_compiled(instance, component)
                    .unwrap_or_else(|error| panic!("instantiate wasm processor runtime: {error}"));
            }
        }
    }

    fn upsert_python(&mut self, instance: ProcessorInstance) -> anyhow::Result<()> {
        let active = self
            .processors
            .remove(&instance.id)
            .map(|processor| processor.is_active())
            .unwrap_or(false);
        let mut processor = Box::new(build_python_processor(instance)?);
        processor.set_active(active);
        self.processors.insert(processor.instance().id, processor);
        Ok(())
    }

    fn upsert_wasm_compiled(
        &mut self,
        instance: ProcessorInstance,
        component: Component,
    ) -> anyhow::Result<()> {
        let active = self
            .processors
            .remove(&instance.id)
            .map(|processor| processor.is_active())
            .unwrap_or(false);
        let mut processor = Box::new(instantiate_wasm_processor(
            &self.engine,
            &self.linker,
            instance,
            component,
        )?);
        processor.set_active(active);
        self.processors.insert(processor.instance().id, processor);
        Ok(())
    }

    #[must_use]
    pub fn get(&self, id: ProcessorId) -> Option<&ProcessorInstance> {
        self.processors
            .get(&id)
            .map(|processor| processor.instance())
    }

    #[must_use]
    pub fn get_by_pos(&self, pos: WorldPos) -> Option<&ProcessorInstance> {
        self.processors
            .values()
            .find(|processor| processor.instance().pos == pos)
            .map(|processor| processor.instance())
    }

    #[must_use]
    pub fn is_running(&self, id: ProcessorId) -> bool {
        self.processors
            .get(&id)
            .map(|processor| processor.is_active())
            .unwrap_or(false)
    }

    pub fn start(&mut self, id: ProcessorId) -> anyhow::Result<()> {
        let processor = self
            .processors
            .get_mut(&id)
            .ok_or_else(|| anyhow!("missing processor {id:?}"))?;
        processor.set_active(true);
        Ok(())
    }

    pub fn stop(&mut self, id: ProcessorId) -> anyhow::Result<()> {
        let processor = self
            .processors
            .get_mut(&id)
            .ok_or_else(|| anyhow!("missing processor {id:?}"))?;
        processor.set_active(false);
        Ok(())
    }

    #[must_use]
    pub fn allocated_budgets(
        &self,
        global: GlobalScriptBudget,
    ) -> FxHashMap<ProcessorId, ScriptRuntimeBudget> {
        let ids = self.processors.keys().copied().collect::<Vec<_>>();
        let budgets = allocate_budget(
            self.processors
                .values()
                .map(|processor| processor.instance().quota),
            global,
        );
        ids.into_iter().zip(budgets).collect()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&ProcessorId, &ProcessorInstance)> {
        self.processors
            .iter()
            .map(|(id, processor)| (id, processor.instance()))
    }

    pub fn active_processors(&self) -> impl Iterator<Item = (&ProcessorId, &ProcessorInstance)> {
        self.processors
            .iter()
            .filter(|(_, processor)| processor.is_active())
            .map(|(id, processor)| (id, processor.instance()))
    }

    pub fn tick(
        &mut self,
        budgets: &FxHashMap<ProcessorId, ScriptRuntimeBudget>,
        contexts: FxHashMap<ProcessorId, ScriptTickContext>,
    ) -> Vec<ScriptTickResult> {
        let mut results = Vec::new();
        for (id, processor) in &mut self.processors {
            if !processor.is_active() {
                continue;
            }
            let budget = budgets
                .get(id)
                .unwrap_or_else(|| panic!("missing script budget for active processor {id:?}"));
            let context = contexts
                .get(id)
                .unwrap_or_else(|| panic!("missing tick context for active processor {id:?}"));
            results.push(processor.tick(*budget, context));
        }
        results
    }

    pub fn remove(&mut self, id: ProcessorId) -> Option<ProcessorInstance> {
        self.processors
            .remove(&id)
            .map(|processor| processor.instance().clone())
    }

    pub fn serialize_compiled_module(&self, id: ProcessorId) -> anyhow::Result<Option<Vec<u8>>> {
        let processor = self
            .processors
            .get(&id)
            .ok_or_else(|| anyhow!("missing processor {id:?}"))?;
        processor.serialize_compiled_module()
    }
}

fn instantiate_wasm_processor(
    engine: &Engine,
    linker: &Linker<WasmStoreData>,
    instance: ProcessorInstance,
    component: Component,
) -> anyhow::Result<WasmProcessorRuntime> {
    let mut store = Store::new(engine, WasmStoreData::for_instance(&instance));
    let bindings = processor_component::Processor::instantiate(&mut store, &component, linker)
        .map_err(|error| anyhow!("instantiate processor component: {error}"))?;
    Ok(WasmProcessorRuntime {
        instance,
        component,
        store,
        bindings,
        active: false,
    })
}

#[derive(Debug)]
struct PythonSourceTransform {
    module: pyast::Mod<SourceRange>,
    tick_kind: PythonTickKind,
}

#[derive(Debug, Default)]
struct BlockingTickTransformer {
    in_tick: bool,
    saw_blocking_call: bool,
}

impl Fold<rustpython_parser::text_size::TextRange> for BlockingTickTransformer {
    type Error = Infallible;
    type TargetU = rustpython_parser::text_size::TextRange;
    type UserContext = ();

    fn will_map_user(
        &mut self,
        _user: &rustpython_parser::text_size::TextRange,
    ) -> Self::UserContext {
    }

    fn map_user(
        &mut self,
        user: rustpython_parser::text_size::TextRange,
        _context: Self::UserContext,
    ) -> Result<Self::TargetU, Self::Error> {
        Ok(user)
    }

    fn fold_stmt_function_def(
        &mut self,
        node: pyast::StmtFunctionDef<Self::TargetU>,
    ) -> Result<pyast::StmtFunctionDef<Self::TargetU>, Self::Error> {
        let previous = self.in_tick;
        if !self.in_tick && node.name.as_str() == "tick" {
            self.in_tick = true;
        }
        let folded = pyast::fold::fold_stmt_function_def(self, node)?;
        self.in_tick = previous;
        Ok(folded)
    }

    fn fold_expr(
        &mut self,
        node: pyast::Expr<Self::TargetU>,
    ) -> Result<pyast::Expr<Self::TargetU>, Self::Error> {
        let folded = pyast::fold::fold_expr(self, node)?;
        if self.in_tick && matches_blocking_python_call(&folded) {
            self.saw_blocking_call = true;
            let range = folded.range();
            return Ok(pyast::ExprYieldFrom {
                value: Box::new(folded),
                range,
            }
            .into());
        }
        Ok(folded)
    }
}

fn matches_blocking_python_call(expr: &pyast::Expr) -> bool {
    let pyast::Expr::Call(call) = expr else {
        return false;
    };
    let pyast::Expr::Attribute(attribute) = call.func.as_ref() else {
        return false;
    };
    let pyast::Expr::Name(name) = attribute.value.as_ref() else {
        return false;
    };
    matches!(
        (name.id.as_str(), attribute.attr.as_str()),
        ("radio", "recv") | ("disk", "read")
    )
}

fn transform_blocking_python_tick(
    source: &str,
    source_path: &str,
) -> anyhow::Result<PythonSourceTransform> {
    let module = parse_python_module(source, PythonParseMode::Module, source_path)
        .map_err(|error| anyhow!("parse python source for blocking transform: {error}"))?;
    let mut transformer = BlockingTickTransformer::default();
    let module = transformer
        .fold_mod(module)
        .unwrap_or_else(|never| match never {});
    let mut locator = LinearLocator::new(source);
    let module = locator
        .fold_mod(module)
        .unwrap_or_else(|never| match never {});
    Ok(PythonSourceTransform {
        module,
        tick_kind: if transformer.saw_blocking_call {
            PythonTickKind::BlockingGenerator
        } else {
            PythonTickKind::Plain
        },
    })
}

fn compile_python_source(
    transformed: &PythonSourceTransform,
    source_path: &str,
) -> anyhow::Result<PythonCodeObject> {
    compile_python_ast(
        &transformed.module,
        source_path.to_owned(),
        PythonCompileMode::Exec,
        PythonCompileOpts::default(),
    )
    .map_err(|error| anyhow!("compile transformed python source: {error}"))
}

fn build_python_processor(instance: ProcessorInstance) -> anyhow::Result<PythonProcessorRuntime> {
    if instance.source.language != ScriptLanguage::Python {
        bail!("python processor builder received non-python source");
    }
    let source = std::str::from_utf8(&instance.source.source_code)
        .context("python source must be valid UTF-8")?;
    if instance.source.source_code.len() > instance.quota.max_memory_bytes {
        bail!("python source exceeds max configured size");
    }

    let (signal_tx, signal_rx) = rustpython_vm::signal::user_signal_channel();
    let mut settings = rustpython_vm::Settings::default();
    settings.install_signal_handlers = false;
    let interpreter = PythonInterpreter::with_init(settings, |vm| {
        vm.set_user_signal_channel(signal_rx);
    });
    let host = Rc::new(RefCell::new(HostBridgeState::for_instance(&instance)));
    let source_path = format!("<processor:{}>", instance.id.0);
    let transformed = transform_blocking_python_tick(source, &source_path)?;
    let code = compile_python_source(&transformed, &source_path)?;
    let scope_and_tick = interpreter.enter(|vm| {
        let scope = vm.new_scope_with_builtins();
        let host_api = install_python_host_api(vm, &scope, Rc::clone(&host))?;
        vm.run_code_obj(vm.ctx.new_code(code), scope.clone())?;
        let tick_function = scope.globals.get_item_opt("tick", vm)?.ok_or_else(|| {
            vm.new_name_error(
                "script must define tick()".to_owned(),
                vm.ctx.new_str("tick"),
            )
        })?;
        if !tick_function.is_callable() {
            return Err(vm.new_type_error("tick must be callable".to_owned()));
        }
        Ok::<_, PyBaseExceptionRef>((scope, tick_function, host_api, transformed.tick_kind))
    });
    let (scope, tick_function, host_api, tick_kind) = scope_and_tick
        .map_err(|error| anyhow!(format_python_exception_inner(&interpreter, &error)))?;

    Ok(PythonProcessorRuntime {
        instance,
        interpreter,
        _scope: scope,
        tick_function,
        tick_kind,
        pending_generator: None,
        pending_token: host_api.pending_token,
        host,
        watchdog: PythonWatchdog::new(signal_tx),
        active: false,
    })
}

fn wasm_component_hash(module_bytes: &[u8]) -> [u8; 32] {
    *blake3::hash(module_bytes).as_bytes()
}

fn serialize_wasm_compiled_cache(
    component: &Component,
    module_bytes: &[u8],
) -> anyhow::Result<Vec<u8>> {
    let serialized_component = component
        .serialize()
        .map_err(|error| anyhow!("serialize compiled wasm component: {error}"))?;
    Ok(bitcode::encode(&WasmCompiledCacheRecord {
        module_hash: wasm_component_hash(module_bytes),
        serialized_component,
    }))
}

fn deserialize_wasm_compiled_cache(
    validator: &ScriptValidator,
    cache_bytes: &[u8],
    module_bytes: &[u8],
    quota: ScriptQuota,
) -> anyhow::Result<Component> {
    let cache = bitcode::decode::<WasmCompiledCacheRecord>(cache_bytes)
        .map_err(|error| anyhow!("decode wasm compiled cache record: {error}"))?;
    if cache.module_hash != wasm_component_hash(module_bytes) {
        bail!("compiled cache module hash mismatch");
    }
    validator.deserialize_cached_component(&cache.serialized_component, quota)
}

struct PythonHostApiInstall {
    pending_token: Option<PyObjectRef>,
}

fn install_python_host_api(
    vm: &PythonVm,
    scope: &PythonScope,
    host: Rc<RefCell<HostBridgeState>>,
) -> rustpython_vm::PyResult<PythonHostApiInstall> {
    install_python_module(
        vm,
        scope,
        "__cosmos_host",
        [
            (
                "begin_radio_recv",
                vm.new_function("begin_radio_recv", {
                    let host = Rc::clone(&host);
                    move |channel: u8| -> u64 { host.borrow_mut().begin_radio_recv(channel) }
                })
                .into(),
            ),
            (
                "poll_radio_recv",
                vm.new_function("poll_radio_recv", {
                    let host = Rc::clone(&host);
                    move |request_id: u64,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<(bool, PyObjectRef)> {
                        let data = host
                            .borrow_mut()
                            .poll_blocking_request(request_id)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))?;
                        match data {
                            Some(bytes) => Ok((true, vm.ctx.new_bytes(bytes).into())),
                            None => Ok((false, vm.ctx.none())),
                        }
                    }
                })
                .into(),
            ),
            (
                "begin_disk_read",
                vm.new_function("begin_disk_read", {
                    let host = Rc::clone(&host);
                    move |addr: u64| -> u64 { host.borrow_mut().begin_disk_read(addr) }
                })
                .into(),
            ),
            (
                "poll_disk_read",
                vm.new_function("poll_disk_read", {
                    let host = Rc::clone(&host);
                    move |request_id: u64,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<(bool, PyObjectRef)> {
                        let data = host
                            .borrow_mut()
                            .poll_blocking_request(request_id)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))?;
                        match data {
                            Some(bytes) => Ok((true, vm.ctx.new_bytes(bytes).into())),
                            None => Ok((false, vm.ctx.none())),
                        }
                    }
                })
                .into(),
            ),
        ],
    )?;
    install_python_module(
        vm,
        scope,
        "system",
        [
            (
                "tick",
                vm.new_function("tick", {
                    let host = Rc::clone(&host);
                    move |vm: &PythonVm| -> rustpython_vm::PyResult<i64> {
                        host.borrow()
                            .system_tick()
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "self_id",
                vm.new_function("self_id", {
                    let host = Rc::clone(&host);
                    move |vm: &PythonVm| -> rustpython_vm::PyResult<i64> {
                        host.borrow()
                            .system_self_id()
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
        ],
    )?;
    install_python_module(
        vm,
        scope,
        "sensor",
        [
            (
                "distance",
                vm.new_function("distance", {
                    let host = Rc::clone(&host);
                    move |vm: &PythonVm| -> rustpython_vm::PyResult<i32> {
                        host.borrow()
                            .sensor_distance()
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "creatures",
                vm.new_function("creatures", {
                    let host = Rc::clone(&host);
                    move |range: i64, vm: &PythonVm| -> rustpython_vm::PyResult<PyObjectRef> {
                        let creature_objects = host
                            .borrow()
                            .sensor_creatures(range)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))?
                            .into_iter()
                            .map(|sample| python_creature_sample(vm, &sample))
                            .collect::<rustpython_vm::PyResult<Vec<_>>>()?;
                        Ok(vm.ctx.new_list(creature_objects).into())
                    }
                })
                .into(),
            ),
            (
                "creature_type",
                vm.new_function("creature_type", {
                    let host = Rc::clone(&host);
                    move |id: i64, vm: &PythonVm| -> rustpython_vm::PyResult<String> {
                        host.borrow()
                            .sensor_creature_type(id)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "creature_health",
                vm.new_function("creature_health", {
                    let host = Rc::clone(&host);
                    move |id: i64, vm: &PythonVm| -> rustpython_vm::PyResult<i32> {
                        host.borrow()
                            .sensor_creature_health(id)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "gps",
                vm.new_function("gps", {
                    let host = Rc::clone(&host);
                    move |vm: &PythonVm| -> rustpython_vm::PyResult<(i64, i64, i64)> {
                        host.borrow()
                            .sensor_gps()
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "temperature",
                vm.new_function("temperature", {
                    let host = Rc::clone(&host);
                    move |vm: &PythonVm| -> rustpython_vm::PyResult<i32> {
                        host.borrow()
                            .sensor_temperature()
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "voxel",
                vm.new_function("voxel", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<i32> {
                        host.borrow()
                            .sensor_voxel(dx, dy, dz)
                            .map(i32::from)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
        ],
    )?;
    install_python_module(
        vm,
        scope,
        "agri",
        [
            (
                "soil_moisture",
                vm.new_function("soil_moisture", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<f32> {
                        host.borrow()
                            .agriculture_soil_moisture(dx, dy, dz)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "soil_nutrient",
                vm.new_function("soil_nutrient", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<f32> {
                        host.borrow()
                            .agriculture_soil_nutrient(dx, dy, dz)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "crop_stage",
                vm.new_function("crop_stage", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<i32> {
                        host.borrow()
                            .agriculture_crop_stage(dx, dy, dz)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "crop_harvestable",
                vm.new_function("crop_harvestable", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<bool> {
                        host.borrow()
                            .agriculture_crop_harvestable(dx, dy, dz)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "harvest",
                vm.new_function("harvest", {
                    let host = Rc::clone(&host);
                    move |dx: i32, dy: i32, dz: i32, vm: &PythonVm| -> rustpython_vm::PyResult<()> {
                        host.borrow_mut()
                            .agriculture_harvest(dx, dy, dz)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "plant",
                vm.new_function("plant", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          seed: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<()> {
                        host.borrow_mut()
                            .agriculture_plant(dx, dy, dz, seed)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "fertilize",
                vm.new_function("fertilize", {
                    let host = Rc::clone(&host);
                    move |dx: i32, dy: i32, dz: i32, vm: &PythonVm| -> rustpython_vm::PyResult<()> {
                        host.borrow_mut()
                            .agriculture_fertilize(dx, dy, dz)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
        ],
    )?;
    install_python_module(
        vm,
        scope,
        "container",
        [
            (
                "list",
                vm.new_function("list", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<PyObjectRef> {
                        let items = host
                            .borrow()
                            .container_list(dx, dy, dz)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))?;
                        let python_items = items
                            .iter()
                            .map(|item| python_container_item_sample(vm, item))
                            .collect::<rustpython_vm::PyResult<Vec<_>>>()?;
                        Ok(vm.ctx.new_list(python_items).into())
                    }
                })
                .into(),
            ),
            (
                "insert",
                vm.new_function("insert", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          material: i32,
                          count: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<bool> {
                        host.borrow_mut()
                            .container_insert(dx, dy, dz, material, count)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "extract",
                vm.new_function("extract", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          material: i32,
                          count: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<i32> {
                        host.borrow_mut()
                            .container_extract(dx, dy, dz, material, count)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
        ],
    )?;
    install_python_module(
        vm,
        scope,
        "belt",
        [(
            "speed",
            vm.new_function("speed", {
                let host = Rc::clone(&host);
                move |dx: i32, dy: i32, dz: i32, vm: &PythonVm| -> rustpython_vm::PyResult<f32> {
                    host.borrow()
                        .belt_speed(dx, dy, dz)
                        .map_err(|error| vm.new_runtime_error(error.to_string()))
                }
            })
            .into(),
        )],
    )?;
    install_python_module(
        vm,
        scope,
        "motor",
        [(
            "set_speed",
            vm.new_function("set_speed", {
                let host = Rc::clone(&host);
                move |dx: i32,
                      dy: i32,
                      dz: i32,
                      rpm: f32,
                      vm: &PythonVm|
                      -> rustpython_vm::PyResult<()> {
                    host.borrow_mut()
                        .motor_set_speed(dx, dy, dz, rpm)
                        .map_err(|error| vm.new_runtime_error(error.to_string()))
                }
            })
            .into(),
        )],
    )?;
    install_python_module(
        vm,
        scope,
        "piston",
        [(
            "set_target",
            vm.new_function("set_target", {
                let host = Rc::clone(&host);
                move |dx: i32,
                      dy: i32,
                      dz: i32,
                      position: f32,
                      vm: &PythonVm|
                      -> rustpython_vm::PyResult<()> {
                    host.borrow_mut()
                        .piston_set_target(dx, dy, dz, position)
                        .map_err(|error| vm.new_runtime_error(error.to_string()))
                }
            })
            .into(),
        )],
    )?;
    install_python_module(
        vm,
        scope,
        "thruster",
        [(
            "set_power",
            vm.new_function("set_power", {
                let host = Rc::clone(&host);
                move |power: f32, vm: &PythonVm| -> rustpython_vm::PyResult<()> {
                    host.borrow_mut()
                        .thruster_set_power(power)
                        .map_err(|error| vm.new_runtime_error(error.to_string()))
                }
            })
            .into(),
        )],
    )?;
    install_python_module(
        vm,
        scope,
        "orbit",
        [
            (
                "current",
                vm.new_function("current", {
                    let host = Rc::clone(&host);
                    move |vm: &PythonVm| -> rustpython_vm::PyResult<PyObjectRef> {
                        let sample = host
                            .borrow()
                            .orbit_current()
                            .map_err(|error| vm.new_runtime_error(error.to_string()))?;
                        python_map(
                            vm,
                            [
                                (
                                    "semi_major_axis",
                                    vm.ctx.new_float(sample.orbit.semi_major_axis).into(),
                                ),
                                (
                                    "eccentricity",
                                    vm.ctx.new_float(sample.orbit.eccentricity).into(),
                                ),
                                (
                                    "inclination",
                                    vm.ctx.new_float(sample.orbit.inclination).into(),
                                ),
                                (
                                    "longitude_ascending",
                                    vm.ctx.new_float(sample.orbit.longitude_ascending).into(),
                                ),
                                (
                                    "argument_periapsis",
                                    vm.ctx.new_float(sample.orbit.argument_periapsis).into(),
                                ),
                                (
                                    "mean_anomaly_epoch",
                                    vm.ctx.new_float(sample.orbit.mean_anomaly_epoch).into(),
                                ),
                            ],
                        )
                    }
                })
                .into(),
            ),
            (
                "hohmann",
                vm.new_function("hohmann", {
                    let host = Rc::clone(&host);
                    move |target_alt: f64, vm: &PythonVm| -> rustpython_vm::PyResult<PyObjectRef> {
                        let transfer = host
                            .borrow()
                            .orbit_hohmann(target_alt)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))?;
                        python_map(
                            vm,
                            [
                                ("burn1_dv", vm.ctx.new_float(transfer.burn1_dv).into()),
                                ("burn2_dv", vm.ctx.new_float(transfer.burn2_dv).into()),
                                (
                                    "transfer_time_seconds",
                                    vm.ctx.new_float(transfer.transfer_time_seconds).into(),
                                ),
                            ],
                        )
                    }
                })
                .into(),
            ),
            (
                "circularize",
                vm.new_function("circularize", {
                    let host = Rc::clone(&host);
                    move |vm: &PythonVm| -> rustpython_vm::PyResult<f64> {
                        host.borrow()
                            .orbit_circularize()
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
        ],
    )?;
    install_python_module(
        vm,
        scope,
        "sorter",
        [(
            "set_filter",
            vm.new_function("set_filter", {
                let host = Rc::clone(&host);
                move |dx: i32,
                      dy: i32,
                      dz: i32,
                      material: i32,
                      vm: &PythonVm|
                      -> rustpython_vm::PyResult<()> {
                    host.borrow_mut()
                        .sorter_set_filter(dx, dy, dz, material)
                        .map_err(|error| vm.new_runtime_error(error.to_string()))
                }
            })
            .into(),
        )],
    )?;
    install_python_module(
        vm,
        scope,
        "builder",
        [
            (
                "place",
                vm.new_function("place", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          material: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<()> {
                        host.borrow_mut()
                            .builder_place(dx, dy, dz, material)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "remove",
                vm.new_function("remove", {
                    let host = Rc::clone(&host);
                    move |dx: i32, dy: i32, dz: i32, vm: &PythonVm| -> rustpython_vm::PyResult<()> {
                        host.borrow_mut()
                            .builder_remove(dx, dy, dz)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
        ],
    )?;
    install_python_module(
        vm,
        scope,
        "robot",
        [(
            "move",
            vm.new_function("move", {
                let host = Rc::clone(&host);
                move |dx: i32, dy: i32, dz: i32, vm: &PythonVm| -> rustpython_vm::PyResult<()> {
                    host.borrow_mut()
                        .robot_move(dx, dy, dz)
                        .map_err(|error| vm.new_runtime_error(error.to_string()))
                }
            })
            .into(),
        )],
    )?;
    install_python_module(
        vm,
        scope,
        "weapon",
        [
            (
                "fire",
                vm.new_function("fire", {
                    let host = Rc::clone(&host);
                    move |vm: &PythonVm| -> rustpython_vm::PyResult<()> {
                        host.borrow_mut().weapon_fire();
                        let _ = vm;
                        Ok(())
                    }
                })
                .into(),
            ),
            (
                "target_creature",
                vm.new_function("target_creature", {
                    let host = Rc::clone(&host);
                    move |id: i64, vm: &PythonVm| -> rustpython_vm::PyResult<()> {
                        host.borrow_mut()
                            .weapon_target_creature(id)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "target_nearest_creature",
                vm.new_function("target_nearest_creature", {
                    let host = Rc::clone(&host);
                    move |range: i64, vm: &PythonVm| -> rustpython_vm::PyResult<()> {
                        host.borrow_mut()
                            .weapon_target_nearest_creature(range)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
        ],
    )?;
    install_python_module(
        vm,
        scope,
        "signal",
        [
            (
                "read",
                vm.new_function("read", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          channel: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<i32> {
                        host.borrow()
                            .signal_read(dx, dy, dz, channel)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "write",
                vm.new_function("write", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          value: i32,
                          channel: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<()> {
                        host.borrow_mut()
                            .signal_write(dx, dy, dz, value, channel)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
        ],
    )?;
    install_python_module(
        vm,
        scope,
        "machine",
        [
            (
                "status",
                vm.new_function("status", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<i32> {
                        host.borrow()
                            .machine_status(dx, dy, dz)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "recipe",
                vm.new_function("recipe", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<String> {
                        host.borrow()
                            .machine_recipe(dx, dy, dz)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "progress",
                vm.new_function("progress", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<i32> {
                        host.borrow()
                            .machine_progress(dx, dy, dz)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "set_recipe",
                vm.new_function("set_recipe", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          recipe_name: String,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<()> {
                        host.borrow_mut()
                            .machine_set_recipe(dx, dy, dz, recipe_name)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
        ],
    )?;
    install_python_module(
        vm,
        scope,
        "power",
        [
            (
                "supply",
                vm.new_function("supply", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<i32> {
                        host.borrow()
                            .power_supply(dx, dy, dz)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "demand",
                vm.new_function("demand", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<i32> {
                        host.borrow()
                            .power_demand(dx, dy, dz)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
            (
                "satisfaction",
                vm.new_function("satisfaction", {
                    let host = Rc::clone(&host);
                    move |dx: i32,
                          dy: i32,
                          dz: i32,
                          vm: &PythonVm|
                          -> rustpython_vm::PyResult<i32> {
                        host.borrow()
                            .power_satisfaction(dx, dy, dz)
                            .map_err(|error| vm.new_runtime_error(error.to_string()))
                    }
                })
                .into(),
            ),
        ],
    )?;
    install_python_module(
        vm,
        scope,
        "display",
        [(
            "print",
            vm.new_function("print", {
                let host = Rc::clone(&host);
                move |text: String| {
                    host.borrow_mut().display_print(text);
                }
            })
            .into(),
        )],
    )?;
    let helper_source =
        transform_blocking_python_tick(PYTHON_BLOCKING_HOST_SOURCE, "<cosmos-blocking-host>")
            .map_err(|error| vm.new_runtime_error(error.to_string()))?;
    let helper_code = compile_python_source(&helper_source, "<cosmos-blocking-host>")
        .map_err(|error| vm.new_runtime_error(error.to_string()))?;
    vm.run_code_obj(vm.ctx.new_code(helper_code), scope.clone())?;
    let radio_recv = scope
        .globals
        .get_item_opt("__cosmos_radio_recv", vm)?
        .ok_or_else(|| vm.new_runtime_error("missing __cosmos_radio_recv helper".to_owned()))?;
    let disk_read = scope
        .globals
        .get_item_opt("__cosmos_disk_read", vm)?
        .ok_or_else(|| vm.new_runtime_error("missing __cosmos_disk_read helper".to_owned()))?;
    let pending_token = scope
        .globals
        .get_item_opt("__cosmos_pending_token", vm)?
        .ok_or_else(|| vm.new_runtime_error("missing __cosmos_pending_token helper".to_owned()))?;
    install_python_module(
        vm,
        scope,
        "radio",
        [
            (
                "send",
                vm.new_function("send", {
                    let host = Rc::clone(&host);
                    move |channel: u8, data: Vec<u8>| {
                        host.borrow_mut().radio_send(channel, data);
                    }
                })
                .into(),
            ),
            ("recv", radio_recv),
        ],
    )?;
    install_python_module(
        vm,
        scope,
        "disk",
        [
            (
                "write",
                vm.new_function("write", {
                    let host = Rc::clone(&host);
                    move |addr: u64, data: Vec<u8>| {
                        host.borrow_mut().disk_write(addr, data);
                    }
                })
                .into(),
            ),
            ("read", disk_read),
        ],
    )?;
    Ok(PythonHostApiInstall {
        pending_token: Some(pending_token),
    })
}

fn install_python_module<const N: usize>(
    vm: &PythonVm,
    scope: &PythonScope,
    name: &str,
    attributes: [(&'static str, PyObjectRef); N],
) -> rustpython_vm::PyResult<()> {
    let module = vm.new_module(name, vm.ctx.new_dict(), None);
    for (attr, value) in attributes {
        module.set_attr(attr, value, vm)?;
    }
    scope.globals.set_item(name, module.into(), vm)?;
    Ok(())
}

fn python_creature_sample(
    vm: &PythonVm,
    sample: &CreatureSensorSample,
) -> rustpython_vm::PyResult<PyObjectRef> {
    let dict = vm.ctx.new_dict();
    dict.set_item("id", vm.ctx.new_int(sample.id).into(), vm)?;
    dict.set_item(
        "type",
        vm.ctx.new_str(sample.species_name.clone()).into(),
        vm,
    )?;
    dict.set_item(
        "pos",
        vm.new_tuple((sample.pos.x, sample.pos.y, sample.pos.z))
            .into(),
        vm,
    )?;
    dict.set_item("health", vm.ctx.new_int(sample.health_percent).into(), vm)?;
    Ok(dict.into())
}

fn python_container_item_sample(
    vm: &PythonVm,
    item: &ContainerItemSample,
) -> rustpython_vm::PyResult<PyObjectRef> {
    let dict = vm.ctx.new_dict();
    dict.set_item("material", vm.ctx.new_int(item.material).into(), vm)?;
    dict.set_item("count", vm.ctx.new_int(item.count).into(), vm)?;
    Ok(dict.into())
}

fn python_map<const N: usize>(
    vm: &PythonVm,
    entries: [(&str, PyObjectRef); N],
) -> rustpython_vm::PyResult<PyObjectRef> {
    let dict = vm.ctx.new_dict();
    for (key, value) in entries {
        dict.set_item(key, value, vm)?;
    }
    Ok(dict.into())
}

fn format_python_exception(vm: &PythonVm, error: &PyBaseExceptionRef) -> String {
    let mut text = String::new();
    vm.write_exception(&mut text, error)
        .expect("format python exception into string");
    text
}

fn format_python_exception_inner(
    interpreter: &PythonInterpreter,
    error: &PyBaseExceptionRef,
) -> String {
    interpreter.enter(|vm| format_python_exception(vm, error))
}

fn python_budget_timeout(budget: ScriptRuntimeBudget) -> Duration {
    let millis = (budget.granted_fuel_per_tick / 100).clamp(10, 200);
    Duration::from_millis(millis)
}

fn validated_offset(
    dx: i32,
    dy: i32,
    dz: i32,
    range: i16,
    api_name: &str,
) -> anyhow::Result<CellOffset> {
    let dx = i16::try_from(dx).with_context(|| format!("{api_name} dx overflowed i16"))?;
    let dy = i16::try_from(dy).with_context(|| format!("{api_name} dy overflowed i16"))?;
    let dz = i16::try_from(dz).with_context(|| format!("{api_name} dz overflowed i16"))?;
    for value in [dx, dy, dz] {
        if value.unsigned_abs() > range.unsigned_abs() {
            bail!("{api_name} offset {value} exceeds allowed range {range}");
        }
    }
    Ok(CellOffset::new(dx, dy, dz))
}

fn validated_signal_channel(channel: i32, api_name: &str) -> anyhow::Result<SignalChannel> {
    let channel =
        u8::try_from(channel).with_context(|| format!("{api_name} channel must fit within u8"))?;
    if channel > 15 {
        bail!("{api_name} channel {channel} exceeds supported range 0..=15");
    }
    Ok(channel)
}

fn validated_signal_strength(value: i32, api_name: &str) -> anyhow::Result<SignalStrength> {
    let value =
        u8::try_from(value).with_context(|| format!("{api_name} value must fit within u8"))?;
    if value > 15 {
        bail!("{api_name} value {value} exceeds supported range 0..=15");
    }
    Ok(value)
}

fn validated_material_id(material: i32, api_name: &str) -> anyhow::Result<MaterialId> {
    u16::try_from(material).with_context(|| format!("{api_name} material must fit within u16"))
}

fn validated_stack_count(count: i32, api_name: &str) -> anyhow::Result<u16> {
    let count =
        u16::try_from(count).with_context(|| format!("{api_name} count must fit within u16"))?;
    if count == 0 {
        bail!("{api_name} count must be positive");
    }
    Ok(count)
}

fn squared_distance(a: WorldPos, b: WorldPos) -> i128 {
    let dx = i128::from(a.x) - i128::from(b.x);
    let dy = i128::from(a.y) - i128::from(b.y);
    let dz = i128::from(a.z) - i128::from(b.z);
    dx * dx + dy * dy + dz * dz
}

#[must_use]
pub fn sensor_distance_ahead(
    origin: WorldPos,
    facing: Direction,
    max_range: i16,
    mut voxel_material_at: impl FnMut(WorldPos) -> MaterialId,
) -> i32 {
    let (dx, dy, dz) = facing.offset();
    for step in 1..=i64::from(max_range) {
        let sample = WorldPos {
            x: origin.x + i64::from(dx) * step,
            y: origin.y + i64::from(dy) * step,
            z: origin.z + i64::from(dz) * step,
        };
        if voxel_material_at(sample) != 0 {
            return i32::try_from(step).expect("sensor distance step overflowed i32");
        }
    }
    -1
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::time::Duration;

    use rustc_hash::FxHashMap;

    use cosmos_core::coord::WorldPos;
    use cosmos_core::direction::Direction;
    use cosmos_core::script::ScriptLanguage;
    use cosmos_physics::KeplerOrbit;

    use crate::api::CellOffset;
    use crate::compile_wasm_component;
    use crate::quota::{ComputeChip, GlobalScriptBudget, ScriptRuntimeBudget};
    use crate::runtime::{
        ContainerItemSample, CreatureSensorSample, MechanicalSample, MechanicalSampleKind,
        OrbitContextSample, ProcessorId, ProcessorInstance, ScriptEffect, ScriptRuntime,
        ScriptTickContext, ScriptTickResult, SignalSampleKey, ThrusterSample,
        python_budget_timeout, sensor_distance_ahead,
    };
    use crate::script::{ScriptModule, ScriptSource};
    use crate::validate::ScriptValidator;

    fn script_source(pos: WorldPos, language: ScriptLanguage, source: &str) -> ScriptSource {
        ScriptSource {
            processor_pos: pos,
            language,
            source_code: source.as_bytes().to_vec(),
        }
    }

    fn script_module_wasm(pos: WorldPos, module_text: &str) -> ScriptModule {
        ScriptModule {
            processor_pos: pos,
            language: ScriptLanguage::Wasm,
            wasm_bytes: Some(
                compile_wasm_component(module_text).expect("compile wasm text to component"),
            ),
        }
    }

    fn script_module_python(pos: WorldPos) -> ScriptModule {
        ScriptModule {
            processor_pos: pos,
            language: ScriptLanguage::Python,
            wasm_bytes: None,
        }
    }

    fn shared_capability_context() -> ScriptTickContext {
        ScriptTickContext {
            tick: 44,
            sensor_distance: 5,
            soil_moisture: FxHashMap::from_iter([(CellOffset::new(5, 0, 0), 0.4)]),
            soil_nutrient: FxHashMap::from_iter([(CellOffset::new(5, 0, 0), 0.7)]),
            crop_stage: FxHashMap::from_iter([(CellOffset::new(5, 0, 0), 1)]),
            crop_harvestable: FxHashMap::from_iter([(CellOffset::new(5, 0, 0), true)]),
            container_items: FxHashMap::from_iter([(
                CellOffset::new(6, 0, 0),
                vec![ContainerItemSample {
                    material: 7,
                    count: 3,
                }],
            )]),
            container_capacities: FxHashMap::from_iter([(CellOffset::new(6, 0, 0), 10)]),
            belt_speeds: FxHashMap::from_iter([(CellOffset::new(7, 0, 0), 1.5)]),
            mechanical_samples: FxHashMap::default(),
            thruster_sample: None,
            orbit_sample: None,
            processor_temperature_kelvin: 293,
            creature_samples: vec![CreatureSensorSample {
                id: 77,
                species_name: "moss_hopper".to_owned(),
                pos: WorldPos { x: 2, y: 0, z: 0 },
                health_percent: 84,
                hostile: false,
            }],
            sensed_voxels: FxHashMap::from_iter([(CellOffset::new(1, 0, 0), 7)]),
            signal_values: FxHashMap::from_iter([(
                SignalSampleKey {
                    offset: CellOffset::new(2, 0, 0),
                    channel: 3,
                },
                9,
            )]),
            machine_status_codes: FxHashMap::from_iter([(CellOffset::new(3, 0, 0), -2)]),
            machine_recipe_names: FxHashMap::from_iter([(
                CellOffset::new(3, 0, 0),
                "iron_ingot".to_owned(),
            )]),
            machine_progress_milli: FxHashMap::from_iter([(CellOffset::new(3, 0, 0), 123)]),
            power_supply_milliwatts: FxHashMap::from_iter([(CellOffset::new(4, 0, 0), 500)]),
            power_demand_milliwatts: FxHashMap::from_iter([(CellOffset::new(4, 0, 0), 750)]),
            power_satisfaction_milli: FxHashMap::from_iter([(CellOffset::new(4, 0, 0), 666)]),
            radio_messages: FxHashMap::default(),
            disk_pages: FxHashMap::default(),
        }
    }

    fn shared_capability_effects() -> Vec<ScriptEffect> {
        vec![
            ScriptEffect::RemoveVoxel {
                offset: CellOffset::new(1, 0, 0),
            },
            ScriptEffect::SignalWrite {
                offset: CellOffset::new(0, 0, 1),
                value: 4,
                channel: 3,
            },
            ScriptEffect::MoveRobot {
                target: CellOffset::new(0, 0, 1),
            },
            ScriptEffect::Print("shared-ok".to_owned()),
        ]
    }

    fn assert_shared_capability_semantics(instance: ProcessorInstance) {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let id = instance.id;
        runtime
            .validate_and_upsert(&validator, instance)
            .expect("upsert processor");
        runtime.start(id).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(id, shared_capability_context())]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "shared capability processor should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(output.effects, shared_capability_effects());
    }

    fn assert_python_load_error(source: &str, expected_fragment: &str) {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 9, y: 0, z: 0 };
        let error = runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(22),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Python, source),
                    script_module_python(pos),
                ),
            )
            .expect_err("python source should be rejected during load");
        assert!(
            error.to_string().contains(expected_fragment),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn processor_instance_inherits_chip_quota() {
        let pos = WorldPos { x: 0, y: 0, z: 0 };
        let instance = ProcessorInstance::new(
            ProcessorId(1),
            pos,
            ComputeChip::CryoCompute,
            script_source(pos, ScriptLanguage::Wasm, "pass"),
            script_module_wasm(
                pos,
                r#"(module
                    (func (export "cosmos:processor/guest#tick"))
                )"#,
            ),
        );
        assert_eq!(instance.quota, ComputeChip::CryoCompute.quota());
    }

    #[test]
    fn runtime_allocates_global_budget_across_processors() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        for id in 0..2 {
            let pos = WorldPos {
                x: i64::from(id),
                y: 0,
                z: 0,
            };
            runtime
                .validate_and_upsert(
                    &validator,
                    ProcessorInstance::new(
                        ProcessorId(id as u64),
                        pos,
                        ComputeChip::CryoCompute,
                        script_source(pos, ScriptLanguage::Wasm, "pass"),
                        script_module_wasm(
                            pos,
                            r#"(module
                                (func (export "cosmos:processor/guest#tick"))
                            )"#,
                        ),
                    ),
                )
                .expect("upsert processor");
        }

        let budgets = runtime.allocated_budgets(GlobalScriptBudget {
            fuel_ceiling_per_tick: 20_000,
        });
        assert_eq!(budgets.len(), 2);
        assert!(
            budgets
                .values()
                .all(|budget| budget.granted_fuel_per_tick <= 20_000)
        );
        assert_eq!(
            budgets
                .values()
                .map(|budget| budget.granted_fuel_per_tick)
                .sum::<u64>(),
            20_000
        );
    }

    #[test]
    fn runtime_executes_wasm_tick_and_collects_host_effects() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 4, y: 5, z: 6 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(7),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Wasm, "print('hello')"),
                    script_module_wasm(
                        pos,
                        r#"(module
                            (import "cosmos:processor/builder" "place" (func $builder_place (param i32 i32 i32 i32)))
                            (func (export "cosmos:processor/guest#tick")
                                i32.const 1
                                i32.const 0
                                i32.const 0
                                i32.const 9
                                call $builder_place)
                        )"#,
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(7)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(7),
                ScriptTickContext {
                    tick: 99,
                    sensed_voxels: FxHashMap::from_iter([(CellOffset::new(1, 0, 0), 8)]),
                    ..ScriptTickContext::default()
                },
            )]),
        );
        assert_eq!(results.len(), 1);
        let ScriptTickResult::Output(output) = &results[0] else {
            panic!("processor tick should succeed: {:?}", results[0]);
        };
        assert_eq!(output.processor, ProcessorId(7));
        assert_eq!(output.pos, pos);
        assert_eq!(
            output.effects,
            vec![ScriptEffect::PlaceVoxel {
                offset: CellOffset::new(1, 0, 0),
                material: 9,
            }]
        );
    }

    #[test]
    fn runtime_serializes_and_reloads_wasm_compiled_cache() {
        let validator = ScriptValidator::new().expect("validator");
        let pos = WorldPos { x: 12, y: 0, z: 0 };
        let instance = ProcessorInstance::new(
            ProcessorId(31),
            pos,
            ComputeChip::SiliconControl,
            script_source(pos, ScriptLanguage::Wasm, "builder.place"),
            script_module_wasm(
                pos,
                r#"(module
                    (import "cosmos:processor/builder" "place" (func $builder_place (param i32 i32 i32 i32)))
                    (func (export "cosmos:processor/guest#tick")
                        i32.const 1
                        i32.const 0
                        i32.const 0
                        i32.const 7
                        call $builder_place)
                )"#,
            ),
        );

        let mut first_runtime = ScriptRuntime::new(validator.engine().clone());
        let serialized = first_runtime
            .validate_and_upsert_with_cache(&validator, instance.clone(), None)
            .expect("upsert processor")
            .expect("wasm cache bytes");
        assert!(!serialized.is_empty());
        assert_eq!(
            first_runtime
                .serialize_compiled_module(ProcessorId(31))
                .expect("serialize compiled module"),
            Some(serialized.clone())
        );

        let mut restored_runtime = ScriptRuntime::new(validator.engine().clone());
        let reserialized = restored_runtime
            .validate_and_upsert_with_cache(&validator, instance, Some(&serialized))
            .expect("upsert processor from cache")
            .expect("re-serialized wasm cache");
        assert!(!reserialized.is_empty());
        restored_runtime
            .start(ProcessorId(31))
            .expect("start restored processor");
        let budgets = restored_runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = restored_runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(31),
                ScriptTickContext {
                    tick: 7,
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "restored wasm processor should tick successfully: {:?}",
                results[0]
            );
        };
        assert_eq!(
            output.effects,
            vec![ScriptEffect::PlaceVoxel {
                offset: CellOffset::new(1, 0, 0),
                material: 7,
            }]
        );
    }

    #[test]
    fn runtime_rebuilds_wasm_cache_when_component_bytes_change() {
        let validator = ScriptValidator::new().expect("validator");
        let pos = WorldPos { x: 14, y: 0, z: 0 };
        let initial_instance = ProcessorInstance::new(
            ProcessorId(32),
            pos,
            ComputeChip::SiliconControl,
            script_source(pos, ScriptLanguage::Wasm, "builder.place old"),
            script_module_wasm(
                pos,
                concat!(
                    "(module\n",
                    "  (import \"cosmos:processor/builder\" \"place\" (func $builder_place (param i32 i32 i32 i32)))\n",
                    "  (func (export \"cosmos:processor/guest#tick\")\n",
                    "    i32.const 1\n",
                    "    i32.const 0\n",
                    "    i32.const 0\n",
                    "    i32.const 7\n",
                    "    call $builder_place)\n",
                    ")",
                ),
            ),
        );
        let updated_instance = ProcessorInstance::new(
            ProcessorId(32),
            pos,
            ComputeChip::SiliconControl,
            script_source(pos, ScriptLanguage::Wasm, "builder.place new"),
            script_module_wasm(
                pos,
                concat!(
                    "(module\n",
                    "  (import \"cosmos:processor/builder\" \"place\" (func $builder_place (param i32 i32 i32 i32)))\n",
                    "  (func (export \"cosmos:processor/guest#tick\")\n",
                    "    i32.const 1\n",
                    "    i32.const 0\n",
                    "    i32.const 0\n",
                    "    i32.const 8\n",
                    "    call $builder_place)\n",
                    ")",
                ),
            ),
        );

        let mut initial_runtime = ScriptRuntime::new(validator.engine().clone());
        let stale_cache = initial_runtime
            .validate_and_upsert_with_cache(&validator, initial_instance, None)
            .expect("upsert initial processor")
            .expect("serialize initial cache");

        let mut updated_runtime = ScriptRuntime::new(validator.engine().clone());
        let rebuilt_cache = updated_runtime
            .validate_and_upsert_with_cache(&validator, updated_instance, Some(&stale_cache))
            .expect("upsert updated processor")
            .expect("serialize rebuilt cache");
        assert_ne!(rebuilt_cache, stale_cache);
        updated_runtime
            .start(ProcessorId(32))
            .expect("start updated processor");
        let budgets = updated_runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = updated_runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(32),
                ScriptTickContext {
                    tick: 8,
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "updated wasm processor should tick successfully: {:?}",
                results[0]
            );
        };
        assert_eq!(
            output.effects,
            vec![ScriptEffect::PlaceVoxel {
                offset: CellOffset::new(1, 0, 0),
                material: 8,
            }]
        );
    }

    #[test]
    fn runtime_executes_python_tick_and_collects_host_effects() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 2, y: 3, z: 4 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(11),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    builder.place(1, 0, 0, 9)\n    display.print('ok')\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(11)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(11),
                ScriptTickContext {
                    tick: 12,
                    sensed_voxels: FxHashMap::default(),
                    ..ScriptTickContext::default()
                },
            )]),
        );
        let ScriptTickResult::Output(output) = &results[0] else {
            panic!("python processor tick should succeed: {:?}", results[0]);
        };
        assert_eq!(
            output.effects,
            vec![
                ScriptEffect::PlaceVoxel {
                    offset: CellOffset::new(1, 0, 0),
                    material: 9,
                },
                ScriptEffect::Print("ok".to_owned()),
            ]
        );
    }

    #[test]
    fn python_runtime_exposes_processor_self_id() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 13, y: 3, z: 4 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(41),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    display.print(str(system.self_id()))\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(41)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(41),
                ScriptTickContext {
                    tick: 12,
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!("python processor self_id should succeed: {:?}", results[0]);
        };
        assert_eq!(output.effects, vec![ScriptEffect::Print("41".to_owned())]);
    }

    #[test]
    fn wasm_runtime_exposes_processor_self_id() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 15, y: 3, z: 4 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(42),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Wasm, "system.self_id"),
                    script_module_wasm(
                        pos,
                        concat!(
                            "(module\n",
                            "  (import \"cosmos:processor/system\" \"self-id\" (func $self_id (result i64)))\n",
                            "  (import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
                            "  (memory (export \"memory\") 1)\n",
                            "  (data (i32.const 0) \"42\")\n",
                            "  (func (export \"cosmos:processor/guest#tick\")\n",
                            "    call $self_id\n",
                            "    i64.const 42\n",
                            "    i64.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    i32.const 0\n",
                            "    i32.const 2\n",
                            "    call $display_print)\n",
                            ")",
                        ),
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(42)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(42),
                ScriptTickContext {
                    tick: 12,
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!("wasm processor self_id should succeed: {:?}", results[0]);
        };
        assert_eq!(output.effects, vec![ScriptEffect::Print("42".to_owned())]);
    }

    #[test]
    fn python_runtime_exposes_sensor_gps() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: -9, y: 3, z: 17 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(43),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    x, y, z = sensor.gps()\n    display.print(f'{x},{y},{z}')\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(43)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(43),
                ScriptTickContext {
                    tick: 12,
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!("python processor gps should succeed: {:?}", results[0]);
        };
        assert_eq!(
            output.effects,
            vec![ScriptEffect::Print("-9,3,17".to_owned())]
        );
    }

    #[test]
    fn python_runtime_exposes_sensor_distance() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: -9, y: 3, z: 17 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(44),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    display.print(str(sensor.distance()))\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(44)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(44),
                ScriptTickContext {
                    tick: 12,
                    sensor_distance: 5,
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!("python processor distance should succeed: {:?}", results[0]);
        };
        assert_eq!(output.effects, vec![ScriptEffect::Print("5".to_owned())]);
    }

    #[test]
    fn python_runtime_exposes_agriculture_sensors() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 2, y: 1, z: -3 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(57),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    display.print(f'{agri.soil_moisture(1, 0, 0):.2f}')\n    display.print(f'{agri.soil_nutrient(1, 0, 0):.2f}')\n    display.print(str(agri.crop_stage(1, 0, 0)))\n    display.print(str(agri.crop_harvestable(1, 0, 0)))\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(57)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(57),
                ScriptTickContext {
                    soil_moisture: FxHashMap::from_iter([(CellOffset::new(1, 0, 0), 0.4)]),
                    soil_nutrient: FxHashMap::from_iter([(CellOffset::new(1, 0, 0), 0.7)]),
                    crop_stage: FxHashMap::from_iter([(CellOffset::new(1, 0, 0), 1)]),
                    crop_harvestable: FxHashMap::from_iter([(CellOffset::new(1, 0, 0), true)]),
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "python processor agriculture sensors should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(
            output.effects,
            vec![
                ScriptEffect::Print("0.40".to_owned()),
                ScriptEffect::Print("0.70".to_owned()),
                ScriptEffect::Print("1".to_owned()),
                ScriptEffect::Print("True".to_owned()),
            ]
        );
    }

    #[test]
    fn python_runtime_exposes_agriculture_actions() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 2, y: 1, z: -3 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(61),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    agri.harvest(1, 0, 0)\n    agri.plant(2, 0, 0, 7)\n    agri.fertilize(2, 0, 0)\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(61)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(61),
                ScriptTickContext {
                    soil_moisture: FxHashMap::from_iter([
                        (CellOffset::new(1, 0, 0), 0.4),
                        (CellOffset::new(2, 0, 0), 0.5),
                    ]),
                    soil_nutrient: FxHashMap::from_iter([
                        (CellOffset::new(1, 0, 0), 0.7),
                        (CellOffset::new(2, 0, 0), 0.5),
                    ]),
                    crop_stage: FxHashMap::from_iter([(CellOffset::new(1, 0, 0), 1)]),
                    crop_harvestable: FxHashMap::from_iter([(CellOffset::new(1, 0, 0), true)]),
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "python processor agriculture actions should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(
            output.effects,
            vec![
                ScriptEffect::AgricultureHarvest {
                    offset: CellOffset::new(1, 0, 0),
                },
                ScriptEffect::AgriculturePlant {
                    offset: CellOffset::new(2, 0, 0),
                    seed_material: 7,
                },
                ScriptEffect::AgricultureFertilize {
                    offset: CellOffset::new(2, 0, 0),
                },
            ]
        );
    }

    #[test]
    fn python_runtime_exposes_mechanical_actions() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 2, y: 1, z: -3 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(63),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    motor.set_speed(1, 0, 0, 32.5)\n    piston.set_target(2, 0, 0, 3.0)\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(63)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(63),
                ScriptTickContext {
                    mechanical_samples: FxHashMap::from_iter([
                        (
                            CellOffset::new(1, 0, 0),
                            MechanicalSample {
                                kind: MechanicalSampleKind::Motor,
                                current_value: 0.0,
                                target_value: 0.0,
                            },
                        ),
                        (
                            CellOffset::new(2, 0, 0),
                            MechanicalSample {
                                kind: MechanicalSampleKind::Piston,
                                current_value: 0.0,
                                target_value: 0.0,
                            },
                        ),
                    ]),
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "python processor mechanical actions should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(
            output.effects,
            vec![
                ScriptEffect::SetMotorSpeed {
                    offset: CellOffset::new(1, 0, 0),
                    rpm: 32.5,
                },
                ScriptEffect::SetPistonTarget {
                    offset: CellOffset::new(2, 0, 0),
                    position: 3.0,
                },
            ]
        );
    }

    #[test]
    fn python_runtime_exposes_thruster_and_orbit_capabilities() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 2, y: 1, z: -3 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(65),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    current = orbit.current()\n    transfer = orbit.hohmann(12000.0)\n    display.print(f'{current[\"semi_major_axis\"]:.1f}')\n    display.print(str(transfer['burn1_dv'] > 0.0))\n    display.print(f'{orbit.circularize():.3f}')\n    thruster.set_power(0.75)\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(65)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(65),
                ScriptTickContext {
                    thruster_sample: Some(ThrusterSample {
                        current_power: 0.0,
                        target_power: 0.0,
                    }),
                    orbit_sample: Some(OrbitContextSample {
                        orbit: KeplerOrbit {
                            semi_major_axis: 7000.0,
                            eccentricity: 0.1,
                            inclination: 0.2,
                            longitude_ascending: 0.3,
                            argument_periapsis: 0.4,
                            mean_anomaly_epoch: 0.5,
                        },
                        current_radius: 6800.0,
                        mu: 398600.4418,
                    }),
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "python processor thruster and orbit should succeed: {:?}",
                results[0]
            );
        };
        assert!(matches!(
            output.effects.last(),
            Some(ScriptEffect::SetThrusterPower { power }) if (*power - 0.75).abs() < f32::EPSILON
        ));
        assert_eq!(output.effects[0], ScriptEffect::Print("7000.0".to_owned()));
        assert_eq!(output.effects[1], ScriptEffect::Print("True".to_owned()));
        let ScriptEffect::Print(circularize) = &output.effects[2] else {
            panic!("orbit.circularize should print");
        };
        assert_ne!(circularize, "0.000");
    }

    #[test]
    fn python_runtime_exposes_logistics_capabilities() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 2, y: 1, z: -3 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(59),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    items = container.list(1, 0, 0)\n    display.print(str(len(items)))\n    display.print(str(items[0]['material']))\n    display.print(str(items[0]['count']))\n    display.print(f'{belt.speed(2, 0, 0):.1f}')\n    display.print(str(container.insert(1, 0, 0, 7, 2)))\n    display.print(str(container.extract(1, 0, 0, 7, 3)))\n    sorter.set_filter(3, 0, 0, 8)\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(59)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(59),
                ScriptTickContext {
                    container_items: FxHashMap::from_iter([(
                        CellOffset::new(1, 0, 0),
                        vec![ContainerItemSample {
                            material: 7,
                            count: 5,
                        }],
                    )]),
                    container_capacities: FxHashMap::from_iter([(CellOffset::new(1, 0, 0), 10)]),
                    belt_speeds: FxHashMap::from_iter([(CellOffset::new(2, 0, 0), 1.5)]),
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "python processor logistics capabilities should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(
            output.effects,
            vec![
                ScriptEffect::Print("1".to_owned()),
                ScriptEffect::Print("7".to_owned()),
                ScriptEffect::Print("5".to_owned()),
                ScriptEffect::Print("1.5".to_owned()),
                ScriptEffect::ContainerInsert {
                    offset: CellOffset::new(1, 0, 0),
                    material: 7,
                    count: 2,
                },
                ScriptEffect::Print("True".to_owned()),
                ScriptEffect::ContainerExtract {
                    offset: CellOffset::new(1, 0, 0),
                    material: 7,
                    count: 3,
                },
                ScriptEffect::Print("3".to_owned()),
                ScriptEffect::SorterSetFilter {
                    offset: CellOffset::new(3, 0, 0),
                    material: 8,
                },
            ]
        );
    }

    #[test]
    fn wasm_runtime_exposes_logistics_capabilities() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 2, y: 1, z: -3 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(60),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Wasm, "container.list"),
                    script_module_wasm(
                        pos,
                        concat!(
                            "(module\n",
                            "  (import \"cosmos:processor/container\" \"list\" (func $container_list (param i32 i32 i32 i32)))\n",
                            "  (import \"cosmos:processor/container\" \"insert\" (func $container_insert (param i32 i32 i32 i32 i32) (result i32)))\n",
                            "  (import \"cosmos:processor/container\" \"extract\" (func $container_extract (param i32 i32 i32 i32 i32) (result i32)))\n",
                            "  (import \"cosmos:processor/belt\" \"speed\" (func $belt_speed (param i32 i32 i32) (result f32)))\n",
                            "  (import \"cosmos:processor/sorter\" \"set-filter\" (func $sorter_set_filter (param i32 i32 i32 i32)))\n",
                            "  (memory (export \"memory\") 1)\n",
                            "  (global $heap (mut i32) (i32.const 32))\n",
                            "  (func (export \"cabi_realloc\") (param i32 i32 i32 i32) (result i32)\n",
                            "    (local $ptr i32)\n",
                            "    global.get $heap\n",
                            "    local.set $ptr\n",
                            "    local.get $ptr\n",
                            "    local.get 3\n",
                            "    i32.add\n",
                            "    global.set $heap\n",
                            "    local.get $ptr)\n",
                            "  (func (export \"cosmos:processor/guest#tick\")\n",
                            "    (local $items_ptr i32)\n",
                            "    (local $items_len i32)\n",
                            "    i32.const 1\n",
                            "    i32.const 0\n",
                            "    i32.const 0\n",
                            "    i32.const 16\n",
                            "    call $container_list\n",
                            "    i32.const 16\n",
                            "    i32.load\n",
                            "    local.set $items_ptr\n",
                            "    i32.const 20\n",
                            "    i32.load\n",
                            "    local.set $items_len\n",
                            "    local.get $items_len\n",
                            "    i32.const 1\n",
                            "    i32.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    local.get $items_ptr\n",
                            "    i32.load16_u\n",
                            "    i32.const 7\n",
                            "    i32.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    local.get $items_ptr\n",
                            "    i32.load16_u offset=2\n",
                            "    i32.const 5\n",
                            "    i32.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    i32.const 1\n",
                            "    i32.const 0\n",
                            "    i32.const 0\n",
                            "    i32.const 7\n",
                            "    i32.const 2\n",
                            "    call $container_insert\n",
                            "    i32.eqz\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    i32.const 1\n",
                            "    i32.const 0\n",
                            "    i32.const 0\n",
                            "    i32.const 7\n",
                            "    i32.const 3\n",
                            "    call $container_extract\n",
                            "    i32.const 3\n",
                            "    i32.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    i32.const 2\n",
                            "    i32.const 0\n",
                            "    i32.const 0\n",
                            "    call $belt_speed\n",
                            "    f32.const 1.5\n",
                            "    f32.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    i32.const 3\n",
                            "    i32.const 0\n",
                            "    i32.const 0\n",
                            "    i32.const 8\n",
                            "    call $sorter_set_filter)\n",
                            ")",
                        ),
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(60)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(60),
                ScriptTickContext {
                    container_items: FxHashMap::from_iter([(
                        CellOffset::new(1, 0, 0),
                        vec![ContainerItemSample {
                            material: 7,
                            count: 5,
                        }],
                    )]),
                    container_capacities: FxHashMap::from_iter([(CellOffset::new(1, 0, 0), 10)]),
                    belt_speeds: FxHashMap::from_iter([(CellOffset::new(2, 0, 0), 1.5)]),
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "wasm processor logistics capabilities should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(
            output.effects,
            vec![
                ScriptEffect::ContainerInsert {
                    offset: CellOffset::new(1, 0, 0),
                    material: 7,
                    count: 2,
                },
                ScriptEffect::ContainerExtract {
                    offset: CellOffset::new(1, 0, 0),
                    material: 7,
                    count: 3,
                },
                ScriptEffect::SorterSetFilter {
                    offset: CellOffset::new(3, 0, 0),
                    material: 8,
                },
            ]
        );
    }

    #[test]
    fn wasm_runtime_exposes_sensor_gps() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: -9, y: 3, z: 17 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(44),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Wasm, "sensor.gps"),
                    script_module_wasm(
                        pos,
                        concat!(
                            "(module\n",
                            "  (import \"cosmos:processor/sensor\" \"gps\" (func $gps (param i32)))\n",
                            "  (import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
                            "  (memory (export \"memory\") 1)\n",
                            "  (data (i32.const 0) \"-9,3,17\")\n",
                            "  (func (export \"cosmos:processor/guest#tick\")\n",
                            "    i32.const 16\n",
                            "    call $gps\n",
                            "    i32.const 16\n",
                            "    i64.load\n",
                            "    i64.const -9\n",
                            "    i64.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    i32.const 24\n",
                            "    i64.load\n",
                            "    i64.const 3\n",
                            "    i64.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    i32.const 32\n",
                            "    i64.load\n",
                            "    i64.const 17\n",
                            "    i64.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    i32.const 0\n",
                            "    i32.const 7\n",
                            "    call $display_print)\n",
                            ")",
                        ),
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(44)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(44),
                ScriptTickContext {
                    tick: 12,
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!("wasm processor gps should succeed: {:?}", results[0]);
        };
        assert_eq!(
            output.effects,
            vec![ScriptEffect::Print("-9,3,17".to_owned())]
        );
    }

    #[test]
    fn wasm_runtime_exposes_sensor_distance() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: -9, y: 3, z: 17 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(45),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Wasm, "sensor.distance"),
                    script_module_wasm(
                        pos,
                        concat!(
                            "(module\n",
                            "  (import \"cosmos:processor/sensor\" \"distance\" (func $distance (result i32)))\n",
                            "  (import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
                            "  (memory (export \"memory\") 1)\n",
                            "  (data (i32.const 0) \"5\")\n",
                            "  (func (export \"cosmos:processor/guest#tick\")\n",
                            "    call $distance\n",
                            "    i32.const 5\n",
                            "    i32.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    i32.const 0\n",
                            "    i32.const 1\n",
                            "    call $display_print)\n",
                            ")",
                        ),
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(45)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(45),
                ScriptTickContext {
                    tick: 12,
                    sensor_distance: 5,
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!("wasm processor distance should succeed: {:?}", results[0]);
        };
        assert_eq!(output.effects, vec![ScriptEffect::Print("5".to_owned())]);
    }

    #[test]
    fn wasm_runtime_exposes_agriculture_stage_and_harvestable() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 2, y: 1, z: -3 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(58),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Wasm, "agri.crop_stage"),
                    script_module_wasm(
                        pos,
                        concat!(
                            "(module\n",
                            "  (import \"cosmos:processor/agriculture\" \"crop-stage\" (func $crop_stage (param i32 i32 i32) (result i32)))\n",
                            "  (import \"cosmos:processor/agriculture\" \"crop-harvestable\" (func $crop_harvestable (param i32 i32 i32) (result i32)))\n",
                            "  (func (export \"cosmos:processor/guest#tick\")\n",
                            "    i32.const 1\n",
                            "    i32.const 0\n",
                            "    i32.const 0\n",
                            "    call $crop_stage\n",
                            "    i32.const 1\n",
                            "    i32.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    i32.const 1\n",
                            "    i32.const 0\n",
                            "    i32.const 0\n",
                            "    call $crop_harvestable\n",
                            "    i32.eqz\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end)\n",
                            ")",
                        ),
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(58)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(58),
                ScriptTickContext {
                    crop_stage: FxHashMap::from_iter([(CellOffset::new(1, 0, 0), 1)]),
                    crop_harvestable: FxHashMap::from_iter([(CellOffset::new(1, 0, 0), true)]),
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "wasm processor agriculture sensors should succeed: {:?}",
                results[0]
            );
        };
        assert!(output.effects.is_empty());
    }

    #[test]
    fn wasm_runtime_exposes_agriculture_actions() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 2, y: 1, z: -3 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(62),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Wasm, "agri.harvest"),
                    script_module_wasm(
                        pos,
                        concat!(
                            "(module\n",
                            "  (import \"cosmos:processor/agriculture\" \"harvest\" (func $harvest (param i32 i32 i32)))\n",
                            "  (import \"cosmos:processor/agriculture\" \"plant\" (func $plant (param i32 i32 i32 i32)))\n",
                            "  (import \"cosmos:processor/agriculture\" \"fertilize\" (func $fertilize (param i32 i32 i32)))\n",
                            "  (func (export \"cosmos:processor/guest#tick\")\n",
                            "    i32.const 1\n",
                            "    i32.const 0\n",
                            "    i32.const 0\n",
                            "    call $harvest\n",
                            "    i32.const 2\n",
                            "    i32.const 0\n",
                            "    i32.const 0\n",
                            "    i32.const 7\n",
                            "    call $plant\n",
                            "    i32.const 2\n",
                            "    i32.const 0\n",
                            "    i32.const 0\n",
                            "    call $fertilize)\n",
                            ")",
                        ),
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(62)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(62),
                ScriptTickContext {
                    soil_moisture: FxHashMap::from_iter([
                        (CellOffset::new(1, 0, 0), 0.4),
                        (CellOffset::new(2, 0, 0), 0.5),
                    ]),
                    soil_nutrient: FxHashMap::from_iter([
                        (CellOffset::new(1, 0, 0), 0.7),
                        (CellOffset::new(2, 0, 0), 0.5),
                    ]),
                    crop_stage: FxHashMap::from_iter([(CellOffset::new(1, 0, 0), 1)]),
                    crop_harvestable: FxHashMap::from_iter([(CellOffset::new(1, 0, 0), true)]),
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "wasm processor agriculture actions should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(
            output.effects,
            vec![
                ScriptEffect::AgricultureHarvest {
                    offset: CellOffset::new(1, 0, 0),
                },
                ScriptEffect::AgriculturePlant {
                    offset: CellOffset::new(2, 0, 0),
                    seed_material: 7,
                },
                ScriptEffect::AgricultureFertilize {
                    offset: CellOffset::new(2, 0, 0),
                },
            ]
        );
    }

    #[test]
    fn wasm_runtime_exposes_mechanical_actions() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 2, y: 1, z: -3 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(64),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Wasm, "motor.set_speed"),
                    script_module_wasm(
                        pos,
                        concat!(
                            "(module\n",
                            "  (import \"cosmos:processor/motor\" \"set-speed\" (func $motor_set_speed (param i32 i32 i32 f32)))\n",
                            "  (import \"cosmos:processor/piston\" \"set-target\" (func $piston_set_target (param i32 i32 i32 f32)))\n",
                            "  (func (export \"cosmos:processor/guest#tick\")\n",
                            "    i32.const 1\n",
                            "    i32.const 0\n",
                            "    i32.const 0\n",
                            "    f32.const 32.5\n",
                            "    call $motor_set_speed\n",
                            "    i32.const 2\n",
                            "    i32.const 0\n",
                            "    i32.const 0\n",
                            "    f32.const 3\n",
                            "    call $piston_set_target)\n",
                            ")\n",
                        ),
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(64)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(64),
                ScriptTickContext {
                    mechanical_samples: FxHashMap::from_iter([
                        (
                            CellOffset::new(1, 0, 0),
                            MechanicalSample {
                                kind: MechanicalSampleKind::Motor,
                                current_value: 0.0,
                                target_value: 0.0,
                            },
                        ),
                        (
                            CellOffset::new(2, 0, 0),
                            MechanicalSample {
                                kind: MechanicalSampleKind::Piston,
                                current_value: 0.0,
                                target_value: 0.0,
                            },
                        ),
                    ]),
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "wasm processor mechanical actions should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(
            output.effects,
            vec![
                ScriptEffect::SetMotorSpeed {
                    offset: CellOffset::new(1, 0, 0),
                    rpm: 32.5,
                },
                ScriptEffect::SetPistonTarget {
                    offset: CellOffset::new(2, 0, 0),
                    position: 3.0,
                },
            ]
        );
    }

    #[test]
    fn wasm_runtime_exposes_thruster_and_orbit_capabilities() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 2, y: 1, z: -3 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(66),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Wasm, "thruster.set_power"),
                    script_module_wasm(
                        pos,
                        concat!(
                            "(module\n",
                            "  (import \"cosmos:processor/thruster\" \"set-power\" (func $thruster_set_power (param f32)))\n",
                            "  (import \"cosmos:processor/orbit\" \"current\" (func $orbit_current (param i32)))\n",
                            "  (import \"cosmos:processor/orbit\" \"hohmann\" (func $orbit_hohmann (param f64 i32)))\n",
                            "  (import \"cosmos:processor/orbit\" \"circularize\" (func $orbit_circularize (result f64)))\n",
                            "  (memory (export \"memory\") 1)\n",
                            "  (func (export \"cosmos:processor/guest#tick\")\n",
                            "    f32.const 0.75\n",
                            "    call $thruster_set_power\n",
                            "    i32.const 0\n",
                            "    call $orbit_current\n",
                            "    f64.const 12000\n",
                            "    i32.const 64\n",
                            "    call $orbit_hohmann\n",
                            "    call $orbit_circularize\n",
                            "    f64.const 0\n",
                            "    f64.eq\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end)\n",
                            ")",
                        ),
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(66)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(66),
                ScriptTickContext {
                    thruster_sample: Some(ThrusterSample {
                        current_power: 0.0,
                        target_power: 0.0,
                    }),
                    orbit_sample: Some(OrbitContextSample {
                        orbit: KeplerOrbit {
                            semi_major_axis: 7000.0,
                            eccentricity: 0.1,
                            inclination: 0.2,
                            longitude_ascending: 0.3,
                            argument_periapsis: 0.4,
                            mean_anomaly_epoch: 0.5,
                        },
                        current_radius: 6800.0,
                        mu: 398600.4418,
                    }),
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "wasm processor thruster and orbit should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(
            output.effects,
            vec![ScriptEffect::SetThrusterPower { power: 0.75 }]
        );
    }

    #[test]
    fn python_runtime_exposes_sensor_temperature() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 19, y: 3, z: 4 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(45),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    display.print(str(sensor.temperature()))\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(45)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(45),
                ScriptTickContext {
                    tick: 12,
                    processor_temperature_kelvin: 333,
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "python processor temperature should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(output.effects, vec![ScriptEffect::Print("333".to_owned())]);
    }

    #[test]
    fn wasm_runtime_exposes_sensor_temperature() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 20, y: 3, z: 4 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(46),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Wasm, "sensor.temperature"),
                    script_module_wasm(
                        pos,
                        concat!(
                            "(module\n",
                            "  (import \"cosmos:processor/sensor\" \"temperature\" (func $temperature (result i32)))\n",
                            "  (import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
                            "  (memory (export \"memory\") 1)\n",
                            "  (data (i32.const 0) \"333\")\n",
                            "  (func (export \"cosmos:processor/guest#tick\")\n",
                            "    call $temperature\n",
                            "    i32.const 333\n",
                            "    i32.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    i32.const 0\n",
                            "    i32.const 3\n",
                            "    call $display_print)\n",
                            ")",
                        ),
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(46)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(46),
                ScriptTickContext {
                    tick: 12,
                    processor_temperature_kelvin: 333,
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "wasm processor temperature should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(output.effects, vec![ScriptEffect::Print("333".to_owned())]);
    }

    #[test]
    fn python_runtime_exposes_creature_query_helpers() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 21, y: 3, z: 4 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(47),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    display.print(sensor.creature_type(7))\n    display.print(str(sensor.creature_health(7)))\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(47)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(47),
                ScriptTickContext {
                    tick: 12,
                    creature_samples: vec![CreatureSensorSample {
                        id: 7,
                        species_name: "sunscale".to_owned(),
                        pos: WorldPos { x: 20, y: 3, z: 4 },
                        health_percent: 91,
                        hostile: true,
                    }],
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "python creature query helpers should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(
            output.effects,
            vec![
                ScriptEffect::Print("sunscale".to_owned()),
                ScriptEffect::Print("91".to_owned()),
            ]
        );
    }

    #[test]
    fn python_runtime_filters_creatures_by_range() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos {
            x: 10,
            y: 20,
            z: 30,
        };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(48),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    creatures = sensor.creatures(5)\n    display.print(str(len(creatures)))\n    first = creatures[0]\n    px, py, pz = first['pos']\n    display.print(first['type'])\n    display.print(f'{px},{py},{pz}')\n    display.print(str(first['health']))\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(48)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(48),
                ScriptTickContext {
                    tick: 12,
                    creature_samples: vec![
                        CreatureSensorSample {
                            id: 9,
                            species_name: "sunscale".to_owned(),
                            pos: WorldPos {
                                x: 14,
                                y: 20,
                                z: 30,
                            },
                            health_percent: 91,
                            hostile: true,
                        },
                        CreatureSensorSample {
                            id: 4,
                            species_name: "void_elk".to_owned(),
                            pos: WorldPos {
                                x: 10,
                                y: 20,
                                z: 33,
                            },
                            health_percent: 76,
                            hostile: false,
                        },
                        CreatureSensorSample {
                            id: 12,
                            species_name: "storm_mite".to_owned(),
                            pos: WorldPos {
                                x: 20,
                                y: 20,
                                z: 30,
                            },
                            health_percent: 65,
                            hostile: true,
                        },
                    ],
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "python creature range query should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(
            output.effects,
            vec![
                ScriptEffect::Print("2".to_owned()),
                ScriptEffect::Print("void_elk".to_owned()),
                ScriptEffect::Print("10,20,33".to_owned()),
                ScriptEffect::Print("76".to_owned()),
            ]
        );
    }

    #[test]
    fn python_runtime_targets_specific_creature() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 8, y: 1, z: 2 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(49),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    weapon.target_creature(7)\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(49)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(49),
                ScriptTickContext {
                    creature_samples: vec![CreatureSensorSample {
                        id: 7,
                        species_name: "sunscale".to_owned(),
                        pos: WorldPos { x: 9, y: 1, z: 2 },
                        health_percent: 88,
                        hostile: true,
                    }],
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!("python creature targeting should succeed: {:?}", results[0]);
        };
        assert_eq!(output.effects, vec![ScriptEffect::TargetCreature { id: 7 }]);
    }

    #[test]
    fn python_runtime_fires_weapon_after_targeting_creature() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 18, y: 4, z: 2 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(54),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    weapon.target_creature(7)\n    weapon.fire()\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(54)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(54),
                ScriptTickContext {
                    creature_samples: vec![CreatureSensorSample {
                        id: 7,
                        species_name: "sunscale".to_owned(),
                        pos: WorldPos { x: 19, y: 4, z: 2 },
                        health_percent: 88,
                        hostile: true,
                    }],
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!("python weapon fire should succeed: {:?}", results[0]);
        };
        assert_eq!(
            output.effects,
            vec![
                ScriptEffect::TargetCreature { id: 7 },
                ScriptEffect::FireWeapon
            ]
        );
    }

    #[test]
    fn python_runtime_targets_nearest_hostile_creature() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 30, y: 5, z: 1 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(50),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    weapon.target_nearest_creature(8)\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(50)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(50),
                ScriptTickContext {
                    creature_samples: vec![
                        CreatureSensorSample {
                            id: 4,
                            species_name: "grazer".to_owned(),
                            pos: WorldPos { x: 31, y: 5, z: 1 },
                            health_percent: 100,
                            hostile: false,
                        },
                        CreatureSensorSample {
                            id: 9,
                            species_name: "wolf".to_owned(),
                            pos: WorldPos { x: 34, y: 5, z: 1 },
                            health_percent: 100,
                            hostile: true,
                        },
                        CreatureSensorSample {
                            id: 5,
                            species_name: "boar".to_owned(),
                            pos: WorldPos { x: 32, y: 5, z: 1 },
                            health_percent: 100,
                            hostile: true,
                        },
                    ],
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "python nearest hostile creature targeting should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(output.effects, vec![ScriptEffect::TargetCreature { id: 5 }]);
    }

    #[test]
    fn wasm_runtime_targets_specific_creature() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 9, y: 2, z: 3 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(51),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Wasm, "weapon.target_creature"),
                    script_module_wasm(
                        pos,
                        concat!(
                            "(module\n",
                            "  (import \"cosmos:processor/weapon\" \"target-creature\" (func $target_creature (param i64)))\n",
                            "  (func (export \"cosmos:processor/guest#tick\")\n",
                            "    i64.const 7\n",
                            "    call $target_creature)\n",
                            ")",
                        ),
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(51)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(51),
                ScriptTickContext {
                    creature_samples: vec![CreatureSensorSample {
                        id: 7,
                        species_name: "boar".to_owned(),
                        pos: WorldPos { x: 10, y: 2, z: 3 },
                        health_percent: 100,
                        hostile: true,
                    }],
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!("wasm creature targeting should succeed: {:?}", results[0]);
        };
        assert_eq!(output.effects, vec![ScriptEffect::TargetCreature { id: 7 }]);
    }

    #[test]
    fn wasm_runtime_fires_weapon_after_targeting_creature() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 14, y: 3, z: 5 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(55),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Wasm, "weapon.fire"),
                    script_module_wasm(
                        pos,
                        concat!(
                            "(module\n",
                            "  (import \"cosmos:processor/weapon\" \"target-creature\" (func $target_creature (param i64)))\n",
                            "  (import \"cosmos:processor/weapon\" \"fire\" (func $fire))\n",
                            "  (func (export \"cosmos:processor/guest#tick\")\n",
                            "    i64.const 7\n",
                            "    call $target_creature\n",
                            "    call $fire)\n",
                            ")",
                        ),
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(55)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(55),
                ScriptTickContext {
                    creature_samples: vec![CreatureSensorSample {
                        id: 7,
                        species_name: "boar".to_owned(),
                        pos: WorldPos { x: 15, y: 3, z: 5 },
                        health_percent: 100,
                        hostile: true,
                    }],
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!("wasm weapon fire should succeed: {:?}", results[0]);
        };
        assert_eq!(
            output.effects,
            vec![
                ScriptEffect::TargetCreature { id: 7 },
                ScriptEffect::FireWeapon
            ]
        );
    }

    #[test]
    fn wasm_runtime_targets_nearest_hostile_creature() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 40, y: 2, z: 1 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(52),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Wasm, "weapon.target_nearest_creature"),
                    script_module_wasm(
                        pos,
                        concat!(
                            "(module\n",
                            "  (import \"cosmos:processor/weapon\" \"target-nearest-creature\" (func $target_nearest_creature (param i64)))\n",
                            "  (func (export \"cosmos:processor/guest#tick\")\n",
                            "    i64.const 8\n",
                            "    call $target_nearest_creature)\n",
                            ")",
                        ),
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(52)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(52),
                ScriptTickContext {
                    creature_samples: vec![
                        CreatureSensorSample {
                            id: 4,
                            species_name: "grazer".to_owned(),
                            pos: WorldPos { x: 41, y: 2, z: 1 },
                            health_percent: 100,
                            hostile: false,
                        },
                        CreatureSensorSample {
                            id: 9,
                            species_name: "wolf".to_owned(),
                            pos: WorldPos { x: 44, y: 2, z: 1 },
                            health_percent: 100,
                            hostile: true,
                        },
                        CreatureSensorSample {
                            id: 5,
                            species_name: "boar".to_owned(),
                            pos: WorldPos { x: 42, y: 2, z: 1 },
                            health_percent: 100,
                            hostile: true,
                        },
                    ],
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "wasm nearest hostile creature targeting should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(output.effects, vec![ScriptEffect::TargetCreature { id: 5 }]);
    }

    #[test]
    fn wasm_runtime_exposes_creature_health() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 22, y: 2, z: 1 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(53),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Wasm, "sensor.creature_health"),
                    script_module_wasm(
                        pos,
                        concat!(
                            "(module\n",
                            "  (import \"cosmos:processor/sensor\" \"creature-health\" (func $creature_health (param i64) (result i32)))\n",
                            "  (import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
                            "  (memory (export \"memory\") 1)\n",
                            "  (data (i32.const 0) \"91\")\n",
                            "  (func (export \"cosmos:processor/guest#tick\")\n",
                            "    i64.const 7\n",
                            "    call $creature_health\n",
                            "    i32.const 91\n",
                            "    i32.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    i32.const 0\n",
                            "    i32.const 2\n",
                            "    call $display_print)\n",
                            ")",
                        ),
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(53)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(53),
                ScriptTickContext {
                    creature_samples: vec![CreatureSensorSample {
                        id: 7,
                        species_name: "wolf".to_owned(),
                        pos: WorldPos { x: 23, y: 2, z: 1 },
                        health_percent: 91,
                        hostile: true,
                    }],
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!("wasm creature health should succeed: {:?}", results[0]);
        };
        assert_eq!(output.effects, vec![ScriptEffect::Print("91".to_owned())]);
    }

    #[test]
    fn python_runtime_matches_wasm_shared_capability_semantics() {
        let pos = WorldPos { x: 6, y: 7, z: 8 };
        assert_shared_capability_semantics(ProcessorInstance::new(
            ProcessorId(25),
            pos,
            ComputeChip::SiliconControl,
            script_source(
                pos,
                ScriptLanguage::Python,
                "def tick():\n    if sensor.voxel(1, 0, 0) == 7:\n        builder.remove(1, 0, 0)\n    if signal.read(2, 0, 0, 3) == 9:\n        signal.write(0, 0, 1, 4, 3)\n    if machine.status(3, 0, 0) == -2 and machine.progress(3, 0, 0) == 123:\n        robot.move(0, 0, 1)\n    if power.supply(4, 0, 0) == 500 and power.demand(4, 0, 0) == 750 and power.satisfaction(4, 0, 0) == 666:\n        display.print('shared-ok')\n",
            ),
            script_module_python(pos),
        ));
    }

    #[test]
    fn wasm_runtime_matches_python_shared_capability_semantics() {
        let pos = WorldPos { x: 16, y: 7, z: 8 };
        assert_shared_capability_semantics(ProcessorInstance::new(
            ProcessorId(26),
            pos,
            ComputeChip::SiliconControl,
            script_source(pos, ScriptLanguage::Wasm, "shared capability parity"),
            script_module_wasm(
                pos,
                concat!(
                    "(module\n",
                    "  (import \"cosmos:processor/sensor\" \"voxel\" (func $sensor_voxel (param i32 i32 i32) (result i32)))\n",
                    "  (import \"cosmos:processor/builder\" \"remove\" (func $builder_remove (param i32 i32 i32)))\n",
                    "  (import \"cosmos:processor/signal\" \"read\" (func $signal_read (param i32 i32 i32 i32) (result i32)))\n",
                    "  (import \"cosmos:processor/signal\" \"write\" (func $signal_write (param i32 i32 i32 i32 i32)))\n",
                    "  (import \"cosmos:processor/machine\" \"status\" (func $machine_status (param i32 i32 i32) (result i32)))\n",
                    "  (import \"cosmos:processor/machine\" \"progress\" (func $machine_progress (param i32 i32 i32) (result i32)))\n",
                    "  (import \"cosmos:processor/robot\" \"move-by\" (func $robot_move (param i32 i32 i32)))\n",
                    "  (import \"cosmos:processor/power\" \"supply\" (func $power_supply (param i32 i32 i32) (result i32)))\n",
                    "  (import \"cosmos:processor/power\" \"demand\" (func $power_demand (param i32 i32 i32) (result i32)))\n",
                    "  (import \"cosmos:processor/power\" \"satisfaction\" (func $power_satisfaction (param i32 i32 i32) (result i32)))\n",
                    "  (import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
                    "  (memory (export \"memory\") 1)\n",
                    "  (data (i32.const 0) \"shared-ok\")\n",
                    "  (func (export \"cosmos:processor/guest#tick\")\n",
                    "    i32.const 1\n",
                    "    i32.const 0\n",
                    "    i32.const 0\n",
                    "    call $sensor_voxel\n",
                    "    i32.const 7\n",
                    "    i32.eq\n",
                    "    if\n",
                    "      i32.const 1\n",
                    "      i32.const 0\n",
                    "      i32.const 0\n",
                    "      call $builder_remove\n",
                    "    end\n",
                    "    i32.const 2\n",
                    "    i32.const 0\n",
                    "    i32.const 0\n",
                    "    i32.const 3\n",
                    "    call $signal_read\n",
                    "    i32.const 9\n",
                    "    i32.eq\n",
                    "    if\n",
                    "      i32.const 0\n",
                    "      i32.const 0\n",
                    "      i32.const 1\n",
                    "      i32.const 4\n",
                    "      i32.const 3\n",
                    "      call $signal_write\n",
                    "    end\n",
                    "    i32.const 3\n",
                    "    i32.const 0\n",
                    "    i32.const 0\n",
                    "    call $machine_status\n",
                    "    i32.const -2\n",
                    "    i32.eq\n",
                    "    i32.const 3\n",
                    "    i32.const 0\n",
                    "    i32.const 0\n",
                    "    call $machine_progress\n",
                    "    i32.const 123\n",
                    "    i32.eq\n",
                    "    i32.and\n",
                    "    if\n",
                    "      i32.const 0\n",
                    "      i32.const 0\n",
                    "      i32.const 1\n",
                    "      call $robot_move\n",
                    "    end\n",
                    "    i32.const 4\n",
                    "    i32.const 0\n",
                    "    i32.const 0\n",
                    "    call $power_supply\n",
                    "    i32.const 500\n",
                    "    i32.eq\n",
                    "    i32.const 4\n",
                    "    i32.const 0\n",
                    "    i32.const 0\n",
                    "    call $power_demand\n",
                    "    i32.const 750\n",
                    "    i32.eq\n",
                    "    i32.and\n",
                    "    i32.const 4\n",
                    "    i32.const 0\n",
                    "    i32.const 0\n",
                    "    call $power_satisfaction\n",
                    "    i32.const 666\n",
                    "    i32.eq\n",
                    "    i32.and\n",
                    "    if\n",
                    "      i32.const 0\n",
                    "      i32.const 9\n",
                    "      call $display_print\n",
                    "    end)\n",
                    ")",
                ),
            ),
        ));
    }

    #[test]
    fn python_runtime_reads_and_sets_machine_recipe() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 8, y: 4, z: 2 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(56),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    display.print(machine.recipe(1, 0, 0))\n    machine.set_recipe(1, 0, 0, 'iron_ingot')\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(56)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(56),
                ScriptTickContext {
                    machine_recipe_names: FxHashMap::from_iter([(
                        CellOffset::new(1, 0, 0),
                        "steam_water".to_owned(),
                    )]),
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!(
                "python machine recipe access should succeed: {:?}",
                results[0]
            );
        };
        assert_eq!(
            output.effects,
            vec![
                ScriptEffect::Print("steam_water".to_owned()),
                ScriptEffect::SetMachineRecipe {
                    offset: CellOffset::new(1, 0, 0),
                    recipe_name: "iron_ingot".to_owned(),
                },
            ]
        );
    }

    #[test]
    fn python_runtime_yields_and_resumes_radio_recv() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 11, y: 4, z: 2 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(57),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    data = radio.recv(7)\n    if data == b'ping':\n        display.print('ping')\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(57)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());

        let first_results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(57),
                ScriptTickContext {
                    tick: 1,
                    ..ScriptTickContext::default()
                },
            )]),
        );
        let ScriptTickResult::Pending(first_output) = &first_results[0] else {
            panic!(
                "python radio.recv should yield pending: {:?}",
                first_results[0]
            );
        };
        assert!(first_output.effects.is_empty());

        let second_results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(57),
                ScriptTickContext {
                    tick: 2,
                    radio_messages: FxHashMap::from_iter([(
                        7,
                        VecDeque::from_iter([b"ping".to_vec()]),
                    )]),
                    ..ScriptTickContext::default()
                },
            )]),
        );
        let ScriptTickResult::Output(second_output) = &second_results[0] else {
            panic!(
                "python radio.recv should resume to completion: {:?}",
                second_results[0]
            );
        };
        assert_eq!(
            second_output.effects,
            vec![
                ScriptEffect::RadioConsume { channel: 7 },
                ScriptEffect::Print("ping".to_owned()),
            ]
        );
    }

    #[test]
    fn python_runtime_yields_and_resumes_disk_read() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 12, y: 4, z: 2 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(58),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    data = disk.read(9)\n    if data == b'ore':\n        display.print('ore')\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(58)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());

        let first_results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(58),
                ScriptTickContext {
                    tick: 1,
                    ..ScriptTickContext::default()
                },
            )]),
        );
        let ScriptTickResult::Pending(first_output) = &first_results[0] else {
            panic!(
                "python disk.read should yield pending: {:?}",
                first_results[0]
            );
        };
        assert!(first_output.effects.is_empty());

        let second_results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(58),
                ScriptTickContext {
                    tick: 2,
                    disk_pages: FxHashMap::from_iter([(9, b"ore".to_vec())]),
                    ..ScriptTickContext::default()
                },
            )]),
        );
        let ScriptTickResult::Output(second_output) = &second_results[0] else {
            panic!(
                "python disk.read should resume to completion: {:?}",
                second_results[0]
            );
        };
        assert_eq!(
            second_output.effects,
            vec![ScriptEffect::Print("ore".to_owned())]
        );
    }

    #[test]
    fn wasm_runtime_exposes_radio_and_disk_capabilities() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 13, y: 4, z: 2 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(59),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(pos, ScriptLanguage::Wasm, "radio/disk"),
                    script_module_wasm(
                        pos,
                        concat!(
                            "(module\n",
                            "  (import \"cosmos:processor/radio\" \"send\" (func $radio_send (param i32 i32 i32)))\n",
                            "  (import \"cosmos:processor/radio\" \"recv\" (func $radio_recv (param i32 i32)))\n",
                            "  (import \"cosmos:processor/disk\" \"read\" (func $disk_read (param i64 i32)))\n",
                            "  (import \"cosmos:processor/disk\" \"write\" (func $disk_write (param i64 i32 i32)))\n",
                            "  (memory (export \"memory\") 1)\n",
                            "  (global $heap (mut i32) (i32.const 64))\n",
                            "  (func (export \"cabi_realloc\") (param i32 i32 i32 i32) (result i32)\n",
                            "    (local $ptr i32)\n",
                            "    global.get $heap\n",
                            "    local.set $ptr\n",
                            "    local.get $ptr\n",
                            "    local.get 3\n",
                            "    i32.add\n",
                            "    global.set $heap\n",
                            "    local.get $ptr)\n",
                            "  (data (i32.const 0) \"tx\")\n",
                            "  (func (export \"cosmos:processor/guest#tick\")\n",
                            "    (local $radio_ptr i32)\n",
                            "    (local $disk_ptr i32)\n",
                            "    i32.const 4\n",
                            "    i32.const 0\n",
                            "    i32.const 2\n",
                            "    call $radio_send\n",
                            "    i64.const 9\n",
                            "    i32.const 0\n",
                            "    i32.const 2\n",
                            "    call $disk_write\n",
                            "    i32.const 4\n",
                            "    i32.const 16\n",
                            "    call $radio_recv\n",
                            "    i32.const 16\n",
                            "    i32.load\n",
                            "    local.set $radio_ptr\n",
                            "    i32.const 20\n",
                            "    i32.load\n",
                            "    i32.const 2\n",
                            "    i32.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    local.get $radio_ptr\n",
                            "    i32.load8_u\n",
                            "    i32.const 114\n",
                            "    i32.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    local.get $radio_ptr\n",
                            "    i32.load8_u offset=1\n",
                            "    i32.const 120\n",
                            "    i32.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    i64.const 9\n",
                            "    i32.const 24\n",
                            "    call $disk_read\n",
                            "    i32.const 24\n",
                            "    i32.load\n",
                            "    local.set $disk_ptr\n",
                            "    i32.const 28\n",
                            "    i32.load\n",
                            "    i32.const 2\n",
                            "    i32.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    local.get $disk_ptr\n",
                            "    i32.load8_u\n",
                            "    i32.const 116\n",
                            "    i32.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end\n",
                            "    local.get $disk_ptr\n",
                            "    i32.load8_u offset=1\n",
                            "    i32.const 120\n",
                            "    i32.ne\n",
                            "    if\n",
                            "      unreachable\n",
                            "    end)\n",
                            ")",
                        ),
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(59)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(59),
                ScriptTickContext {
                    radio_messages: FxHashMap::from_iter([(
                        4,
                        VecDeque::from_iter([b"rx".to_vec()]),
                    )]),
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Output(output) = &results[0] else {
            panic!("wasm radio/disk access should succeed: {:?}", results[0]);
        };
        assert_eq!(
            output.effects,
            vec![
                ScriptEffect::RadioSend {
                    channel: 4,
                    data: b"tx".to_vec(),
                },
                ScriptEffect::DiskWrite {
                    addr: 9,
                    data: b"tx".to_vec(),
                },
                ScriptEffect::RadioConsume { channel: 4 },
            ]
        );
    }

    #[test]
    fn sensor_distance_ahead_returns_first_solid_step_or_negative_one() {
        let origin = WorldPos { x: 0, y: 0, z: 0 };
        let hit = sensor_distance_ahead(origin, Direction::PosZ, 6, |sample| {
            if sample == (WorldPos { x: 0, y: 0, z: 3 }) {
                7
            } else {
                0
            }
        });
        assert_eq!(hit, 3);

        let miss = sensor_distance_ahead(origin, Direction::PosX, 4, |_| 0);
        assert_eq!(miss, -1);
    }

    #[test]
    fn sensor_access_outside_sampled_radius_traps_and_stops_processor() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 0, y: 0, z: 0 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(9),
                    pos,
                    ComputeChip::StoneLogic,
                    script_source(pos, ScriptLanguage::Wasm, "sensor.voxel"),
                    script_module_wasm(
                        pos,
                        r#"(module
                            (import "cosmos:processor/sensor" "voxel" (func $sensor_voxel (param i32 i32 i32) (result i32)))
                            (func (export "cosmos:processor/guest#tick")
                                i32.const 17
                                i32.const 0
                                i32.const 0
                                call $sensor_voxel
                                drop)
                        )"#,
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(9)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(9),
                ScriptTickContext {
                    tick: 1,
                    sensed_voxels: FxHashMap::default(),
                    ..ScriptTickContext::default()
                },
            )]),
        );
        assert!(matches!(results[0], ScriptTickResult::Trap(_)));
        assert!(!runtime.is_running(ProcessorId(9)));
    }

    #[test]
    fn wasm_budget_exhaustion_traps_and_stops_processor() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 7, y: 0, z: 0 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(20),
                    pos,
                    ComputeChip::StoneLogic,
                    script_source(pos, ScriptLanguage::Wasm, "loop forever"),
                    script_module_wasm(
                        pos,
                        concat!(
                            "(module\n",
                            "  (func (export \"cosmos:processor/guest#tick\")\n",
                            "    (loop\n",
                            "      br 0)))",
                        ),
                    ),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(20)).expect("start processor");
        let results = runtime.tick(
            &FxHashMap::from_iter([(
                ProcessorId(20),
                ScriptRuntimeBudget {
                    granted_fuel_per_tick: 1,
                    throttled: true,
                },
            )]),
            FxHashMap::from_iter([(
                ProcessorId(20),
                ScriptTickContext {
                    tick: 1,
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Trap(error) = &results[0] else {
            panic!("wasm budget exhaustion should trap: {:?}", results[0]);
        };
        assert!(error.error.contains("all fuel consumed"));
        assert!(!runtime.is_running(ProcessorId(20)));
    }

    #[test]
    fn python_budget_timeout_traps_and_stops_processor() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 8, y: 0, z: 0 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(21),
                    pos,
                    ComputeChip::StoneLogic,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    while True:\n        pass\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(21)).expect("start processor");
        let results = runtime.tick(
            &FxHashMap::from_iter([(
                ProcessorId(21),
                ScriptRuntimeBudget {
                    granted_fuel_per_tick: 1,
                    throttled: true,
                },
            )]),
            FxHashMap::from_iter([(
                ProcessorId(21),
                ScriptTickContext {
                    tick: 1,
                    sensed_voxels: FxHashMap::default(),
                    ..ScriptTickContext::default()
                },
            )]),
        );
        assert!(matches!(results[0], ScriptTickResult::Trap(_)));
        assert!(!runtime.is_running(ProcessorId(21)));
    }

    #[test]
    fn python_budget_timeout_gives_interactive_scripts_headroom() {
        let timeout = python_budget_timeout(ScriptRuntimeBudget {
            granted_fuel_per_tick: ComputeChip::SiliconControl.quota().fuel_per_tick,
            throttled: false,
        });

        assert!(timeout >= Duration::from_millis(50));
    }

    #[test]
    fn python_import_os_is_rejected_during_load() {
        assert_python_load_error(
            "import os\n\ndef tick():\n    return 0\n",
            "No module named 'os'",
        );
    }

    #[test]
    fn python_import_socket_is_rejected_during_load() {
        assert_python_load_error(
            "import socket\n\ndef tick():\n    return 0\n",
            "No module named 'socket'",
        );
    }

    #[test]
    fn python_builder_range_violation_traps_and_stops_processor() {
        let validator = ScriptValidator::new().expect("validator");
        let mut runtime = ScriptRuntime::new(validator.engine().clone());
        let pos = WorldPos { x: 10, y: 0, z: 0 };
        runtime
            .validate_and_upsert(
                &validator,
                ProcessorInstance::new(
                    ProcessorId(23),
                    pos,
                    ComputeChip::SiliconControl,
                    script_source(
                        pos,
                        ScriptLanguage::Python,
                        "def tick():\n    builder.place(99, 0, 0, 1)\n",
                    ),
                    script_module_python(pos),
                ),
            )
            .expect("upsert processor");
        runtime.start(ProcessorId(23)).expect("start processor");
        let budgets = runtime.allocated_budgets(GlobalScriptBudget::default());
        let results = runtime.tick(
            &budgets,
            FxHashMap::from_iter([(
                ProcessorId(23),
                ScriptTickContext {
                    tick: 1,
                    ..ScriptTickContext::default()
                },
            )]),
        );

        let ScriptTickResult::Trap(error) = &results[0] else {
            panic!(
                "python builder range violation should trap: {:?}",
                results[0]
            );
        };
        assert!(
            error
                .error
                .contains("builder.place offset 99 exceeds allowed range 8")
        );
        assert!(!runtime.is_running(ProcessorId(23)));
    }
}
