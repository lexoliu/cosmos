use std::collections::VecDeque;

use anyhow::{Context, anyhow, bail};
use rustc_hash::FxHashMap;

use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::script::ScriptLanguage;
use cosmos_core::signal::{SignalChannel, SignalStrength};
use cosmos_core::voxel::MaterialId;
use cosmos_physics::KeplerOrbit;

use crate::api::{
    CellOffset, CreatureInfo, HohmannPlan, MachineStatus, OrbitElements, RadarContact,
    ScriptLogLevel, ScriptVec3,
};
use crate::quota::{ComputeChip, ScriptQuota};
use crate::rng::ScriptRng;
use crate::script::{ScriptModule, ScriptSource};

/// Maximum voxel radius a processor script can sense (stays within loaded chunk guarantees).
pub const SCRIPT_SENSOR_RANGE: i16 = 16;
const _: () = assert!(SCRIPT_SENSOR_RANGE < 17);

/// Maximum voxel radius a processor script can actuate.
pub const SCRIPT_ACTION_RANGE: i16 = 8;

/// Unique identifier for a processor block instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProcessorId(pub u64);

/// Immutable processor configuration installed in the script runtime.
#[derive(Debug, Clone)]
pub struct ProcessorInstance {
    /// Processor identifier.
    pub id: ProcessorId,
    /// Processor world voxel position.
    pub pos: WorldPos,
    /// Installed compute chip tier.
    pub chip: ComputeChip,
    /// Resource quota derived from `chip` (or overridden for testing).
    pub quota: ScriptQuota,
    /// Player-authored source payload.
    pub source: ScriptSource,
    /// Compiled module descriptor (Wasm component bytes for Wasm, `None` for Python).
    pub module: ScriptModule,
}

impl ProcessorInstance {
    /// Constructs a new processor instance validating matching coordinates and language.
    ///
    /// # Panics
    /// Panics if `source` / `module` coordinates or languages do not match `pos` / each other, or
    /// if `wasm_bytes` presence disagrees with `language`.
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

/// Deterministic side effect emitted by a script during a completed tick.
#[derive(Debug, Clone, PartialEq)]
pub enum ScriptEffect {
    /// `display.print(message)`
    Print(String),
    /// `display.clear()`
    DisplayClear,
    /// `display.pixel(x, y, rgba)`
    DisplayPixel {
        /// Horizontal pixel coordinate.
        x: u32,
        /// Vertical pixel coordinate.
        y: u32,
        /// Packed RGBA8 color.
        rgba: u32,
    },
    /// `system.log(level, message)`
    Log {
        /// Severity level.
        level: ScriptLogLevel,
        /// Log message.
        message: String,
    },
    /// `actuator.builder_place(dx, dy, dz, material_id)`
    PlaceVoxel {
        /// Relative voxel offset.
        offset: CellOffset,
        /// Material to place.
        material: MaterialId,
    },
    /// `actuator.builder_remove(dx, dy, dz)`
    RemoveVoxel {
        /// Relative voxel offset.
        offset: CellOffset,
    },
    /// `actuator.weapon_target_creature` / `actuator.weapon_target_nearest_creature`
    TargetCreature {
        /// Target creature ID.
        id: u64,
    },
    /// `actuator.weapon_fire()`
    FireWeapon,
    /// `machine_io.set_recipe(dx, dy, dz, recipe_name)`
    SetMachineRecipe {
        /// Relative voxel offset.
        offset: CellOffset,
        /// Recipe key.
        recipe_name: String,
    },
    /// `agri.harvest(dx, dy, dz)`
    AgricultureHarvest {
        /// Relative voxel offset.
        offset: CellOffset,
    },
    /// `agri.plant(dx, dy, dz, seed_id)`
    AgriculturePlant {
        /// Relative voxel offset.
        offset: CellOffset,
        /// Seed material ID.
        seed_material: MaterialId,
    },
    /// `agri.fertilize(dx, dy, dz)`
    AgricultureFertilize {
        /// Relative voxel offset.
        offset: CellOffset,
    },
    /// `actuator.motor_set_angular_velocity(dx, dy, dz, rad_per_s)`
    SetMotorAngularVelocity {
        /// Relative voxel offset.
        offset: CellOffset,
        /// Target angular velocity in `rad/s`.
        rad_per_s: f32,
    },
    /// `actuator.piston_set_target(dx, dy, dz, extension_m)`
    SetPistonTarget {
        /// Relative voxel offset.
        offset: CellOffset,
        /// Target extension in metres.
        extension_m: f32,
    },
    /// `actuator.hinge_set_angle(dx, dy, dz, angle_rad)`
    SetHingeAngle {
        /// Relative voxel offset.
        offset: CellOffset,
        /// Target hinge angle in radians.
        angle_rad: f32,
    },
    /// `actuator.thruster_set_power(fraction)`
    SetThrusterPower {
        /// Throttle fraction (`0.0..=1.0`).
        fraction: f32,
    },
    /// `radio.send(channel, payload)`
    RadioSend {
        /// Radio channel (`0..=255`).
        channel: u8,
        /// Raw payload bytes.
        payload: Vec<u8>,
    },
    /// Emitted when `radio.recv(channel)` dequeues a message.
    RadioConsume {
        /// Radio channel (`0..=255`).
        channel: u8,
    },
    /// `disk.write(addr, data)`
    DiskWrite {
        /// Processor-local page address (`u32`).
        addr: u32,
        /// Page payload bytes.
        data: Vec<u8>,
    },
    /// `logistics_io.container_insert(dx, dy, dz, material_id, count)`
    ContainerInsert {
        /// Relative voxel offset.
        offset: CellOffset,
        /// Material ID.
        material: MaterialId,
        /// Actual count inserted.
        count: u16,
    },
    /// `logistics_io.container_extract(dx, dy, dz, material_id, count)`
    ContainerExtract {
        /// Relative voxel offset.
        offset: CellOffset,
        /// Material ID.
        material: MaterialId,
        /// Actual count extracted.
        count: u16,
    },
    /// `logistics_io.sorter_set_filter(dx, dy, dz, material_id)`
    SorterSetFilter {
        /// Relative voxel offset.
        offset: CellOffset,
        /// Filter material ID.
        material: MaterialId,
    },
    /// `signal_io.write(dx, dy, dz, channel, value)`
    SignalWrite {
        /// Relative voxel offset.
        offset: CellOffset,
        /// Signal channel (`0..=15`).
        channel: SignalChannel,
        /// Signal strength (`0..=15`).
        value: SignalStrength,
    },
}

impl ScriptEffect {
    /// Returns `true` if this effect represents state-changing actuator/signal/display output
    /// that classifies a processor as [`crate::quota::ScriptPriority::Active`].
    #[must_use]
    pub const fn is_active_output(&self) -> bool {
        !matches!(self, Self::RadioConsume { .. })
    }
}

/// Lookup key for sampled signal values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SignalSampleKey {
    /// Relative voxel offset.
    pub offset: CellOffset,
    /// Signal channel (`0..=15`).
    pub channel: SignalChannel,
}

/// Creature sample provided in [`ScriptTickContext`].
#[derive(Debug, Clone, PartialEq)]
pub struct CreatureSensorSample {
    /// Creature identifier.
    pub id: u64,
    /// Species identifier key.
    pub species: String,
    /// World voxel position (for deterministic distance queries).
    pub pos: WorldPos,
    /// Health scalar (`f32`).
    pub health: f32,
    /// Whether the creature is hostile (for `weapon_target_nearest_creature`).
    pub hostile: bool,
}

/// Container stack sample provided in [`ScriptTickContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContainerItemSample {
    /// Material ID.
    pub material: MaterialId,
    /// Item count.
    pub count: u16,
}

/// Mechanical block kind provided in [`ScriptTickContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MechanicalSampleKind {
    /// Linear piston.
    Piston,
    /// Rotary motor.
    Motor,
    /// Bounded hinge.
    Hinge,
    /// Continuous 360° rotator.
    Rotator,
}

/// Sampled mechanical block state in SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MechanicalSample {
    /// Mechanical block kind.
    pub kind: MechanicalSampleKind,
    /// Current state (`m`, `rad/s`, or `rad`).
    pub current_value: f32,
    /// Target state (`m`, `rad/s`, or `rad`).
    pub target_value: f32,
}

/// Sampled thruster state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThrusterSample {
    /// Current throttle fraction (`0.0..=1.0`).
    pub current_power: f32,
    /// Target throttle fraction (`0.0..=1.0`).
    pub target_power: f32,
}

/// Sampled orbital mechanics context in SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitContextSample {
    /// Current Keplerian orbital elements (metres, radians).
    pub orbit: KeplerOrbit,
    /// Current orbital radius in metres.
    pub current_radius_m: f64,
    /// Standard gravitational parameter `G * M` in `m^3 / s^2`.
    pub mu: f64,
    /// Dominant body radius in metres (`0.0` when `periapsis_m`/`apoapsis_m` are radii).
    pub body_radius_m: f64,
}

/// Immutable world snapshot passed into a processor for one 20 Hz tick.
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptTickContext {
    /// World deterministic seed for `random` PRNG seeding.
    pub world_seed: u64,
    /// Current simulation tick counter.
    pub tick: u64,
    /// Distance ahead to nearest solid voxel in metres (`-1.0` if clear).
    pub sensor_distance_m: f32,
    /// Processor body velocity in `m/s`.
    pub velocity_m_per_s: ScriptVec3,
    /// Local temperature in kelvin.
    pub temperature_k: f32,
    /// Local atmospheric pressure in pascal.
    pub pressure_pa: f32,
    /// Radar contacts within world view.
    pub radar_contacts: Vec<RadarContact>,
    /// Creatures within world view.
    pub creature_samples: Vec<CreatureSensorSample>,
    /// Sampled solid material IDs around the processor.
    pub sensed_voxels: FxHashMap<CellOffset, MaterialId>,
    /// Sampled soil moisture (`0..1`).
    pub soil_moisture: FxHashMap<CellOffset, f32>,
    /// Sampled soil nutrient (`0..1`).
    pub soil_nutrient: FxHashMap<CellOffset, f32>,
    /// Sampled crop stage (`u8`).
    pub crop_stage: FxHashMap<CellOffset, u8>,
    /// Sampled crop harvestable flag.
    pub crop_harvestable: FxHashMap<CellOffset, bool>,
    /// Sampled container inventories.
    pub container_items: FxHashMap<CellOffset, Vec<ContainerItemSample>>,
    /// Sampled container total item capacities.
    pub container_capacities: FxHashMap<CellOffset, u16>,
    /// Sampled conveyor belt linear speeds in `m/s`.
    pub belt_speeds: FxHashMap<CellOffset, f32>,
    /// Sampled mechanical blocks.
    pub mechanical_samples: FxHashMap<CellOffset, MechanicalSample>,
    /// Sampled ship thruster state (if attached to a ship).
    pub thruster_sample: Option<ThrusterSample>,
    /// Sampled ship orbital context (if attached to a ship).
    pub orbit_sample: Option<OrbitContextSample>,
    /// Sampled 16-channel signal strengths.
    pub signal_values: FxHashMap<SignalSampleKey, SignalStrength>,
    /// Sampled machine statuses.
    pub machine_statuses: FxHashMap<CellOffset, MachineStatus>,
    /// Sampled machine progress (`0.0..=1.0`).
    pub machine_progress: FxHashMap<CellOffset, f32>,
    /// Sampled power network supply in watts.
    pub power_supply_w: FxHashMap<CellOffset, f32>,
    /// Sampled power network demand in watts.
    pub power_demand_w: FxHashMap<CellOffset, f32>,
    /// Sampled power network satisfaction (`0.0..=1.0`).
    pub power_satisfaction: FxHashMap<CellOffset, f32>,
    /// Incoming radio message queues per channel.
    pub radio_messages: FxHashMap<u8, VecDeque<Vec<u8>>>,
    /// Processor-local persistent disk pages.
    pub disk_pages: FxHashMap<u32, Vec<u8>>,
}

impl Default for ScriptTickContext {
    fn default() -> Self {
        Self {
            world_seed: 0,
            tick: 0,
            sensor_distance_m: -1.0,
            velocity_m_per_s: ScriptVec3::default(),
            temperature_k: 293.15,
            pressure_pa: 101_325.0,
            radar_contacts: Vec::new(),
            creature_samples: Vec::new(),
            sensed_voxels: FxHashMap::default(),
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
            signal_values: FxHashMap::default(),
            machine_statuses: FxHashMap::default(),
            machine_progress: FxHashMap::default(),
            power_supply_w: FxHashMap::default(),
            power_demand_w: FxHashMap::default(),
            power_satisfaction: FxHashMap::default(),
            radio_messages: FxHashMap::default(),
            disk_pages: FxHashMap::default(),
        }
    }
}

/// Committed output of a completed processor tick.
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptTickOutput {
    /// Processor identifier.
    pub processor: ProcessorId,
    /// Processor world position.
    pub pos: WorldPos,
    /// Ordered side effects emitted during the tick.
    pub effects: Vec<ScriptEffect>,
}

/// Fault reported when a processor tick traps (quota, OOM, runtime exception, Wasm trap).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptTrap {
    /// Processor identifier.
    pub processor: ProcessorId,
    /// Processor world position.
    pub pos: WorldPos,
    /// Human-readable error diagnostics.
    pub error: String,
    /// Number of traps recorded inside the 60 s (1 200 tick) circuit-breaker window.
    pub recent_trap_count: usize,
    /// `true` when this trap tripped the circuit breaker and halted (`running = false`) the processor.
    pub circuit_breaker_tripped: bool,
}

/// Outcome of executing one processor tick.
#[derive(Debug, Clone, PartialEq)]
pub enum ScriptTickResult {
    /// Tick completed normally; effects are committed.
    Output(ScriptTickOutput),
    /// Tick trapped; uncommitted effects from the aborted tick were discarded.
    Trap(ScriptTrap),
}

/// Single gameplay-semantics layer shared 1:1 by both `Wasmtime` and `RustPython` runtimes.
#[derive(Debug, Clone)]
pub(crate) struct HostBridgeState {
    processor_id: ProcessorId,
    processor_pos: WorldPos,
    tick: u64,
    rng: ScriptRng,
    sensor_distance_m: f32,
    velocity_m_per_s: ScriptVec3,
    temperature_k: f32,
    pressure_pa: f32,
    radar_contacts: Vec<RadarContact>,
    creature_samples: Vec<CreatureSensorSample>,
    sensed_voxels: FxHashMap<CellOffset, MaterialId>,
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
    signal_values: FxHashMap<SignalSampleKey, SignalStrength>,
    machine_statuses: FxHashMap<CellOffset, MachineStatus>,
    machine_progress: FxHashMap<CellOffset, f32>,
    power_supply_w: FxHashMap<CellOffset, f32>,
    power_demand_w: FxHashMap<CellOffset, f32>,
    power_satisfaction: FxHashMap<CellOffset, f32>,
    radio_messages: FxHashMap<u8, VecDeque<Vec<u8>>>,
    /// Persistent committed disk pages (survive aborted ticks; overwritten on commit).
    committed_disk_pages: FxHashMap<u32, Vec<u8>>,
    /// Staged disk pages for the in-progress tick (discarded if the tick traps).
    staged_disk_pages: FxHashMap<u32, Vec<u8>>,
    effects: Vec<ScriptEffect>,
}

impl HostBridgeState {
    #[must_use]
    pub(crate) fn for_instance(instance: &ProcessorInstance) -> Self {
        Self {
            processor_id: instance.id,
            processor_pos: instance.pos,
            tick: 0,
            rng: ScriptRng::from_tick(0, instance.pos, 0),
            sensor_distance_m: -1.0,
            velocity_m_per_s: ScriptVec3::default(),
            temperature_k: 293.15,
            pressure_pa: 101_325.0,
            radar_contacts: Vec::new(),
            creature_samples: Vec::new(),
            sensed_voxels: FxHashMap::default(),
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
            signal_values: FxHashMap::default(),
            machine_statuses: FxHashMap::default(),
            machine_progress: FxHashMap::default(),
            power_supply_w: FxHashMap::default(),
            power_demand_w: FxHashMap::default(),
            power_satisfaction: FxHashMap::default(),
            radio_messages: FxHashMap::default(),
            committed_disk_pages: FxHashMap::default(),
            staged_disk_pages: FxHashMap::default(),
            effects: Vec::new(),
        }
    }

    pub(crate) fn prepare_tick(&mut self, context: &ScriptTickContext) {
        self.tick = context.tick;
        self.rng = ScriptRng::from_tick(context.world_seed, self.processor_pos, context.tick);
        self.sensor_distance_m = context.sensor_distance_m;
        self.velocity_m_per_s = context.velocity_m_per_s;
        self.temperature_k = context.temperature_k;
        self.pressure_pa = context.pressure_pa;
        self.radar_contacts.clone_from(&context.radar_contacts);
        self.creature_samples.clone_from(&context.creature_samples);
        self.sensed_voxels.clone_from(&context.sensed_voxels);
        self.soil_moisture.clone_from(&context.soil_moisture);
        self.soil_nutrient.clone_from(&context.soil_nutrient);
        self.crop_stage.clone_from(&context.crop_stage);
        self.crop_harvestable.clone_from(&context.crop_harvestable);
        self.container_items.clone_from(&context.container_items);
        self.container_capacities
            .clone_from(&context.container_capacities);
        self.belt_speeds.clone_from(&context.belt_speeds);
        self.mechanical_samples
            .clone_from(&context.mechanical_samples);
        self.thruster_sample = context.thruster_sample;
        self.orbit_sample = context.orbit_sample;
        self.signal_values.clone_from(&context.signal_values);
        self.machine_statuses.clone_from(&context.machine_statuses);
        self.machine_progress.clone_from(&context.machine_progress);
        self.power_supply_w.clone_from(&context.power_supply_w);
        self.power_demand_w.clone_from(&context.power_demand_w);
        self.power_satisfaction
            .clone_from(&context.power_satisfaction);
        self.radio_messages.clone_from(&context.radio_messages);
        // Merge incoming context disk pages on top of persistent committed disk pages.
        for (&addr, data) in &context.disk_pages {
            self.committed_disk_pages.insert(addr, data.clone());
        }
        self.staged_disk_pages
            .clone_from(&self.committed_disk_pages);
        self.effects.clear();
    }

    /// Commits staged tick effects and disk writes upon normal tick completion.
    pub(crate) fn commit_output(&mut self) -> ScriptTickOutput {
        self.committed_disk_pages
            .clone_from(&self.staged_disk_pages);
        ScriptTickOutput {
            processor: self.processor_id,
            pos: self.processor_pos,
            effects: std::mem::take(&mut self.effects),
        }
    }

    /// Discards uncommitted effects and staged disk writes upon tick trap.
    pub(crate) fn abort_tick(
        &mut self,
        error: impl Into<String>,
        recent_trap_count: usize,
        circuit_breaker_tripped: bool,
    ) -> ScriptTrap {
        self.effects.clear();
        self.staged_disk_pages
            .clone_from(&self.committed_disk_pages);
        ScriptTrap {
            processor: self.processor_id,
            pos: self.processor_pos,
            error: error.into(),
            recent_trap_count,
            circuit_breaker_tripped,
        }
    }

    // ---- sensor ----

    pub(crate) const fn sensor_distance(&self) -> f32 {
        self.sensor_distance_m
    }

    pub(crate) const fn sensor_gps(&self) -> WorldPos {
        self.processor_pos
    }

    pub(crate) const fn sensor_velocity(&self) -> ScriptVec3 {
        self.velocity_m_per_s
    }

    pub(crate) const fn sensor_temperature(&self) -> f32 {
        self.temperature_k
    }

    pub(crate) const fn sensor_pressure(&self) -> f32 {
        self.pressure_pa
    }

    pub(crate) fn sensor_voxel(&self, dx: i16, dy: i16, dz: i16) -> anyhow::Result<MaterialId> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "sensor.voxel")?;
        self.sensed_voxels
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("sensor.voxel missing sampled offset {offset:?}"))
    }

    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn sensor_radar(&self, range_m: f32) -> anyhow::Result<Vec<RadarContact>> {
        if !range_m.is_finite() || range_m < 0.0 {
            bail!("sensor.radar range_m must be finite and non-negative");
        }
        let range_sq = f64::from(range_m) * f64::from(range_m);
        let origin = self.processor_pos;
        let mut contacts: Vec<RadarContact> = self
            .radar_contacts
            .iter()
            .filter(|contact| {
                let dx = f64::from(contact.pos.x) - origin.x as f64;
                let dy = f64::from(contact.pos.y) - origin.y as f64;
                let dz = f64::from(contact.pos.z) - origin.z as f64;
                dz.mul_add(dz, dx.mul_add(dx, dy * dy)) <= range_sq
            })
            .copied()
            .collect();
        contacts.sort_by_key(|contact| contact.id);
        Ok(contacts)
    }

    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn sensor_creatures(&self, range_m: f32) -> anyhow::Result<Vec<CreatureInfo>> {
        if !range_m.is_finite() || range_m < 0.0 {
            bail!("sensor.creatures range_m must be finite and non-negative");
        }
        let range_sq = f64::from(range_m) * f64::from(range_m);
        let origin = self.processor_pos;
        let mut samples: Vec<CreatureInfo> = self
            .creature_samples
            .iter()
            .filter(|sample| squared_distance_f64(origin, sample.pos) <= range_sq)
            .map(|sample| CreatureInfo {
                id: sample.id,
                species: sample.species.clone(),
                pos: ScriptVec3::new(
                    (sample.pos.x - origin.x) as f32,
                    (sample.pos.y - origin.y) as f32,
                    (sample.pos.z - origin.z) as f32,
                ),
                health: sample.health,
            })
            .collect();
        samples.sort_by_key(|sample| sample.id);
        Ok(samples)
    }

    // ---- actuator ----

    pub(crate) fn actuator_motor_set_angular_velocity(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        rad_per_s: f32,
    ) -> anyhow::Result<()> {
        let offset = validated_offset(
            dx,
            dy,
            dz,
            SCRIPT_ACTION_RANGE,
            "actuator.motor_set_angular_velocity",
        )?;
        if !rad_per_s.is_finite() {
            bail!("actuator.motor_set_angular_velocity rad_per_s must be finite");
        }
        let Some(sample) = self.mechanical_samples.get(&offset).copied() else {
            bail!("actuator.motor_set_angular_velocity missing sampled offset {offset:?}");
        };
        if !matches!(
            sample.kind,
            MechanicalSampleKind::Motor | MechanicalSampleKind::Rotator
        ) {
            bail!("actuator.motor_set_angular_velocity target {offset:?} is not a motor/rotator");
        }
        self.effects
            .push(ScriptEffect::SetMotorAngularVelocity { offset, rad_per_s });
        Ok(())
    }

    pub(crate) fn actuator_piston_set_target(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        extension_m: f32,
    ) -> anyhow::Result<()> {
        let offset = validated_offset(
            dx,
            dy,
            dz,
            SCRIPT_ACTION_RANGE,
            "actuator.piston_set_target",
        )?;
        if !extension_m.is_finite() || extension_m < 0.0 {
            bail!("actuator.piston_set_target extension_m must be finite and non-negative");
        }
        let Some(sample) = self.mechanical_samples.get(&offset).copied() else {
            bail!("actuator.piston_set_target missing sampled offset {offset:?}");
        };
        if sample.kind != MechanicalSampleKind::Piston {
            bail!("actuator.piston_set_target target {offset:?} is not a piston");
        }
        self.effects.push(ScriptEffect::SetPistonTarget {
            offset,
            extension_m,
        });
        Ok(())
    }

    pub(crate) fn actuator_hinge_set_angle(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        angle_rad: f32,
    ) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "actuator.hinge_set_angle")?;
        if !angle_rad.is_finite() {
            bail!("actuator.hinge_set_angle angle_rad must be finite");
        }
        let Some(sample) = self.mechanical_samples.get(&offset).copied() else {
            bail!("actuator.hinge_set_angle missing sampled offset {offset:?}");
        };
        if sample.kind != MechanicalSampleKind::Hinge {
            bail!("actuator.hinge_set_angle target {offset:?} is not a hinge");
        }
        self.effects
            .push(ScriptEffect::SetHingeAngle { offset, angle_rad });
        Ok(())
    }

    pub(crate) fn actuator_thruster_set_power(&mut self, fraction: f32) -> anyhow::Result<()> {
        let Some(_) = self.thruster_sample else {
            bail!("actuator.thruster_set_power requires sampled thruster state");
        };
        if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
            bail!(
                "actuator.thruster_set_power value {fraction} is outside supported range [0.0, 1.0]"
            );
        }
        self.effects
            .push(ScriptEffect::SetThrusterPower { fraction });
        Ok(())
    }

    pub(crate) fn actuator_weapon_fire(&mut self) {
        self.effects.push(ScriptEffect::FireWeapon);
    }

    pub(crate) fn actuator_weapon_target_nearest_creature(
        &mut self,
        range_m: f32,
    ) -> anyhow::Result<()> {
        if !range_m.is_finite() || range_m < 0.0 {
            bail!(
                "actuator.weapon_target_nearest_creature range_m must be finite and non-negative"
            );
        }
        let origin = self.processor_pos;
        let max_dist_sq = f64::from(range_m) * f64::from(range_m);
        let selected = self
            .creature_samples
            .iter()
            .filter(|sample| sample.hostile)
            .filter_map(|sample| {
                let dist_sq = squared_distance_f64(origin, sample.pos);
                (dist_sq <= max_dist_sq).then_some((dist_sq.to_bits(), sample.id))
            })
            .min()
            .map(|(_, id)| id);
        if let Some(id) = selected {
            self.effects.push(ScriptEffect::TargetCreature { id });
        }
        Ok(())
    }

    pub(crate) fn actuator_weapon_target_creature(
        &mut self,
        creature_id: u64,
    ) -> anyhow::Result<()> {
        if self
            .creature_samples
            .iter()
            .all(|sample| sample.id != creature_id)
        {
            bail!("actuator.weapon_target_creature missing creature id {creature_id}");
        }
        self.effects
            .push(ScriptEffect::TargetCreature { id: creature_id });
        Ok(())
    }

    pub(crate) fn actuator_builder_place(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        material_id: u16,
    ) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "actuator.builder_place")?;
        self.effects.push(ScriptEffect::PlaceVoxel {
            offset,
            material: material_id,
        });
        Ok(())
    }

    pub(crate) fn actuator_builder_remove(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
    ) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "actuator.builder_remove")?;
        self.effects.push(ScriptEffect::RemoveVoxel { offset });
        Ok(())
    }

    // ---- radio ----

    pub(crate) fn radio_send(&mut self, channel: u8, payload: Vec<u8>) {
        self.effects
            .push(ScriptEffect::RadioSend { channel, payload });
    }

    /// Non-blocking receive: returns `None` immediately when the channel queue is empty.
    pub(crate) fn radio_recv(&mut self, channel: u8) -> Option<Vec<u8>> {
        let queue = self.radio_messages.get_mut(&channel)?;
        let payload = queue.pop_front()?;
        self.effects.push(ScriptEffect::RadioConsume { channel });
        Some(payload)
    }

    // ---- disk ----

    pub(crate) fn disk_read(&self, addr: u32) -> Vec<u8> {
        self.staged_disk_pages
            .get(&addr)
            .cloned()
            .unwrap_or_default()
    }

    pub(crate) fn disk_write(&mut self, addr: u32, data: Vec<u8>) {
        self.staged_disk_pages.insert(addr, data.clone());
        self.effects.push(ScriptEffect::DiskWrite { addr, data });
    }

    // ---- system ----

    pub(crate) const fn system_tick(&self) -> u64 {
        self.tick
    }

    pub(crate) const fn system_self_id(&self) -> u64 {
        self.processor_id.0
    }

    pub(crate) fn system_log(&mut self, level: ScriptLogLevel, message: String) {
        self.effects.push(ScriptEffect::Log { level, message });
    }

    // ---- display ----

    pub(crate) fn display_print(&mut self, message: String) {
        self.effects.push(ScriptEffect::Print(message));
    }

    pub(crate) fn display_clear(&mut self) {
        self.effects.push(ScriptEffect::DisplayClear);
    }

    pub(crate) fn display_pixel(&mut self, x: u32, y: u32, rgba: u32) {
        self.effects.push(ScriptEffect::DisplayPixel { x, y, rgba });
    }

    // ---- agri ----

    pub(crate) fn agri_soil_moisture(&self, dx: i16, dy: i16, dz: i16) -> anyhow::Result<f32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "agri.soil_moisture")?;
        self.soil_moisture
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("agri.soil_moisture missing sampled offset {offset:?}"))
    }

    pub(crate) fn agri_soil_nutrient(&self, dx: i16, dy: i16, dz: i16) -> anyhow::Result<f32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "agri.soil_nutrient")?;
        self.soil_nutrient
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("agri.soil_nutrient missing sampled offset {offset:?}"))
    }

    pub(crate) fn agri_crop_stage(&self, dx: i16, dy: i16, dz: i16) -> anyhow::Result<u8> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "agri.crop_stage")?;
        self.crop_stage
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("agri.crop_stage missing sampled offset {offset:?}"))
    }

    pub(crate) fn agri_crop_harvestable(&self, dx: i16, dy: i16, dz: i16) -> anyhow::Result<bool> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "agri.crop_harvestable")?;
        self.crop_harvestable
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("agri.crop_harvestable missing sampled offset {offset:?}"))
    }

    pub(crate) fn agri_harvest(&mut self, dx: i16, dy: i16, dz: i16) -> anyhow::Result<()> {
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

    pub(crate) fn agri_plant(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        seed_id: u16,
    ) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "agri.plant")?;
        if !self.soil_nutrient.contains_key(&offset) && !self.soil_moisture.contains_key(&offset) {
            bail!("agri.plant target {offset:?} is missing sampled soil");
        }
        if self.crop_stage.contains_key(&offset) || self.crop_harvestable.contains_key(&offset) {
            bail!("agri.plant target {offset:?} already contains a crop");
        }
        self.effects.push(ScriptEffect::AgriculturePlant {
            offset,
            seed_material: seed_id,
        });
        Ok(())
    }

    pub(crate) fn agri_fertilize(&mut self, dx: i16, dy: i16, dz: i16) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "agri.fertilize")?;
        if !self.soil_nutrient.contains_key(&offset) && !self.soil_moisture.contains_key(&offset) {
            bail!("agri.fertilize target {offset:?} is missing sampled soil");
        }
        self.effects
            .push(ScriptEffect::AgricultureFertilize { offset });
        Ok(())
    }

    // ---- signal-io ----

    pub(crate) fn signal_io_read(
        &self,
        dx: i16,
        dy: i16,
        dz: i16,
        channel: u8,
    ) -> anyhow::Result<u8> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "signal_io.read")?;
        let channel = validated_signal_channel(channel, "signal_io.read")?;
        Ok(self
            .signal_values
            .get(&SignalSampleKey { offset, channel })
            .copied()
            .unwrap_or(0))
    }

    pub(crate) fn signal_io_write(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        channel: u8,
        value: u8,
    ) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "signal_io.write")?;
        let channel = validated_signal_channel(channel, "signal_io.write")?;
        let value = validated_signal_strength(value, "signal_io.write")?;
        self.effects.push(ScriptEffect::SignalWrite {
            offset,
            channel,
            value,
        });
        Ok(())
    }

    // ---- logistics-io ----

    pub(crate) fn logistics_container_list(
        &self,
        dx: i16,
        dy: i16,
        dz: i16,
    ) -> anyhow::Result<Vec<(u16, u16)>> {
        let offset = validated_offset(
            dx,
            dy,
            dz,
            SCRIPT_SENSOR_RANGE,
            "logistics_io.container_list",
        )?;
        self.container_items
            .get(&offset)
            .map(|items| items.iter().map(|i| (i.material, i.count)).collect())
            .ok_or_else(|| anyhow!("logistics_io.container_list missing sampled offset {offset:?}"))
    }

    pub(crate) fn logistics_container_insert(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        material_id: u16,
        count: u16,
    ) -> anyhow::Result<u16> {
        let offset = validated_offset(
            dx,
            dy,
            dz,
            SCRIPT_ACTION_RANGE,
            "logistics_io.container_insert",
        )?;
        if count == 0 {
            return Ok(0);
        }
        let capacity = self
            .container_capacities
            .get(&offset)
            .copied()
            .ok_or_else(|| {
                anyhow!("logistics_io.container_insert missing sampled offset {offset:?}")
            })?;
        let items = self.container_items.get_mut(&offset).ok_or_else(|| {
            anyhow!("logistics_io.container_insert missing sampled offset {offset:?}")
        })?;
        let occupied = items.iter().map(|item| u32::from(item.count)).sum::<u32>();
        let free = u32::from(capacity).saturating_sub(occupied);
        let inserted = u16::try_from(free.min(u32::from(count)))
            .expect("inserted count bounded by u16 request");
        if inserted == 0 {
            return Ok(0);
        }
        if let Some(existing) = items.iter_mut().find(|item| item.material == material_id) {
            existing.count = existing.count.saturating_add(inserted);
        } else {
            items.push(ContainerItemSample {
                material: material_id,
                count: inserted,
            });
        }
        self.effects.push(ScriptEffect::ContainerInsert {
            offset,
            material: material_id,
            count: inserted,
        });
        Ok(inserted)
    }

    pub(crate) fn logistics_container_extract(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        material_id: u16,
        count: u16,
    ) -> anyhow::Result<u16> {
        let offset = validated_offset(
            dx,
            dy,
            dz,
            SCRIPT_ACTION_RANGE,
            "logistics_io.container_extract",
        )?;
        if count == 0 {
            return Ok(0);
        }
        let items = self.container_items.get_mut(&offset).ok_or_else(|| {
            anyhow!("logistics_io.container_extract missing sampled offset {offset:?}")
        })?;
        let Some(index) = items.iter().position(|item| item.material == material_id) else {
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
                material: material_id,
                count: extracted,
            });
        }
        Ok(extracted)
    }

    pub(crate) fn logistics_belt_speed(&self, dx: i16, dy: i16, dz: i16) -> anyhow::Result<f32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "logistics_io.belt_speed")?;
        self.belt_speeds
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("logistics_io.belt_speed missing sampled offset {offset:?}"))
    }

    pub(crate) fn logistics_sorter_set_filter(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        material_id: u16,
    ) -> anyhow::Result<()> {
        let offset = validated_offset(
            dx,
            dy,
            dz,
            SCRIPT_ACTION_RANGE,
            "logistics_io.sorter_set_filter",
        )?;
        self.effects.push(ScriptEffect::SorterSetFilter {
            offset,
            material: material_id,
        });
        Ok(())
    }

    // ---- machine-io ----

    pub(crate) fn machine_io_status(
        &self,
        dx: i16,
        dy: i16,
        dz: i16,
    ) -> anyhow::Result<MachineStatus> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "machine_io.status")?;
        self.machine_statuses
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("machine_io.status missing sampled offset {offset:?}"))
    }

    pub(crate) fn machine_io_progress(&self, dx: i16, dy: i16, dz: i16) -> anyhow::Result<f32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "machine_io.progress")?;
        self.machine_progress
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("machine_io.progress missing sampled offset {offset:?}"))
    }

    pub(crate) fn machine_io_set_recipe(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        recipe_name: String,
    ) -> anyhow::Result<()> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_ACTION_RANGE, "machine_io.set_recipe")?;
        self.effects.push(ScriptEffect::SetMachineRecipe {
            offset,
            recipe_name,
        });
        Ok(())
    }

    // ---- power-io ----

    pub(crate) fn power_io_supply(&self, dx: i16, dy: i16, dz: i16) -> anyhow::Result<f32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "power_io.supply")?;
        self.power_supply_w
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("power_io.supply missing sampled offset {offset:?}"))
    }

    pub(crate) fn power_io_demand(&self, dx: i16, dy: i16, dz: i16) -> anyhow::Result<f32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "power_io.demand")?;
        self.power_demand_w
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("power_io.demand missing sampled offset {offset:?}"))
    }

    pub(crate) fn power_io_satisfaction(&self, dx: i16, dy: i16, dz: i16) -> anyhow::Result<f32> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "power_io.satisfaction")?;
        self.power_satisfaction
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("power_io.satisfaction missing sampled offset {offset:?}"))
    }

    // ---- orbit ----

    pub(crate) fn orbit_current(&self) -> anyhow::Result<OrbitElements> {
        let sample = self
            .orbit_sample
            .ok_or_else(|| anyhow!("orbit.current requires sampled orbit state"))?;
        let a = sample.orbit.semi_major_axis;
        let e = sample.orbit.eccentricity;
        let periapsis_r = a * (1.0 - e);
        let apoapsis_r = a * (1.0 + e);
        Ok(OrbitElements {
            semi_major_axis_m: a,
            eccentricity: e,
            inclination_rad: sample.orbit.inclination,
            periapsis_m: periapsis_r - sample.body_radius_m,
            apoapsis_m: apoapsis_r - sample.body_radius_m,
        })
    }

    pub(crate) fn orbit_hohmann(&self, target_altitude_m: f64) -> anyhow::Result<HohmannPlan> {
        if !target_altitude_m.is_finite() {
            bail!("orbit.hohmann target_altitude_m must be finite");
        }
        let sample = self
            .orbit_sample
            .ok_or_else(|| anyhow!("orbit.hohmann requires sampled orbit state"))?;
        let target_radius_m = target_altitude_m + sample.body_radius_m;
        if target_radius_m <= 0.0 {
            bail!("orbit.hohmann target radius must be positive");
        }
        let transfer = sample.orbit.hohmann_to_radius(sample.mu, target_radius_m);
        Ok(HohmannPlan {
            burn1_dv: transfer.burn1_dv,
            burn2_dv: transfer.burn2_dv,
            transfer_time_s: transfer.transfer_time_seconds,
        })
    }

    pub(crate) fn orbit_circularize(&self) -> anyhow::Result<f64> {
        let sample = self
            .orbit_sample
            .ok_or_else(|| anyhow!("orbit.circularize requires sampled orbit state"))?;
        Ok(sample
            .orbit
            .circularize_delta_v(sample.mu, sample.current_radius_m))
    }

    // ---- random ----

    pub(crate) const fn random_next_u64(&mut self) -> u64 {
        self.rng.next_u64()
    }

    pub(crate) fn random_next_f32(&mut self) -> f32 {
        self.rng.next_f32()
    }
}

fn validated_offset(
    dx: i16,
    dy: i16,
    dz: i16,
    range: i16,
    api_name: &str,
) -> anyhow::Result<CellOffset> {
    for value in [dx, dy, dz] {
        if value.unsigned_abs() > range.unsigned_abs() {
            bail!("{api_name} offset {value} exceeds allowed range {range}");
        }
    }
    Ok(CellOffset::new(dx, dy, dz))
}

fn validated_signal_channel(channel: u8, api_name: &str) -> anyhow::Result<SignalChannel> {
    if channel > 15 {
        bail!("{api_name} channel {channel} exceeds supported range 0..=15");
    }
    Ok(channel)
}

fn validated_signal_strength(value: u8, api_name: &str) -> anyhow::Result<SignalStrength> {
    if value > 15 {
        bail!("{api_name} value {value} exceeds supported range 0..=15");
    }
    Ok(value)
}

#[allow(clippy::cast_precision_loss)]
fn squared_distance_f64(a: WorldPos, b: WorldPos) -> f64 {
    let dx = (a.x - b.x) as f64;
    let dy = (a.y - b.y) as f64;
    let dz = (a.z - b.z) as f64;
    dz.mul_add(dz, dx.mul_add(dx, dy * dy))
}

/// Raycasts ahead from `origin` along `facing` up to `max_range` metres, returning the distance
/// to the first non-vacuum voxel in metres (`-1.0` if none is hit).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn sensor_distance_ahead(
    origin: WorldPos,
    facing: Direction,
    max_range: i16,
    mut voxel_material_at: impl FnMut(WorldPos) -> MaterialId,
) -> f32 {
    let (dx, dy, dz) = facing.offset();
    for step in 1..=i64::from(max_range) {
        let sample = WorldPos {
            x: origin.x + i64::from(dx) * step,
            y: origin.y + i64::from(dy) * step,
            z: origin.z + i64::from(dz) * step,
        };
        if voxel_material_at(sample) != 0 {
            return step as f32;
        }
    }
    -1.0
}

/// Parses an `i16` offset argument from a Python integer with clear range diagnostics.
pub(crate) fn checked_i16_arg(value: i64, name: &str) -> anyhow::Result<i16> {
    i16::try_from(value).with_context(|| format!("{name} offset {value} overflowed s16"))
}
