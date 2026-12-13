use anyhow::anyhow;
use wasmtime::component::{Component, HasSelf, Linker};
use wasmtime::{Engine, ResourceLimiter, Store};

use crate::api::{MachineStatus, ScriptLogLevel};
use crate::host::{HostBridgeState, ProcessorInstance, ScriptTickContext, ScriptTickResult};
use crate::quota::{CircuitBreaker, ScriptQuota, ScriptRuntimeBudget};

pub mod processor_component {
    wasmtime::component::bindgen!({
        path: "../assets/wit/processor.wit",
        world: "processor",
        imports: { default: trappable },
    });
}

use processor_component::cosmos::processor::types as wit_types;

const MAX_STORE_INSTANCES: usize = 16;
const MAX_STORE_TABLES: usize = 16;
const MAX_STORE_MEMORIES: usize = 4;

/// Enforces `max_memory_bytes` and `max_table_elements` deterministically on a Wasmtime `Store`.
#[derive(Debug)]
struct WasmResourceLimiter {
    max_memory_bytes: usize,
    max_table_elements: usize,
    allocated_memory_bytes: usize,
    allocated_table_elements: usize,
}

impl WasmResourceLimiter {
    fn from_quota(quota: ScriptQuota) -> Self {
        Self {
            max_memory_bytes: quota.max_memory_bytes,
            max_table_elements: usize::try_from(quota.max_table_elements).unwrap_or(usize::MAX),
            allocated_memory_bytes: 0,
            allocated_table_elements: 0,
        }
    }
}

impl ResourceLimiter for WasmResourceLimiter {
    fn memory_growing(
        &mut self,
        current: usize,
        desired: usize,
        _maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        let delta = desired.saturating_sub(current);
        let next_total = self.allocated_memory_bytes.saturating_add(delta);
        if desired > self.max_memory_bytes || next_total > self.max_memory_bytes {
            return Err(wasmtime::Error::msg(format!(
                "wasm memory limit exceeded: requested {desired} bytes (total {next_total} > max {})",
                self.max_memory_bytes
            )));
        }
        self.allocated_memory_bytes = next_total;
        Ok(true)
    }

    fn table_growing(
        &mut self,
        current: usize,
        desired: usize,
        _maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        let delta = desired.saturating_sub(current);
        let next_total = self.allocated_table_elements.saturating_add(delta);
        if desired > self.max_table_elements || next_total > self.max_table_elements {
            return Err(wasmtime::Error::msg(format!(
                "wasm table limit exceeded: requested {desired} elements (total {next_total} > max {})",
                self.max_table_elements
            )));
        }
        self.allocated_table_elements = next_total;
        Ok(true)
    }

    fn instances(&self) -> usize {
        MAX_STORE_INSTANCES
    }

    fn tables(&self) -> usize {
        MAX_STORE_TABLES
    }

    fn memories(&self) -> usize {
        MAX_STORE_MEMORIES
    }
}

#[derive(Debug)]
pub struct WasmStoreData {
    host: HostBridgeState,
    limiter: WasmResourceLimiter,
}

impl WasmStoreData {
    fn for_instance(instance: &ProcessorInstance) -> Self {
        Self {
            host: HostBridgeState::for_instance(instance),
            limiter: WasmResourceLimiter::from_quota(instance.quota),
        }
    }
}

pub fn build_wasm_linker(engine: &Engine) -> anyhow::Result<Linker<WasmStoreData>> {
    let mut linker = Linker::new(engine);
    processor_component::Processor::add_to_linker::<WasmStoreData, HasSelf<WasmStoreData>>(
        &mut linker,
        |state| state,
    )
    .map_err(|error| anyhow!("register canonical WIT processor host interfaces: {error}"))?;
    Ok(linker)
}

impl wit_types::Host for WasmStoreData {}

impl processor_component::cosmos::processor::sensor::Host for WasmStoreData {
    fn distance(&mut self) -> wasmtime::Result<f32> {
        Ok(self.host.sensor_distance())
    }

    fn gps(&mut self) -> wasmtime::Result<wit_types::WorldPos> {
        let pos = self.host.sensor_gps();
        Ok(wit_types::WorldPos {
            x: pos.x,
            y: pos.y,
            z: pos.z,
        })
    }

    fn velocity(&mut self) -> wasmtime::Result<wit_types::Vec3> {
        let v = self.host.sensor_velocity();
        Ok(wit_types::Vec3 {
            x: v.x,
            y: v.y,
            z: v.z,
        })
    }

    fn temperature(&mut self) -> wasmtime::Result<f32> {
        Ok(self.host.sensor_temperature())
    }

    fn pressure(&mut self) -> wasmtime::Result<f32> {
        Ok(self.host.sensor_pressure())
    }

    fn voxel(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<u16> {
        self.host
            .sensor_voxel(dx, dy, dz)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn radar(&mut self, range_m: f32) -> wasmtime::Result<Vec<wit_types::RadarContact>> {
        self.host
            .sensor_radar(range_m)
            .map(|contacts| {
                contacts
                    .into_iter()
                    .map(|c| wit_types::RadarContact {
                        id: c.id,
                        pos: wit_types::Vec3 {
                            x: c.pos.x,
                            y: c.pos.y,
                            z: c.pos.z,
                        },
                        velocity: wit_types::Vec3 {
                            x: c.velocity.x,
                            y: c.velocity.y,
                            z: c.velocity.z,
                        },
                    })
                    .collect()
            })
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn creatures(&mut self, range_m: f32) -> wasmtime::Result<Vec<wit_types::CreatureInfo>> {
        self.host
            .sensor_creatures(range_m)
            .map(|samples| {
                samples
                    .into_iter()
                    .map(|c| wit_types::CreatureInfo {
                        id: c.id,
                        species: c.species,
                        pos: wit_types::Vec3 {
                            x: c.pos.x,
                            y: c.pos.y,
                            z: c.pos.z,
                        },
                        health: c.health,
                    })
                    .collect()
            })
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::actuator::Host for WasmStoreData {
    fn motor_set_angular_velocity(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        rad_per_s: f32,
    ) -> wasmtime::Result<()> {
        self.host
            .actuator_motor_set_angular_velocity(dx, dy, dz, rad_per_s)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn piston_set_target(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        extension_m: f32,
    ) -> wasmtime::Result<()> {
        self.host
            .actuator_piston_set_target(dx, dy, dz, extension_m)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn hinge_set_angle(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        angle_rad: f32,
    ) -> wasmtime::Result<()> {
        self.host
            .actuator_hinge_set_angle(dx, dy, dz, angle_rad)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn thruster_set_power(&mut self, fraction: f32) -> wasmtime::Result<()> {
        self.host
            .actuator_thruster_set_power(fraction)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn weapon_fire(&mut self) -> wasmtime::Result<()> {
        self.host.actuator_weapon_fire();
        Ok(())
    }

    fn weapon_target_nearest_creature(&mut self, range_m: f32) -> wasmtime::Result<()> {
        self.host
            .actuator_weapon_target_nearest_creature(range_m)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn weapon_target_creature(&mut self, creature_id: u64) -> wasmtime::Result<()> {
        self.host
            .actuator_weapon_target_creature(creature_id)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn builder_place(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        material_id: u16,
    ) -> wasmtime::Result<()> {
        self.host
            .actuator_builder_place(dx, dy, dz, material_id)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn builder_remove(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<()> {
        self.host
            .actuator_builder_remove(dx, dy, dz)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::radio::Host for WasmStoreData {
    fn send(&mut self, channel: u8, payload: Vec<u8>) -> wasmtime::Result<()> {
        self.host.radio_send(channel, payload);
        Ok(())
    }

    fn recv(&mut self, channel: u8) -> wasmtime::Result<Option<Vec<u8>>> {
        Ok(self.host.radio_recv(channel))
    }
}

impl processor_component::cosmos::processor::disk::Host for WasmStoreData {
    fn read(&mut self, addr: u32) -> wasmtime::Result<Vec<u8>> {
        Ok(self.host.disk_read(addr))
    }

    fn write(&mut self, addr: u32, data: Vec<u8>) -> wasmtime::Result<()> {
        self.host.disk_write(addr, data);
        Ok(())
    }
}

impl processor_component::cosmos::processor::system::Host for WasmStoreData {
    fn tick(&mut self) -> wasmtime::Result<u64> {
        Ok(self.host.system_tick())
    }

    fn self_id(&mut self) -> wasmtime::Result<u64> {
        Ok(self.host.system_self_id())
    }

    fn log(&mut self, level: wit_types::LogLevel, message: String) -> wasmtime::Result<()> {
        let level = match level {
            wit_types::LogLevel::Trace => ScriptLogLevel::Trace,
            wit_types::LogLevel::Debug => ScriptLogLevel::Debug,
            wit_types::LogLevel::Info => ScriptLogLevel::Info,
            wit_types::LogLevel::Warn => ScriptLogLevel::Warn,
            wit_types::LogLevel::Error => ScriptLogLevel::Error,
        };
        self.host.system_log(level, message);
        Ok(())
    }
}

impl processor_component::cosmos::processor::display::Host for WasmStoreData {
    fn print(&mut self, message: String) -> wasmtime::Result<()> {
        self.host.display_print(message);
        Ok(())
    }

    fn clear(&mut self) -> wasmtime::Result<()> {
        self.host.display_clear();
        Ok(())
    }

    fn pixel(&mut self, x: u32, y: u32, rgba: u32) -> wasmtime::Result<()> {
        self.host.display_pixel(x, y, rgba);
        Ok(())
    }
}

impl processor_component::cosmos::processor::agri::Host for WasmStoreData {
    fn soil_moisture(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<f32> {
        self.host
            .agri_soil_moisture(dx, dy, dz)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn soil_nutrient(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<f32> {
        self.host
            .agri_soil_nutrient(dx, dy, dz)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn crop_stage(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<u8> {
        self.host
            .agri_crop_stage(dx, dy, dz)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn crop_harvestable(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<bool> {
        self.host
            .agri_crop_harvestable(dx, dy, dz)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn harvest(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<()> {
        self.host
            .agri_harvest(dx, dy, dz)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn plant(&mut self, dx: i16, dy: i16, dz: i16, seed_id: u16) -> wasmtime::Result<()> {
        self.host
            .agri_plant(dx, dy, dz, seed_id)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn fertilize(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<()> {
        self.host
            .agri_fertilize(dx, dy, dz)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::signal_io::Host for WasmStoreData {
    fn read(&mut self, dx: i16, dy: i16, dz: i16, channel: u8) -> wasmtime::Result<u8> {
        self.host
            .signal_io_read(dx, dy, dz, channel)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn write(&mut self, dx: i16, dy: i16, dz: i16, channel: u8, value: u8) -> wasmtime::Result<()> {
        self.host
            .signal_io_write(dx, dy, dz, channel, value)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::logistics_io::Host for WasmStoreData {
    fn container_list(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<Vec<(u16, u16)>> {
        self.host
            .logistics_container_list(dx, dy, dz)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn container_insert(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        material_id: u16,
        count: u16,
    ) -> wasmtime::Result<u16> {
        self.host
            .logistics_container_insert(dx, dy, dz, material_id, count)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn container_extract(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        material_id: u16,
        count: u16,
    ) -> wasmtime::Result<u16> {
        self.host
            .logistics_container_extract(dx, dy, dz, material_id, count)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn belt_speed(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<f32> {
        self.host
            .logistics_belt_speed(dx, dy, dz)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn sorter_set_filter(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        material_id: u16,
    ) -> wasmtime::Result<()> {
        self.host
            .logistics_sorter_set_filter(dx, dy, dz, material_id)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::machine_io::Host for WasmStoreData {
    fn status(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<wit_types::MachineStatus> {
        self.host
            .machine_io_status(dx, dy, dz)
            .map(|status| match status {
                MachineStatus::Idle => wit_types::MachineStatus::Idle,
                MachineStatus::Working => wit_types::MachineStatus::Working,
                MachineStatus::Blocked => wit_types::MachineStatus::Blocked,
                MachineStatus::Unpowered => wit_types::MachineStatus::Unpowered,
            })
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn progress(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<f32> {
        self.host
            .machine_io_progress(dx, dy, dz)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn set_recipe(
        &mut self,
        dx: i16,
        dy: i16,
        dz: i16,
        recipe_name: String,
    ) -> wasmtime::Result<()> {
        self.host
            .machine_io_set_recipe(dx, dy, dz, recipe_name)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::power_io::Host for WasmStoreData {
    fn supply(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<f32> {
        self.host
            .power_io_supply(dx, dy, dz)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn demand(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<f32> {
        self.host
            .power_io_demand(dx, dy, dz)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }

    fn satisfaction(&mut self, dx: i16, dy: i16, dz: i16) -> wasmtime::Result<f32> {
        self.host
            .power_io_satisfaction(dx, dy, dz)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::orbit::Host for WasmStoreData {
    fn current(&mut self) -> wasmtime::Result<wit_types::OrbitElements> {
        let elements = self
            .host
            .orbit_current()
            .map_err(|error| wasmtime::Error::msg(error.to_string()))?;
        Ok(wit_types::OrbitElements {
            semi_major_axis_m: elements.semi_major_axis_m,
            eccentricity: elements.eccentricity,
            inclination_rad: elements.inclination_rad,
            periapsis_m: elements.periapsis_m,
            apoapsis_m: elements.apoapsis_m,
        })
    }

    fn hohmann(&mut self, target_altitude_m: f64) -> wasmtime::Result<wit_types::HohmannPlan> {
        let plan = self
            .host
            .orbit_hohmann(target_altitude_m)
            .map_err(|error| wasmtime::Error::msg(error.to_string()))?;
        Ok(wit_types::HohmannPlan {
            burn1_dv: plan.burn1_dv,
            burn2_dv: plan.burn2_dv,
            transfer_time_s: plan.transfer_time_s,
        })
    }

    fn circularize(&mut self) -> wasmtime::Result<f64> {
        self.host
            .orbit_circularize()
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl processor_component::cosmos::processor::random::Host for WasmStoreData {
    fn next_u64(&mut self) -> wasmtime::Result<u64> {
        Ok(self.host.random_next_u64())
    }

    fn next_f32(&mut self) -> wasmtime::Result<f32> {
        Ok(self.host.random_next_f32())
    }
}

/// Live sandboxed Wasmtime processor runtime with deterministic fuel and `ResourceLimiter`.
pub struct WasmProcessorRuntime {
    store: Store<WasmStoreData>,
    bindings: processor_component::Processor,
    breaker: CircuitBreaker,
    active: bool,
}

impl WasmProcessorRuntime {
    pub fn instantiate(
        engine: &Engine,
        linker: &Linker<WasmStoreData>,
        instance: &ProcessorInstance,
        component: &Component,
    ) -> anyhow::Result<Self> {
        let mut store = Store::new(engine, WasmStoreData::for_instance(instance));
        // Attach ResourceLimiter and instantiation fuel BEFORE executing any top-level start/init.
        store.limiter(|data| &mut data.limiter);
        store
            .set_fuel(instance.quota.fuel_per_tick)
            .map_err(|error| anyhow!("set wasm instantiation fuel: {error}"))?;
        let bindings = processor_component::Processor::instantiate(&mut store, component, linker)
            .map_err(|error| anyhow!("instantiate processor component: {error:#}"))?;
        Ok(Self {
            store,
            bindings,
            breaker: CircuitBreaker::default(),
            active: false,
        })
    }

    pub const fn is_active(&self) -> bool {
        self.active
    }

    pub fn set_active(&mut self, active: bool) {
        if active {
            self.breaker.reset();
        }
        self.active = active;
    }

    pub fn tick(
        &mut self,
        budget: ScriptRuntimeBudget,
        context: &ScriptTickContext,
    ) -> ScriptTickResult {
        self.store.data_mut().host.prepare_tick(context);
        if budget.granted_fuel_per_tick == 0 {
            return ScriptTickResult::Output(self.store.data_mut().host.commit_output());
        }
        self.store
            .set_fuel(budget.granted_fuel_per_tick)
            .unwrap_or_else(|error| panic!("set processor fuel quota: {error}"));
        match self.bindings.call_tick(&mut self.store) {
            Ok(()) => ScriptTickResult::Output(self.store.data_mut().host.commit_output()),
            Err(error) => {
                let (trap_count, tripped) = self.breaker.record_trap(context.tick);
                if tripped {
                    self.active = false;
                }
                ScriptTickResult::Trap(self.store.data_mut().host.abort_tick(
                    format!("{error:#}"),
                    trap_count,
                    tripped,
                ))
            }
        }
    }
}
