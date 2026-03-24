use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use rustc_hash::FxHashMap;
use rustpython_vm::builtins::PyBaseExceptionRef;
use rustpython_vm::scope::Scope as PythonScope;
use rustpython_vm::{
    Interpreter as PythonInterpreter, PyObjectRef, VirtualMachine as PythonVm,
    compiler::Mode as PythonMode,
};
use wasmtime::{Caller, Engine, Linker, Memory, Module, Store, TypedFunc};

use cosmos_core::coord::WorldPos;
use cosmos_core::script::ScriptLanguage;
use cosmos_core::voxel::MaterialId;

use crate::api::CellOffset;
use crate::quota::{
    ComputeChip, GlobalScriptBudget, ScriptQuota, ScriptRuntimeBudget, allocate_budget,
};
use crate::script::{ScriptModule, ScriptSource};
use crate::validate::ScriptValidator;

pub const SCRIPT_SENSOR_RANGE: i16 = 16;
pub const SCRIPT_ACTION_RANGE: i16 = 8;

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

#[derive(Debug, Clone, PartialEq, Eq)]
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
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptTickContext {
    pub tick: u64,
    pub sensed_voxels: FxHashMap<CellOffset, MaterialId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScriptTickResult {
    Output(ScriptTickOutput),
    Trap(ScriptTrap),
}

#[derive(Debug, Clone, Default)]
struct HostBridgeState {
    processor_id: Option<ProcessorId>,
    processor_pos: Option<WorldPos>,
    tick: u64,
    sensed_voxels: FxHashMap<CellOffset, MaterialId>,
    effects: Vec<ScriptEffect>,
}

impl HostBridgeState {
    #[must_use]
    fn for_instance(instance: &ProcessorInstance) -> Self {
        Self {
            processor_id: Some(instance.id),
            processor_pos: Some(instance.pos),
            tick: 0,
            sensed_voxels: FxHashMap::default(),
            effects: Vec::new(),
        }
    }

    fn prepare_tick(&mut self, context: &ScriptTickContext) {
        self.tick = context.tick;
        self.sensed_voxels = context.sensed_voxels.clone();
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

    fn sensor_voxel(&self, dx: i32, dy: i32, dz: i32) -> anyhow::Result<MaterialId> {
        let offset = validated_offset(dx, dy, dz, SCRIPT_SENSOR_RANGE, "sensor.voxel")?;
        self.sensed_voxels
            .get(&offset)
            .copied()
            .ok_or_else(|| anyhow!("sensor.voxel missing sampled offset {offset:?}"))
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

    fn display_print(&mut self, text: String) {
        self.effects.push(ScriptEffect::Print(text));
    }
}

#[derive(Debug, Default)]
struct WasmStoreData {
    host: HostBridgeState,
    memory: Option<Memory>,
}

impl WasmStoreData {
    #[must_use]
    fn for_instance(instance: &ProcessorInstance) -> Self {
        Self {
            host: HostBridgeState::for_instance(instance),
            memory: None,
        }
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
    fn serialize_compiled_module(&self, engine: &Engine) -> anyhow::Result<Option<Vec<u8>>>;
}

struct WasmProcessorRuntime {
    instance: ProcessorInstance,
    store: Store<WasmStoreData>,
    tick: TypedFunc<(), ()>,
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
        match self.tick.call(&mut self.store, ()) {
            Ok(()) => ScriptTickResult::Output(self.store.data_mut().host.take_output()),
            Err(error) => {
                self.active = false;
                ScriptTickResult::Trap(self.store.data().host.trap(format!("{error:#}")))
            }
        }
    }

    fn serialize_compiled_module(&self, engine: &Engine) -> anyhow::Result<Option<Vec<u8>>> {
        let wasm_bytes = self
            .instance
            .module
            .wasm_bytes
            .as_deref()
            .ok_or_else(|| anyhow!("wasm processor missing module bytes"))?;
        let bytes = Module::from_binary(engine, wasm_bytes)
            .map_err(|error| anyhow!("compile wasm module for serialization: {error}"))?
            .serialize()
            .map_err(|error| anyhow!("serialize compiled wasm module: {error}"))?;
        Ok(Some(bytes))
    }
}

struct PythonProcessorRuntime {
    instance: ProcessorInstance,
    interpreter: PythonInterpreter,
    _scope: PythonScope,
    tick_function: PyObjectRef,
    host: Rc<RefCell<HostBridgeState>>,
    watchdog: PythonWatchdog,
    active: bool,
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

    fn serialize_compiled_module(&self, _engine: &Engine) -> anyhow::Result<Option<Vec<u8>>> {
        Ok(None)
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
        register_host_functions(&mut linker);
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
                let compiled = if let Some(cache) = compiled_cache {
                    match validator.deserialize_cached_module(cache, instance.quota) {
                        Ok(module) => module,
                        Err(_) => validator
                            .validate_module(&instance.module, instance.quota)
                            .context("script module validation failed")?,
                    }
                } else {
                    validator
                        .validate_module(&instance.module, instance.quota)
                        .context("script module validation failed")?
                };
                let serialized = compiled
                    .serialize()
                    .map_err(|error| anyhow!("serialize compiled wasm module: {error}"))?;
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
                let module = Module::from_binary(&self.engine, wasm_bytes)
                    .unwrap_or_else(|error| panic!("compile script module for upsert: {error}"));
                self.upsert_wasm_compiled(instance, module)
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
        module: Module,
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
            module,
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

    #[must_use]
    pub fn iter(&self) -> impl Iterator<Item = (&ProcessorId, &ProcessorInstance)> {
        self.processors
            .iter()
            .map(|(id, processor)| (id, processor.instance()))
    }

    #[must_use]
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
        processor.serialize_compiled_module(&self.engine)
    }
}

fn instantiate_wasm_processor(
    engine: &Engine,
    linker: &Linker<WasmStoreData>,
    instance: ProcessorInstance,
    module: Module,
) -> anyhow::Result<WasmProcessorRuntime> {
    let mut store = Store::new(engine, WasmStoreData::for_instance(&instance));
    let runtime_instance = linker
        .instantiate(&mut store, &module)
        .map_err(|error| anyhow!("instantiate processor module: {error}"))?;
    let tick = runtime_instance
        .get_typed_func::<(), ()>(&mut store, "tick")
        .map_err(|error| {
            anyhow!("processor module must export `tick` with signature () -> (): {error}")
        })?;
    store.data_mut().memory = runtime_instance.get_memory(&mut store, "memory");
    Ok(WasmProcessorRuntime {
        instance,
        store,
        tick,
        active: false,
    })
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
    let scope_and_tick = interpreter.enter(|vm| {
        let scope = vm.new_scope_with_builtins();
        install_python_host_api(vm, &scope, Rc::clone(&host))?;
        let code = vm
            .compile(source, PythonMode::Exec, source_path.clone())
            .map_err(|error| vm.new_syntax_error(&error, Some(source)))?;
        vm.run_code_obj(code, scope.clone())?;
        let tick_function = scope.globals.get_item_opt("tick", vm)?.ok_or_else(|| {
            vm.new_name_error(
                "script must define tick()".to_owned(),
                vm.ctx.new_str("tick"),
            )
        })?;
        if !tick_function.is_callable() {
            return Err(vm.new_type_error("tick must be callable".to_owned()));
        }
        Ok::<_, PyBaseExceptionRef>((scope, tick_function))
    });
    let (scope, tick_function) = scope_and_tick
        .map_err(|error| anyhow!(format_python_exception_inner(&interpreter, &error)))?;

    Ok(PythonProcessorRuntime {
        instance,
        interpreter,
        _scope: scope,
        tick_function,
        host,
        watchdog: PythonWatchdog::new(signal_tx),
        active: false,
    })
}

fn install_python_host_api(
    vm: &PythonVm,
    scope: &PythonScope,
    host: Rc<RefCell<HostBridgeState>>,
) -> rustpython_vm::PyResult<()> {
    install_python_module(
        vm,
        scope,
        "system",
        [(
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
        )],
    )?;
    install_python_module(
        vm,
        scope,
        "sensor",
        [(
            "voxel",
            vm.new_function("voxel", {
                let host = Rc::clone(&host);
                move |dx: i32, dy: i32, dz: i32, vm: &PythonVm| -> rustpython_vm::PyResult<i32> {
                    host.borrow()
                        .sensor_voxel(dx, dy, dz)
                        .map(i32::from)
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
    Ok(())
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
    let millis = (budget.granted_fuel_per_tick / 500).clamp(2, 50);
    Duration::from_millis(millis)
}

fn register_host_functions(linker: &mut Linker<WasmStoreData>) {
    linker
        .func_wrap(
            "cosmos",
            "system_tick",
            |caller: Caller<'_, WasmStoreData>| -> wasmtime::Result<i64> {
                caller
                    .data()
                    .host
                    .system_tick()
                    .map_err(|error| wasmtime::Error::msg(error.to_string()))
            },
        )
        .expect("register system_tick host function");
    linker
        .func_wrap(
            "cosmos",
            "sensor_voxel",
            |caller: Caller<'_, WasmStoreData>,
             dx: i32,
             dy: i32,
             dz: i32|
             -> wasmtime::Result<i32> {
                caller
                    .data()
                    .host
                    .sensor_voxel(dx, dy, dz)
                    .map(i32::from)
                    .map_err(|error| wasmtime::Error::msg(error.to_string()))
            },
        )
        .expect("register sensor_voxel host function");
    linker
        .func_wrap(
            "cosmos",
            "builder_place",
            |mut caller: Caller<'_, WasmStoreData>,
             dx: i32,
             dy: i32,
             dz: i32,
             material: i32|
             -> wasmtime::Result<()> {
                caller
                    .data_mut()
                    .host
                    .builder_place(dx, dy, dz, material)
                    .map_err(|error| wasmtime::Error::msg(error.to_string()))
            },
        )
        .expect("register builder_place host function");
    linker
        .func_wrap(
            "cosmos",
            "builder_remove",
            |mut caller: Caller<'_, WasmStoreData>,
             dx: i32,
             dy: i32,
             dz: i32|
             -> wasmtime::Result<()> {
                caller
                    .data_mut()
                    .host
                    .builder_remove(dx, dy, dz)
                    .map_err(|error| wasmtime::Error::msg(error.to_string()))
            },
        )
        .expect("register builder_remove host function");
    linker
        .func_wrap(
            "cosmos",
            "robot_move",
            |mut caller: Caller<'_, WasmStoreData>,
             dx: i32,
             dy: i32,
             dz: i32|
             -> wasmtime::Result<()> {
                caller
                    .data_mut()
                    .host
                    .robot_move(dx, dy, dz)
                    .map_err(|error| wasmtime::Error::msg(error.to_string()))
            },
        )
        .expect("register robot_move host function");
    linker
        .func_wrap(
            "cosmos",
            "display_print",
            |mut caller: Caller<'_, WasmStoreData>, ptr: i32, len: i32| -> wasmtime::Result<()> {
                let text = read_guest_utf8(&mut caller, ptr, len)
                    .map_err(|error| wasmtime::Error::msg(error.to_string()))?;
                caller.data_mut().host.display_print(text);
                Ok(())
            },
        )
        .expect("register display_print host function");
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

fn read_guest_utf8(
    caller: &mut Caller<'_, WasmStoreData>,
    ptr: i32,
    len: i32,
) -> anyhow::Result<String> {
    let memory = guest_memory(caller)?;
    let start = usize::try_from(ptr).context("guest string pointer must be non-negative")?;
    let len = usize::try_from(len).context("guest string length must be non-negative")?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| anyhow!("guest string bounds overflowed"))?;
    let bytes = {
        let data = memory.data(caller);
        if end > data.len() {
            bail!(
                "guest string range {start}..{end} exceeds memory size {}",
                data.len()
            );
        }
        data[start..end].to_vec()
    };
    String::from_utf8(bytes).context("guest string must be valid UTF-8")
}

fn guest_memory(caller: &mut Caller<'_, WasmStoreData>) -> anyhow::Result<Memory> {
    caller.data().memory.clone().ok_or_else(|| {
        let id = caller.data().host.processor_id();
        let pos = caller.data().host.processor_pos();
        anyhow!("processor {id:?} at {pos:?} must export memory")
    })
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashMap;

    use cosmos_core::coord::WorldPos;
    use cosmos_core::script::ScriptLanguage;

    use crate::api::CellOffset;
    use crate::quota::{ComputeChip, GlobalScriptBudget, ScriptRuntimeBudget};
    use crate::runtime::{
        ProcessorId, ProcessorInstance, SCRIPT_SENSOR_RANGE, ScriptEffect, ScriptRuntime,
        ScriptTickContext, ScriptTickResult,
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

    fn script_module_wasm(pos: WorldPos, wat: &str) -> ScriptModule {
        ScriptModule {
            processor_pos: pos,
            language: ScriptLanguage::Wasm,
            wasm_bytes: Some(wat::parse_str(wat).expect("compile wat to wasm")),
        }
    }

    fn script_module_python(pos: WorldPos) -> ScriptModule {
        ScriptModule {
            processor_pos: pos,
            language: ScriptLanguage::Python,
            wasm_bytes: None,
        }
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
                    (func (export "tick"))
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
                                (func (export "tick"))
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
                            (import "cosmos" "builder_place" (func $builder_place (param i32 i32 i32 i32)))
                            (memory (export "memory") 1)
                            (func (export "tick")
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
                            (import "cosmos" "sensor_voxel" (func $sensor_voxel (param i32 i32 i32) (result i32)))
                            (func (export "tick")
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
                },
            )]),
        );
        assert!(matches!(results[0], ScriptTickResult::Trap(_)));
        assert!(!runtime.is_running(ProcessorId(9)));
        assert!(SCRIPT_SENSOR_RANGE < 17);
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
                },
            )]),
        );
        assert!(matches!(results[0], ScriptTickResult::Trap(_)));
        assert!(!runtime.is_running(ProcessorId(21)));
    }
}
