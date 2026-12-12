use std::sync::OnceLock;
use std::thread::{self, JoinHandle};

use anyhow::{Context, anyhow};
use flume::{Receiver, Sender};
use rustc_hash::FxHashMap;
use wasmtime::Engine;
use wasmtime::component::Component;

use cosmos_core::coord::WorldPos;
use cosmos_core::script::ScriptLanguage;

use crate::component_api::verify_wit_capability_table;
use crate::host::{ProcessorId, ProcessorInstance, ScriptTickContext, ScriptTickResult};
use crate::python_sandbox::PythonProcessorRuntime;
use crate::quota::{
    ACTIVE_EFFECT_WINDOW_TICKS, GlobalScriptBudget, ProcessorBudgetRequest, ScriptPriority,
    ScriptRuntimeBudget, allocate_prioritized_budgets,
};
use crate::validate::ScriptValidator;
use crate::wasm_sandbox::{WasmProcessorRuntime, build_wasm_linker};

static CAPABILITY_TABLE_VERIFIED: OnceLock<()> = OnceLock::new();

/// Per-processor environmental conditions supplied to priority-sorted budget allocation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProcessorEnvironmentState {
    /// Local power network satisfaction (`0.0..=1.0`). Values `< 0.5` derate to 50%.
    pub power_satisfaction: f32,
    /// Processor temperature in kelvin; outside chip band derates to 50%.
    pub temperature_k: f32,
    /// `true` when at least one player is within 128 chunks; `false` derates to 10%.
    pub player_within_128_chunks: bool,
}

impl Default for ProcessorEnvironmentState {
    fn default() -> Self {
        Self {
            power_satisfaction: 1.0,
            temperature_k: 293.15,
            player_within_128_chunks: true,
        }
    }
}

enum WorkerProcessor {
    Python(Box<PythonProcessorRuntime>),
    Wasm(Box<WasmProcessorRuntime>),
}

impl WorkerProcessor {
    fn set_active(&mut self, active: bool) {
        match self {
            Self::Python(p) => p.set_active(active),
            Self::Wasm(w) => w.set_active(active),
        }
    }

    fn is_active(&self) -> bool {
        match self {
            Self::Python(p) => p.is_active(),
            Self::Wasm(w) => w.is_active(),
        }
    }

    fn tick(
        &mut self,
        budget: ScriptRuntimeBudget,
        context: &ScriptTickContext,
    ) -> ScriptTickResult {
        match self {
            Self::Python(p) => p.tick(budget, context),
            Self::Wasm(w) => w.tick(budget, context),
        }
    }
}

enum WorkerCommand {
    UpsertPython {
        instance: Box<ProcessorInstance>,
        active: bool,
        reply: Sender<anyhow::Result<()>>,
    },
    UpsertWasm {
        instance: Box<ProcessorInstance>,
        component: Component,
        active: bool,
        reply: Sender<anyhow::Result<()>>,
    },
    SetActive {
        id: ProcessorId,
        active: bool,
        reply: Sender<bool>,
    },
    Remove {
        id: ProcessorId,
        reply: Sender<()>,
    },
    TickBatch {
        tasks: Vec<(ProcessorId, ScriptRuntimeBudget, ScriptTickContext)>,
        reply: Sender<Vec<ScriptTickResult>>,
    },
    Shutdown,
}

struct WorkerHandle {
    tx: Sender<WorkerCommand>,
    join: Option<JoinHandle<()>>,
}

impl WorkerHandle {
    fn spawn(worker_index: usize, engine: Engine) -> Self {
        let (tx, rx) = flume::unbounded::<WorkerCommand>();
        let join = thread::Builder::new()
            .name(format!("cosmos-script-{worker_index}"))
            .spawn(move || worker_loop(&engine, &rx))
            .expect("spawn dedicated cosmos-script worker thread");
        Self {
            tx,
            join: Some(join),
        }
    }
}

fn worker_loop(engine: &Engine, rx: &Receiver<WorkerCommand>) {
    let linker = build_wasm_linker(engine).expect("initialize worker wasm linker");
    let mut processors: FxHashMap<ProcessorId, WorkerProcessor> = FxHashMap::default();

    while let Ok(command) = rx.recv() {
        match command {
            WorkerCommand::UpsertPython {
                instance,
                active,
                reply,
            } => {
                let id = instance.id;
                let res = PythonProcessorRuntime::build(*instance).map(|mut runtime| {
                    runtime.set_active(active);
                    processors.insert(id, WorkerProcessor::Python(Box::new(runtime)));
                });
                let _ = reply.send(res);
            }
            WorkerCommand::UpsertWasm {
                instance,
                component,
                active,
                reply,
            } => {
                let id = instance.id;
                let res = WasmProcessorRuntime::instantiate(engine, &linker, &instance, &component)
                    .map(|mut runtime| {
                        runtime.set_active(active);
                        processors.insert(id, WorkerProcessor::Wasm(Box::new(runtime)));
                    });
                let _ = reply.send(res);
            }
            WorkerCommand::SetActive { id, active, reply } => {
                let existed = processors.get_mut(&id).is_some_and(|proc_state| {
                    proc_state.set_active(active);
                    true
                });
                let _ = reply.send(existed);
            }
            WorkerCommand::Remove { id, reply } => {
                processors.remove(&id);
                let _ = reply.send(());
            }
            WorkerCommand::TickBatch { tasks, reply } => {
                let mut results = Vec::with_capacity(tasks.len());
                for (id, budget, context) in tasks {
                    if let Some(proc_state) = processors.get_mut(&id)
                        && proc_state.is_active()
                    {
                        results.push(proc_state.tick(budget, &context));
                    }
                }
                let _ = reply.send(results);
            }
            WorkerCommand::Shutdown => break,
        }
    }
}

#[derive(Debug, Clone)]
struct ProcessorMeta {
    instance: ProcessorInstance,
    active: bool,
    life_support: bool,
    last_effect_tick: Option<u64>,
}

/// Multi-processor scripting runtime executing active Python and Wasm processors across a
/// dedicated script worker pool separate from simulation `rayon` workers.
///
/// Each worker thread owns its assigned Python and Wasm instances locally so `!Send`
/// interpreter state never crosses thread boundaries, while [`ScriptRuntime`] itself is `Send`.
pub struct ScriptRuntime {
    engine: Engine,
    workers: Vec<WorkerHandle>,
    processors: FxHashMap<ProcessorId, ProcessorMeta>,
    last_tick: u64,
}

const _: fn() = || {
    const fn assert_send<T: Send>() {}
    assert_send::<ScriptRuntime>();
};

impl std::fmt::Debug for ScriptRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScriptRuntime")
            .field("worker_count", &self.workers.len())
            .field("processor_count", &self.processors.len())
            .field("last_tick", &self.last_tick)
            .finish_non_exhaustive()
    }
}

impl Drop for ScriptRuntime {
    fn drop(&mut self) {
        for worker in &self.workers {
            let _ = worker.tx.send(WorkerCommand::Shutdown);
        }
        for worker in &mut self.workers {
            if let Some(join) = worker.join.take() {
                let _ = join.join();
            }
        }
    }
}

impl ScriptRuntime {
    /// Creates a runtime backed by a dedicated script worker pool sized for this host.
    #[must_use]
    pub fn new(engine: Engine) -> Self {
        let default_workers =
            thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(1, 4));
        Self::with_worker_count(engine, default_workers)
    }

    /// Creates a runtime with an explicit number of dedicated script worker threads (`>= 1`).
    ///
    /// # Panics
    /// Panics if the canonical WIT capability table check fails or worker thread creation fails.
    #[must_use]
    pub fn with_worker_count(engine: Engine, worker_count: usize) -> Self {
        CAPABILITY_TABLE_VERIFIED.get_or_init(|| {
            verify_wit_capability_table()
                .expect("WIT capability table must match assets/wit/processor.wit");
        });
        let count = worker_count.max(1);
        let workers = (0..count)
            .map(|idx| WorkerHandle::spawn(idx, engine.clone()))
            .collect();
        Self {
            engine,
            workers,
            processors: FxHashMap::default(),
            last_tick: 0,
        }
    }

    /// Returns the number of dedicated script worker threads in the pool.
    #[must_use]
    pub const fn worker_count(&self) -> usize {
        self.workers.len()
    }

    #[allow(clippy::cast_possible_truncation)]
    const fn worker_index(&self, id: ProcessorId) -> usize {
        (id.0 as usize) % self.workers.len()
    }

    /// Validates and installs (or replaces) a processor instance.
    ///
    /// Security invariant: Wasm compilation goes exclusively through `validator`'s local
    /// ephemeral AOT cache — untrusted precompiled caches from save files or network payloads
    /// are never accepted or deserialized.
    ///
    /// # Errors
    /// Returns an error if validation, top-level execution, Wasm instantiation, or worker
    /// communication fails.
    pub fn validate_and_upsert(
        &mut self,
        validator: &ScriptValidator,
        instance: ProcessorInstance,
    ) -> anyhow::Result<()> {
        let id = instance.id;
        let prev = self.processors.get(&id);
        let preserve_active = prev.is_some_and(|meta| meta.active);
        let preserve_life_support = prev.is_some_and(|meta| meta.life_support);
        let worker_idx = self.worker_index(id);

        match instance.module.language {
            ScriptLanguage::Python => {
                validator
                    .validate_python(&instance.source, instance.quota)
                    .context("python script validation failed")?;
                let (reply_tx, reply_rx) = flume::bounded(1);
                self.workers[worker_idx]
                    .tx
                    .send(WorkerCommand::UpsertPython {
                        instance: Box::new(instance.clone()),
                        active: preserve_active,
                        reply: reply_tx,
                    })
                    .map_err(|_| anyhow!("script worker channel disconnected"))?;
                reply_rx
                    .recv()
                    .map_err(|_| anyhow!("script worker dropped upsert reply"))??;
            }
            ScriptLanguage::Wasm => {
                let component = validator
                    .validate_component(&instance.module, instance.quota)
                    .context("wasm script component validation failed")?;
                let (reply_tx, reply_rx) = flume::bounded(1);
                self.workers[worker_idx]
                    .tx
                    .send(WorkerCommand::UpsertWasm {
                        instance: Box::new(instance.clone()),
                        component,
                        active: preserve_active,
                        reply: reply_tx,
                    })
                    .map_err(|_| anyhow!("script worker channel disconnected"))?;
                reply_rx
                    .recv()
                    .map_err(|_| anyhow!("script worker dropped upsert reply"))??;
            }
        }

        self.processors.insert(
            id,
            ProcessorMeta {
                instance,
                active: preserve_active,
                life_support: preserve_life_support,
                last_effect_tick: None,
            },
        );
        Ok(())
    }

    /// Convenience upsert for pre-validated test instances (panics on compilation error).
    ///
    /// # Panics
    /// Panics if compilation, instantiation, or worker communication fails.
    pub fn upsert(&mut self, instance: ProcessorInstance) {
        let id = instance.id;
        let prev = self.processors.get(&id);
        let preserve_active = prev.is_some_and(|meta| meta.active);
        let preserve_life_support = prev.is_some_and(|meta| meta.life_support);
        let worker_idx = self.worker_index(id);

        match instance.module.language {
            ScriptLanguage::Python => {
                let (reply_tx, reply_rx) = flume::bounded(1);
                self.workers[worker_idx]
                    .tx
                    .send(WorkerCommand::UpsertPython {
                        instance: Box::new(instance.clone()),
                        active: preserve_active,
                        reply: reply_tx,
                    })
                    .expect("script worker channel open");
                reply_rx
                    .recv()
                    .expect("script worker reply")
                    .unwrap_or_else(|error| panic!("compile python runtime for upsert: {error}"));
            }
            ScriptLanguage::Wasm => {
                let wasm_bytes = instance
                    .module
                    .wasm_bytes
                    .as_deref()
                    .expect("wasm processor missing module bytes");
                let component = Component::from_binary(&self.engine, wasm_bytes)
                    .unwrap_or_else(|error| panic!("compile script component for upsert: {error}"));
                let (reply_tx, reply_rx) = flume::bounded(1);
                self.workers[worker_idx]
                    .tx
                    .send(WorkerCommand::UpsertWasm {
                        instance: Box::new(instance.clone()),
                        component,
                        active: preserve_active,
                        reply: reply_tx,
                    })
                    .expect("script worker channel open");
                reply_rx
                    .recv()
                    .expect("script worker reply")
                    .unwrap_or_else(|error| panic!("instantiate wasm processor runtime: {error}"));
            }
        }

        self.processors.insert(
            id,
            ProcessorMeta {
                instance,
                active: preserve_active,
                life_support: preserve_life_support,
                last_effect_tick: None,
            },
        );
    }

    /// Looks up a processor instance by ID.
    #[must_use]
    pub fn get(&self, id: ProcessorId) -> Option<&ProcessorInstance> {
        self.processors.get(&id).map(|meta| &meta.instance)
    }

    /// Looks up a processor instance by world voxel coordinate.
    #[must_use]
    pub fn get_by_pos(&self, pos: WorldPos) -> Option<&ProcessorInstance> {
        self.processors
            .values()
            .find(|meta| meta.instance.pos == pos)
            .map(|meta| &meta.instance)
    }

    /// Returns whether the processor is currently running (`running == true`).
    #[must_use]
    pub fn is_running(&self, id: ProcessorId) -> bool {
        self.processors.get(&id).is_some_and(|meta| meta.active)
    }

    /// Marks or clears a processor's `LifeSupport` priority class.
    ///
    /// # Errors
    /// Returns an error if `id` is not registered in this runtime.
    pub fn set_life_support(&mut self, id: ProcessorId, life_support: bool) -> anyhow::Result<()> {
        let meta = self
            .processors
            .get_mut(&id)
            .ok_or_else(|| anyhow!("missing processor {id:?}"))?;
        meta.life_support = life_support;
        Ok(())
    }

    /// Returns the current computed priority class of a processor at `current_tick`.
    #[must_use]
    pub fn priority_of(&self, id: ProcessorId, current_tick: u64) -> Option<ScriptPriority> {
        let meta = self.processors.get(&id)?;
        Some(classify_priority(meta, current_tick))
    }

    /// Starts a processor and resets its circuit-breaker trap window.
    ///
    /// # Errors
    /// Returns an error if `id` is not registered or the worker channel is disconnected.
    pub fn start(&mut self, id: ProcessorId) -> anyhow::Result<()> {
        self.set_active(id, true)
    }

    /// Stops a processor so it consumes zero global budget.
    ///
    /// # Errors
    /// Returns an error if `id` is not registered or the worker channel is disconnected.
    pub fn stop(&mut self, id: ProcessorId) -> anyhow::Result<()> {
        self.set_active(id, false)
    }

    fn set_active(&mut self, id: ProcessorId, active: bool) -> anyhow::Result<()> {
        let worker_idx = self.worker_index(id);
        let meta = self
            .processors
            .get_mut(&id)
            .ok_or_else(|| anyhow!("missing processor {id:?}"))?;
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.workers[worker_idx]
            .tx
            .send(WorkerCommand::SetActive {
                id,
                active,
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("script worker channel disconnected"))?;
        let existed = reply_rx
            .recv()
            .map_err(|_| anyhow!("script worker dropped set_active reply"))?;
        if !existed {
            return Err(anyhow!("worker missing processor {id:?}"));
        }
        meta.active = active;
        Ok(())
    }

    /// Computes priority-sorted per-processor budgets for `current_tick`, respecting:
    /// - Stopped processors consume 0 budget,
    /// - `LifeSupport > Active > Idle` priority ordering,
    /// - Power brownout (`< 0.5`) / thermal out-of-band (`50%`) and distant (`> 128 chunks` -> `10%`) derating.
    #[must_use]
    pub fn allocated_budgets_for_tick(
        &self,
        current_tick: u64,
        global: GlobalScriptBudget,
        environments: &FxHashMap<ProcessorId, ProcessorEnvironmentState>,
    ) -> FxHashMap<ProcessorId, ScriptRuntimeBudget> {
        let mut ordered: Vec<(ProcessorId, &ProcessorMeta)> = self
            .processors
            .iter()
            .map(|(&id, meta)| (id, meta))
            .collect();
        ordered.sort_by_key(|(id, _)| *id);

        let requests: Vec<ProcessorBudgetRequest> = ordered
            .iter()
            .map(|(id, meta)| {
                let env = environments.get(id).copied().unwrap_or_default();
                ProcessorBudgetRequest {
                    processor_id: id.0,
                    chip: meta.instance.chip,
                    quota: meta.instance.quota,
                    priority: classify_priority(meta, current_tick),
                    running: meta.active,
                    power_satisfaction: env.power_satisfaction,
                    temperature_k: env.temperature_k,
                    player_within_128_chunks: env.player_within_128_chunks,
                }
            })
            .collect();

        let grants = allocate_prioritized_budgets(&requests, global);
        ordered.into_iter().map(|(id, _)| id).zip(grants).collect()
    }

    /// Computes priority-sorted budgets using default nominal environmental conditions.
    #[must_use]
    pub fn allocated_budgets(
        &self,
        global: GlobalScriptBudget,
    ) -> FxHashMap<ProcessorId, ScriptRuntimeBudget> {
        self.allocated_budgets_for_tick(self.last_tick, global, &FxHashMap::default())
    }

    /// Iterates over all installed processors.
    pub fn iter(&self) -> impl Iterator<Item = (&ProcessorId, &ProcessorInstance)> {
        self.processors
            .iter()
            .map(|(id, meta)| (id, &meta.instance))
    }

    /// Iterates over currently running processors.
    pub fn active_processors(&self) -> impl Iterator<Item = (&ProcessorId, &ProcessorInstance)> {
        self.processors
            .iter()
            .filter(|(_, meta)| meta.active)
            .map(|(id, meta)| (id, &meta.instance))
    }

    /// Dispatches all active processors across the dedicated script worker pool in parallel and
    /// returns results sorted deterministically by [`ProcessorId`].
    ///
    /// # Panics
    /// Panics if an active processor is missing an entry in `budgets` or `contexts`, or if a
    /// worker thread disconnected unexpectedly.
    pub fn tick(
        &mut self,
        budgets: &FxHashMap<ProcessorId, ScriptRuntimeBudget>,
        mut contexts: FxHashMap<ProcessorId, ScriptTickContext>,
    ) -> Vec<ScriptTickResult> {
        let mut active_ids: Vec<ProcessorId> = self
            .processors
            .iter()
            .filter_map(|(&id, meta)| meta.active.then_some(id))
            .collect();
        active_ids.sort();

        if active_ids.is_empty() {
            return Vec::new();
        }

        let mut per_worker: Vec<Vec<(ProcessorId, ScriptRuntimeBudget, ScriptTickContext)>> =
            (0..self.workers.len()).map(|_| Vec::new()).collect();
        let mut observed_tick = self.last_tick;

        for id in active_ids {
            let budget = *budgets
                .get(&id)
                .unwrap_or_else(|| panic!("missing script budget for active processor {id:?}"));
            let context = contexts
                .remove(&id)
                .unwrap_or_else(|| panic!("missing tick context for active processor {id:?}"));
            observed_tick = observed_tick.max(context.tick);
            let worker_idx = self.worker_index(id);
            per_worker[worker_idx].push((id, budget, context));
        }
        self.last_tick = observed_tick;

        // Fan out batches to dedicated worker threads in parallel.
        let mut pending_replies = Vec::new();
        for (worker_idx, tasks) in per_worker.into_iter().enumerate() {
            if tasks.is_empty() {
                continue;
            }
            let (reply_tx, reply_rx) = flume::bounded(1);
            self.workers[worker_idx]
                .tx
                .send(WorkerCommand::TickBatch {
                    tasks,
                    reply: reply_tx,
                })
                .expect("script worker channel disconnected during tick");
            pending_replies.push(reply_rx);
        }

        let mut results = Vec::new();
        for rx in pending_replies {
            let batch = rx
                .recv()
                .expect("script worker dropped tick reply unexpectedly");
            results.extend(batch);
        }

        // Update metadata (circuit-breaker halt state + last-effect tick) and sort deterministically.
        for result in &results {
            match result {
                ScriptTickResult::Output(output) => {
                    if output
                        .effects
                        .iter()
                        .any(crate::host::ScriptEffect::is_active_output)
                        && let Some(meta) = self.processors.get_mut(&output.processor)
                    {
                        meta.last_effect_tick = Some(observed_tick);
                    }
                }
                ScriptTickResult::Trap(trap) => {
                    if trap.circuit_breaker_tripped
                        && let Some(meta) = self.processors.get_mut(&trap.processor)
                    {
                        meta.active = false;
                    }
                }
            }
        }

        results.sort_by_key(|result| match result {
            ScriptTickResult::Output(o) => o.processor,
            ScriptTickResult::Trap(t) => t.processor,
        });

        results
    }

    /// Removes a processor from its worker and returns its configuration.
    pub fn remove(&mut self, id: ProcessorId) -> Option<ProcessorInstance> {
        let meta = self.processors.remove(&id)?;
        let worker_idx = self.worker_index(id);
        let (reply_tx, reply_rx) = flume::bounded(1);
        let _ = self.workers[worker_idx].tx.send(WorkerCommand::Remove {
            id,
            reply: reply_tx,
        });
        let _ = reply_rx.recv();
        Some(meta.instance)
    }
}

fn classify_priority(meta: &ProcessorMeta, current_tick: u64) -> ScriptPriority {
    if meta.life_support {
        ScriptPriority::LifeSupport
    } else if meta
        .last_effect_tick
        .is_some_and(|t| current_tick.saturating_sub(t) <= ACTIVE_EFFECT_WINDOW_TICKS)
    {
        ScriptPriority::Active
    } else {
        ScriptPriority::Idle
    }
}
