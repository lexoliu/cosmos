//! Sandboxed dual-runtime scripting engine (`RustPython` + `Wasmtime`) driven by the canonical
//! `assets/wit/processor.wit` capability contract.

/// Local ephemeral Wasm AOT compilation cache.
pub mod aot_cache;
/// Typed script API records, enums, and request descriptors.
pub mod api;
/// Canonical `assets/wit/processor.wit` loader, component encoder, and 1:1 capability table.
pub mod component_api;
/// Unified gameplay host bridge shared by both `RustPython` and `Wasmtime` runtimes.
pub mod host;
mod python_sandbox;
/// Priority-sorted global compute budget, thermal/power/proximity derating, and circuit breaker.
pub mod quota;
/// Deterministic PCG64 PRNG seeded per `(world_seed, processor_pos, tick)`.
pub mod rng;
/// Dedicated script worker pool and multi-processor runtime coordinator.
pub mod runtime;
/// Script source and compiled module descriptors.
pub mod script;
/// Fail-fast Wasm and Python script validator (no untrusted native cache deserialization).
pub mod validate;
mod wasm_sandbox;

pub use aot_cache::LocalAotCache;
pub use api::{
    AgricultureActuator, AgricultureSensorKind, AgricultureSensorRequest, BeltRequest, CellOffset,
    ContainerRequest, CreatureInfo, HohmannPlan, MachineRequest, MachineStatus, OrbitElements,
    PowerRequest, RadarContact, ScriptApiRequest, ScriptLogLevel, ScriptVec3, SignalIoRequest,
    SorterRequest,
};
pub use component_api::{
    CapabilitySpec, PROCESSOR_WIT_SOURCE, PYTHON_CAPABILITY_MODULES, WIT_CAPABILITIES,
    compile_wasm_component, processor_world, verify_wit_capability_table,
};
pub use cosmos_core::script::ScriptLanguage;
pub use host::{
    ContainerItemSample, CreatureSensorSample, MechanicalSample, MechanicalSampleKind,
    OrbitContextSample, ProcessorId, ProcessorInstance, SCRIPT_ACTION_RANGE, SCRIPT_SENSOR_RANGE,
    ScriptEffect, ScriptTickContext, ScriptTickOutput, ScriptTickResult, ScriptTrap,
    SignalSampleKey, ThrusterSample, sensor_distance_ahead,
};
pub use quota::{
    ACTIVE_EFFECT_WINDOW_TICKS, CIRCUIT_BREAKER_MAX_TRAPS, CIRCUIT_BREAKER_WINDOW_TICKS,
    CircuitBreaker, ComputeChip, GlobalScriptBudget, PLAYER_PROXIMITY_CHUNKS,
    POWER_BROWNOUT_THRESHOLD, ProcessorBudgetRequest, ScriptPriority, ScriptQuota,
    ScriptRuntimeBudget, allocate_budget, allocate_prioritized_budgets, chip_thermal_band_kelvin,
    is_temperature_in_band,
};
pub use rng::ScriptRng;
pub use runtime::{ProcessorEnvironmentState, ScriptRuntime};
pub use script::{ScriptModule, ScriptSource};
pub use validate::ScriptValidator;
