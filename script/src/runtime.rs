use rustc_hash::FxHashMap;

use cosmos_core::coord::WorldPos;

use crate::quota::ScriptQuota;
use crate::script::{ScriptModule, ScriptSource};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProcessorId(pub u64);

#[derive(Debug, Clone)]
pub struct ProcessorInstance {
    pub id: ProcessorId,
    pub pos: WorldPos,
    pub quota: ScriptQuota,
    pub source: ScriptSource,
    pub module: ScriptModule,
}

#[derive(Debug, Default)]
pub struct ScriptRuntime {
    processors: FxHashMap<ProcessorId, ProcessorInstance>,
}

impl ScriptRuntime {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn upsert(&mut self, instance: ProcessorInstance) {
        self.processors.insert(instance.id, instance);
    }

    #[must_use]
    pub fn get(&self, id: ProcessorId) -> Option<&ProcessorInstance> {
        self.processors.get(&id)
    }

    pub fn remove(&mut self, id: ProcessorId) -> Option<ProcessorInstance> {
        self.processors.remove(&id)
    }
}
