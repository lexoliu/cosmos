use rustc_hash::FxHashMap;

use anyhow::Context;
use cosmos_core::coord::WorldPos;

use crate::quota::{
    ComputeChip, GlobalScriptBudget, ScriptQuota, ScriptRuntimeBudget, allocate_budget,
};
use crate::script::{ScriptModule, ScriptSource};
use crate::validate::ScriptValidator;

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

#[derive(Debug, Default)]
pub struct ScriptRuntime {
    processors: FxHashMap<ProcessorId, ProcessorInstance>,
}

impl ScriptRuntime {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn validate_and_upsert(
        &mut self,
        validator: &ScriptValidator,
        instance: ProcessorInstance,
    ) -> anyhow::Result<()> {
        validator
            .validate_module(&instance.module, instance.quota)
            .context("script module validation failed")?;
        self.upsert(instance);
        Ok(())
    }

    pub fn upsert(&mut self, instance: ProcessorInstance) {
        self.processors.insert(instance.id, instance);
    }

    #[must_use]
    pub fn get(&self, id: ProcessorId) -> Option<&ProcessorInstance> {
        self.processors.get(&id)
    }

    #[must_use]
    pub fn allocated_budgets(
        &self,
        global: GlobalScriptBudget,
    ) -> FxHashMap<ProcessorId, ScriptRuntimeBudget> {
        let ids = self.processors.keys().copied().collect::<Vec<_>>();
        let budgets = allocate_budget(
            self.processors.values().map(|instance| instance.quota),
            global,
        );
        ids.into_iter().zip(budgets).collect()
    }

    #[must_use]
    pub fn iter(&self) -> impl Iterator<Item = (&ProcessorId, &ProcessorInstance)> {
        self.processors.iter()
    }

    pub fn remove(&mut self, id: ProcessorId) -> Option<ProcessorInstance> {
        self.processors.remove(&id)
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;

    use crate::quota::{ComputeChip, GlobalScriptBudget};
    use crate::runtime::{ProcessorId, ProcessorInstance, ScriptRuntime};
    use crate::script::{ScriptModule, ScriptSource};

    fn empty_module(pos: WorldPos) -> ScriptModule {
        ScriptModule {
            processor_pos: pos,
            wasm_bytes: vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00],
        }
    }

    fn empty_source(pos: WorldPos) -> ScriptSource {
        ScriptSource {
            processor_pos: pos,
            source_code: b"pass".to_vec(),
        }
    }

    #[test]
    fn processor_instance_inherits_chip_quota() {
        let pos = WorldPos { x: 0, y: 0, z: 0 };
        let instance = ProcessorInstance::new(
            ProcessorId(1),
            pos,
            ComputeChip::CryoCompute,
            empty_source(pos),
            empty_module(pos),
        );
        assert_eq!(instance.quota, ComputeChip::CryoCompute.quota());
    }

    #[test]
    fn runtime_allocates_global_budget_across_processors() {
        let mut runtime = ScriptRuntime::new();
        for id in 0..2 {
            let pos = WorldPos {
                x: i64::from(id),
                y: 0,
                z: 0,
            };
            runtime.upsert(ProcessorInstance::new(
                ProcessorId(id as u64),
                pos,
                ComputeChip::CryoCompute,
                empty_source(pos),
                empty_module(pos),
            ));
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
}
