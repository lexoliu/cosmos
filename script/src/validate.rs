use anyhow::{anyhow, bail};

use crate::quota::ScriptQuota;
use crate::script::ScriptModule;

#[derive(Debug)]
pub struct ScriptValidator {
    engine: wasmtime::Engine,
}

impl ScriptValidator {
    pub fn new() -> anyhow::Result<Self> {
        let mut config = wasmtime::Config::new();
        config.consume_fuel(true);
        config.epoch_interruption(true);
        let engine = wasmtime::Engine::new(&config)
            .map_err(|error| anyhow!("create wasmtime engine: {error}"))?;
        Ok(Self { engine })
    }

    pub fn validate_module(
        &self,
        module: &ScriptModule,
        quota: ScriptQuota,
    ) -> anyhow::Result<wasmtime::Module> {
        if quota.fuel_per_tick == 0 {
            bail!("script quota must provide positive fuel_per_tick");
        }
        if quota.max_table_elements == 0 {
            bail!("script quota must provide positive table capacity");
        }
        if module.wasm_bytes.len() > quota.max_memory_bytes {
            bail!("wasm module exceeds max configured size");
        }
        let compiled = wasmtime::Module::from_binary(&self.engine, &module.wasm_bytes)
            .map_err(|error| anyhow!("validate/compile wasm module: {error}"))?;
        Ok(compiled)
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;

    use crate::{ScriptModule, ScriptQuota, ScriptValidator};

    fn empty_wasm_module() -> Vec<u8> {
        vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]
    }

    #[test]
    fn valid_wasm_module_passes_validation() {
        let validator = ScriptValidator::new().expect("validator");
        let module = ScriptModule {
            processor_pos: WorldPos { x: 0, y: 0, z: 0 },
            wasm_bytes: empty_wasm_module(),
        };
        validator
            .validate_module(&module, ScriptQuota::default())
            .expect("module should validate");
    }

    #[test]
    fn oversized_module_is_rejected() {
        let validator = ScriptValidator::new().expect("validator");
        let module = ScriptModule {
            processor_pos: WorldPos { x: 0, y: 0, z: 0 },
            wasm_bytes: empty_wasm_module(),
        };
        let quota = ScriptQuota {
            max_memory_bytes: 4,
            ..ScriptQuota::default()
        };
        let error = validator
            .validate_module(&module, quota)
            .expect_err("module should be rejected");
        assert!(error.to_string().contains("exceeds max configured size"));
    }
}
