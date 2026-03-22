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
        let engine = wasmtime::Engine::new(&config).map_err(|error| anyhow!("create wasmtime engine: {error}"))?;
        Ok(Self { engine })
    }

    pub fn validate_module(&self, module: &ScriptModule, quota: ScriptQuota) -> anyhow::Result<wasmtime::Module> {
        if module.wasm_bytes.len() > quota.max_memory_bytes {
            bail!("wasm module exceeds max configured size");
        }
        let compiled = wasmtime::Module::from_binary(&self.engine, &module.wasm_bytes)
            .map_err(|error| anyhow!("validate/compile wasm module: {error}"))?;
        Ok(compiled)
    }
}
