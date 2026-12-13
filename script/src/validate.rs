use anyhow::{anyhow, bail};
use wasmtime::component::Component;

use cosmos_core::script::ScriptLanguage;

use crate::aot_cache::LocalAotCache;
use crate::quota::ScriptQuota;
use crate::script::{ScriptModule, ScriptSource};

/// Validates Wasm components and Python sources before instantiation.
///
/// Security invariant: `ScriptValidator` NEVER exposes a `Component::deserialize` entry point for
/// external bytes (save files or network payloads). All Wasm compilation goes through
/// [`LocalAotCache`], which only caches artifacts produced by the local process's
/// `Engine::precompile_component`.
#[derive(Debug)]
pub struct ScriptValidator {
    engine: wasmtime::Engine,
    aot_cache: LocalAotCache,
}

impl ScriptValidator {
    /// Creates a validator backed by a fuel-metered, component-model Wasmtime engine and the
    /// default ephemeral local AOT cache under `dirs::cache_dir()/cosmos/wasm-aot/`.
    ///
    /// # Errors
    /// Returns an error if the Wasmtime engine fails to initialize.
    pub fn new() -> anyhow::Result<Self> {
        Self::with_aot_cache(LocalAotCache::default_ephemeral())
    }

    /// Creates a validator using a specific ephemeral local AOT cache directory.
    ///
    /// # Errors
    /// Returns an error if the Wasmtime engine fails to initialize.
    pub fn with_aot_cache(aot_cache: LocalAotCache) -> anyhow::Result<Self> {
        let mut config = wasmtime::Config::new();
        config.consume_fuel(true);
        config.wasm_component_model(true);
        let engine = wasmtime::Engine::new(&config)
            .map_err(|error| anyhow!("create wasmtime engine: {error}"))?;
        Ok(Self { engine, aot_cache })
    }

    /// Validates a Wasm component against size/quota constraints and compiles it via the local
    /// ephemeral AOT cache.
    ///
    /// # Errors
    /// Returns an error if the module language/quota is invalid, exceeds size bounds, or fails
    /// Wasmtime component validation.
    pub fn validate_component(
        &self,
        module: &ScriptModule,
        quota: ScriptQuota,
    ) -> anyhow::Result<Component> {
        if module.language != ScriptLanguage::Wasm {
            bail!("wasm validator received non-wasm module");
        }
        validate_quota(quota)?;
        let wasm_bytes = module
            .wasm_bytes
            .as_deref()
            .ok_or_else(|| anyhow!("wasm module bytes are required for wasm validation"))?;
        if wasm_bytes.len() > quota.max_memory_bytes {
            bail!("wasm module exceeds max configured size");
        }
        self.aot_cache.load_or_compile(&self.engine, wasm_bytes)
    }

    /// Validates a Python script source (UTF-8, size bounds, and bytecode compilation).
    ///
    /// # Errors
    /// Returns an error if the source is non-UTF-8, exceeds `max_memory_bytes`, or has syntax errors.
    pub fn validate_python(&self, source: &ScriptSource, quota: ScriptQuota) -> anyhow::Result<()> {
        if source.language != ScriptLanguage::Python {
            bail!("python validator received non-python source");
        }
        validate_quota(quota)?;
        if source.source_code.len() > quota.max_memory_bytes {
            bail!("python source exceeds max configured size");
        }
        let text = std::str::from_utf8(&source.source_code)
            .map_err(|error| anyhow!("python source must be valid UTF-8: {error}"))?;
        rustpython_compiler::compile(
            text,
            rustpython_compiler::Mode::Exec,
            "<validate>".to_owned(),
            rustpython_compiler::CompileOpts::default(),
        )
        .map_err(|error| anyhow!("compile python source: {error}"))?;
        Ok(())
    }

    /// Returns the shared Wasmtime engine configured with deterministic fuel metering.
    #[must_use]
    pub const fn engine(&self) -> &wasmtime::Engine {
        &self.engine
    }

    /// Returns the local ephemeral AOT cache used by this validator.
    #[must_use]
    pub const fn aot_cache(&self) -> &LocalAotCache {
        &self.aot_cache
    }
}

fn validate_quota(quota: ScriptQuota) -> anyhow::Result<()> {
    if quota.fuel_per_tick == 0 {
        bail!("script quota must provide positive fuel_per_tick");
    }
    if quota.max_memory_bytes == 0 {
        bail!("script quota must provide positive max_memory_bytes");
    }
    if quota.max_table_elements == 0 {
        bail!("script quota must provide positive table capacity");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;
    use cosmos_core::script::ScriptLanguage;

    use crate::{ScriptModule, ScriptQuota, ScriptSource, ScriptValidator, compile_wasm_component};

    fn empty_wasm_module() -> Vec<u8> {
        compile_wasm_component(r#"(module (func (export "tick")))"#)
            .expect("compile empty processor component")
    }

    #[test]
    fn valid_wasm_module_passes_validation() {
        let validator = ScriptValidator::new().expect("validator");
        let module = ScriptModule {
            processor_pos: WorldPos { x: 0, y: 0, z: 0 },
            language: ScriptLanguage::Wasm,
            wasm_bytes: Some(empty_wasm_module()),
        };
        validator
            .validate_component(&module, ScriptQuota::default())
            .expect("component should validate");
    }

    #[test]
    fn oversized_module_is_rejected() {
        let validator = ScriptValidator::new().expect("validator");
        let module = ScriptModule {
            processor_pos: WorldPos { x: 0, y: 0, z: 0 },
            language: ScriptLanguage::Wasm,
            wasm_bytes: Some(empty_wasm_module()),
        };
        let quota = ScriptQuota {
            max_memory_bytes: 4,
            ..ScriptQuota::default()
        };
        let Err(error) = validator.validate_component(&module, quota) else {
            panic!("module should be rejected");
        };
        assert!(error.to_string().contains("exceeds max configured size"));
    }

    #[test]
    fn python_validation_checks_syntax_and_size() {
        let validator = ScriptValidator::new().expect("validator");
        let valid = ScriptSource {
            processor_pos: WorldPos { x: 0, y: 0, z: 0 },
            language: ScriptLanguage::Python,
            source_code: b"def tick():\n    pass\n".to_vec(),
        };
        validator
            .validate_python(&valid, ScriptQuota::default())
            .expect("valid python should pass");

        let invalid = ScriptSource {
            processor_pos: WorldPos { x: 0, y: 0, z: 0 },
            language: ScriptLanguage::Python,
            source_code: b"def tick(:\n".to_vec(),
        };
        validator
            .validate_python(&invalid, ScriptQuota::default())
            .expect_err("syntax error should fail");
    }
}
