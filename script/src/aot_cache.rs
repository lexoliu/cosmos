use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, anyhow};
use rustc_hash::FxHashMap;
use wasmtime::Engine;
use wasmtime::component::Component;

const AOT_CACHE_FORMAT_TAG: &[u8] = b"cosmos-wasm-aot-v1";
static TEMP_ARTIFACT_SEQ: AtomicU64 = AtomicU64::new(0);

struct Blake3Hasher(blake3::Hasher);

impl Hasher for Blake3Hasher {
    fn finish(&self) -> u64 {
        let hash = self.0.finalize();
        u64::from_le_bytes(
            hash.as_bytes()[0..8]
                .try_into()
                .expect("8-byte hash prefix"),
        )
    }

    fn write(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }
}

/// Strictly local, ephemeral AOT compilation cache for Wasmtime components.
///
/// Security invariants:
/// - Never accepts precompiled native bytes from save files or network payloads.
/// - Keys entries by `blake3(format_tag || engine_precompile_compatibility_hash || component_bytes)`.
/// - Only deserializes artifacts whose exact `blake3` digest was recorded by this process's own
///   `Engine::precompile_component` invocation, guaranteeing foreign or tampered files on disk
///   can never reach `unsafe { Component::deserialize }`.
#[derive(Debug)]
pub struct LocalAotCache {
    cache_dir: PathBuf,
    /// Maps `cache_key -> blake3(precompiled_bytes)` for artifacts produced by this process.
    trusted_digests: RwLock<FxHashMap<[u8; 32], [u8; 32]>>,
}

impl LocalAotCache {
    /// Creates an ephemeral local AOT cache under `dirs::cache_dir()/cosmos/wasm-aot/`.
    #[must_use]
    pub fn default_ephemeral() -> Self {
        let base = dirs::cache_dir().unwrap_or_else(std::env::temp_dir);
        Self::with_dir(base.join("cosmos").join("wasm-aot"))
    }

    /// Creates a local AOT cache rooted at a specific directory (useful for isolated tests).
    #[must_use]
    pub fn with_dir(cache_dir: PathBuf) -> Self {
        Self {
            cache_dir,
            trusted_digests: RwLock::new(FxHashMap::default()),
        }
    }

    /// Returns the local cache directory path.
    #[must_use]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Computes the engine-fingerprinted cache key for a validated Wasm component payload.
    #[must_use]
    pub fn cache_key(engine: &Engine, component_bytes: &[u8]) -> [u8; 32] {
        let mut compat_hasher = Blake3Hasher(blake3::Hasher::new());
        engine
            .precompile_compatibility_hash()
            .hash(&mut compat_hasher);
        let engine_fingerprint = compat_hasher.0.finalize();

        let mut hasher = blake3::Hasher::new();
        hasher.update(AOT_CACHE_FORMAT_TAG);
        hasher.update(env!("CARGO_PKG_VERSION").as_bytes());
        hasher.update(engine_fingerprint.as_bytes());
        hasher.update(component_bytes);
        *hasher.finalize().as_bytes()
    }

    /// Returns the on-disk path for a given cache key.
    #[must_use]
    pub fn artifact_path(&self, key: &[u8; 32]) -> PathBuf {
        let hex = blake3::Hash::from_bytes(*key).to_hex();
        self.cache_dir.join(format!("{hex}.cwasm"))
    }

    /// Compiles `component_bytes` using `Engine::precompile_component` (or loads an identical
    /// artifact previously produced by this process in `cache_dir`), returning a validated
    /// `Component`.
    ///
    /// # Errors
    /// Returns an error if `component_bytes` fails Wasmtime component validation or compilation.
    ///
    /// # Panics
    /// Panics if the internal `RwLock` protecting trusted digests is poisoned.
    pub fn load_or_compile(
        &self,
        engine: &Engine,
        component_bytes: &[u8],
    ) -> anyhow::Result<Component> {
        let key = Self::cache_key(engine, component_bytes);
        let path = self.artifact_path(&key);

        if let Some(expected_digest) = self
            .trusted_digests
            .read()
            .expect("aot cache lock poisoned")
            .get(&key)
            .copied()
            && let Ok(cached_bytes) = fs::read(&path)
            && *blake3::hash(&cached_bytes).as_bytes() == expected_digest
        {
            // SAFETY: `cached_bytes` matches the cryptographic blake3 digest recorded immediately
            // after this process produced the bytes via `Engine::precompile_component` on an
            // engine with identical `precompile_compatibility_hash`.
            if let Ok(component) = unsafe { Component::deserialize(engine, &cached_bytes) } {
                return Ok(component);
            }
        }

        let precompiled = engine
            .precompile_component(component_bytes)
            .map_err(|error| anyhow!("validate/compile wasm component: {error}"))?;
        let digest = *blake3::hash(&precompiled).as_bytes();

        // Persist best-effort to local ephemeral cache dir; failure to write cache must not
        // prevent execution.
        if self.write_artifact_atomic(&path, &precompiled).is_ok() {
            self.trusted_digests
                .write()
                .expect("aot cache lock poisoned")
                .insert(key, digest);
        }

        // SAFETY: `precompiled` was just produced in-memory by `engine.precompile_component` on
        // this exact `Engine`.
        unsafe { Component::deserialize(engine, &precompiled) }
            .map_err(|error| anyhow!("instantiate freshly precompiled wasm component: {error}"))
    }

    fn write_artifact_atomic(&self, path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
        fs::create_dir_all(&self.cache_dir)
            .with_context(|| format!("create wasm aot cache dir {}", self.cache_dir.display()))?;
        let seq = TEMP_ARTIFACT_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = path.with_extension(format!("cwasm.tmp.{}.{seq}", std::process::id()));
        fs::write(&tmp_path, bytes)
            .with_context(|| format!("write temp wasm aot cache {}", tmp_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
        }
        fs::rename(&tmp_path, path)
            .with_context(|| format!("commit wasm aot cache {}", path.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    use wasmtime::{Config, Engine};

    use super::LocalAotCache;
    use crate::compile_wasm_component;

    fn test_engine() -> Engine {
        let mut config = Config::new();
        config.consume_fuel(true);
        config.wasm_component_model(true);
        Engine::new(&config).expect("engine")
    }

    fn temp_cache_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        std::env::temp_dir().join(format!("cosmos-aot-test-{tag}-{nanos}"))
    }

    #[test]
    fn local_aot_cache_compiles_caches_and_ignores_tampered_files() {
        let dir = temp_cache_dir("tamper");
        let cache = LocalAotCache::with_dir(dir.clone());
        let engine = test_engine();
        let component_bytes = compile_wasm_component(r#"(module (func (export "tick")))"#)
            .expect("compile component");

        let key = LocalAotCache::cache_key(&engine, &component_bytes);
        let artifact_path = cache.artifact_path(&key);

        // Pre-plant untrusted/corrupt bytes at the expected path BEFORE this process compiles.
        fs::create_dir_all(&dir).expect("create dir");
        fs::write(&artifact_path, b"UNTRUSTED_NATIVE_MACHINE_CODE_PAYLOAD").expect("plant file");

        // Must NOT deserialize the untrusted planted file; instead compiles cleanly from
        // validated component_bytes and overwrites with the local artifact.
        let _component = cache
            .load_or_compile(&engine, &component_bytes)
            .expect("must compile cleanly instead of deserializing untrusted file");

        // Now corrupt the cached file after compilation; next load must detect blake3 mismatch
        // and recompile safely rather than calling Component::deserialize on tampered bytes.
        fs::write(&artifact_path, b"TAMPERED_AFTER_COMPILE").expect("tamper file");
        let _component_again = cache
            .load_or_compile(&engine, &component_bytes)
            .expect("must detect tampered cache file and recompile");

        let _ = fs::remove_dir_all(&dir);
    }
}
