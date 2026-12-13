use cosmos_core::coord::WorldPos;
use cosmos_core::script::ScriptLanguage;

/// Player-authored script source associated with a processor block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptSource {
    /// World voxel position of the processor block.
    pub processor_pos: WorldPos,
    /// Target script runtime language.
    pub language: ScriptLanguage,
    /// Raw UTF-8 source text bytes (Python source or Wasm editor text).
    pub source_code: Vec<u8>,
}

/// Executable script module payload associated with a processor block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptModule {
    /// World voxel position of the processor block.
    pub processor_pos: WorldPos,
    /// Target script runtime language.
    pub language: ScriptLanguage,
    /// Validated Wasm component bytes (`None` for Python processors).
    pub wasm_bytes: Option<Vec<u8>>,
}
