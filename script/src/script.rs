use cosmos_core::coord::WorldPos;
use cosmos_core::script::ScriptLanguage;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptSource {
    pub processor_pos: WorldPos,
    pub language: ScriptLanguage,
    pub source_code: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptModule {
    pub processor_pos: WorldPos,
    pub language: ScriptLanguage,
    pub wasm_bytes: Option<Vec<u8>>,
}
