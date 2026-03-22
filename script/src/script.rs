use cosmos_core::coord::WorldPos;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptSource {
    pub processor_pos: WorldPos,
    pub source_code: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptModule {
    pub processor_pos: WorldPos,
    pub wasm_bytes: Vec<u8>,
}
