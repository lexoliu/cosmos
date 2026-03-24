use std::collections::VecDeque;

use anyhow::anyhow;
use cosmos_core::coord::WorldPos;
use cosmos_core::script::{ComputeChip, ScriptLanguage};
use cosmos_net::ScriptId;
use cosmos_script::{ProcessorId, ProcessorInstance, ScriptModule, ScriptSource};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptMessageKind {
    Info,
    CompileError,
    ValidationError,
    RuntimeError,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptTerminalEntry {
    pub kind: ScriptMessageKind,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptProcessorState {
    pub id: ScriptId,
    pub pos: WorldPos,
    pub chip: ComputeChip,
    pub language: ScriptLanguage,
    pub source_code: String,
    pub wasm_bytes: Option<Vec<u8>>,
    pub compiled_cache: Option<Vec<u8>>,
    pub running: bool,
}

impl ScriptProcessorState {
    #[must_use]
    pub fn runtime_id(&self) -> ProcessorId {
        ProcessorId(self.id.0)
    }

    #[must_use]
    pub fn as_instance(&self) -> ProcessorInstance {
        ProcessorInstance::new(
            self.runtime_id(),
            self.pos,
            self.chip,
            ScriptSource {
                processor_pos: self.pos,
                language: self.language,
                source_code: self.source_code.clone().into_bytes(),
            },
            ScriptModule {
                processor_pos: self.pos,
                language: self.language,
                wasm_bytes: self.wasm_bytes.clone(),
            },
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptEditorState {
    pub pos: WorldPos,
    pub language: ScriptLanguage,
    pub source_code: String,
    pub chip: ComputeChip,
    pub running: bool,
    pub terminal: VecDeque<ScriptTerminalEntry>,
}

impl ScriptEditorState {
    #[must_use]
    pub fn new(
        pos: WorldPos,
        language: ScriptLanguage,
        chip: ComputeChip,
        source_code: String,
        running: bool,
    ) -> Self {
        Self {
            pos,
            language,
            source_code,
            chip,
            running,
            terminal: VecDeque::new(),
        }
    }

    pub fn push_terminal(&mut self, kind: ScriptMessageKind, text: impl Into<String>) {
        self.terminal.push_back(ScriptTerminalEntry {
            kind,
            text: text.into(),
        });
        while self.terminal.len() > 128 {
            let _ = self.terminal.pop_front();
        }
    }
}

pub fn compile_wasm_script(source: &str) -> anyhow::Result<Vec<u8>> {
    wat::parse_str(source).map_err(|error| anyhow!("compile WAT to wasm: {error}"))
}
