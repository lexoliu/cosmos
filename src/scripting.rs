use std::collections::VecDeque;

use cosmos_core::coord::WorldPos;
use cosmos_core::script::{ComputeChip, ScriptLanguage};
use cosmos_net::ScriptId;
use cosmos_script::{
    ProcessorId, ProcessorInstance, ScriptModule, ScriptSource, compile_wasm_component,
};

/// Severity category for an entry in the script editor terminal log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptMessageKind {
    /// Informational status message.
    Info,
    /// Script compilation error.
    CompileError,
    /// Capability or schema validation error.
    ValidationError,
    /// Runtime execution error.
    RuntimeError,
}

/// Single output line recorded in a processor's terminal buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptTerminalEntry {
    /// Severity category of the message.
    pub kind: ScriptMessageKind,
    /// Formatted diagnostic or output text.
    pub text: String,
}

/// Client-side state for an in-world programmable processor block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptProcessorState {
    /// Network identifier for this script processor.
    pub id: ScriptId,
    /// World voxel coordinates of the processor block.
    pub pos: WorldPos,
    /// Compute chip tier controlling instruction and memory quotas.
    pub chip: ComputeChip,
    /// Active scripting language for this processor.
    pub language: ScriptLanguage,
    /// Current source code buffer in the editor.
    pub editor_buffer: String,
    /// Compiled WebAssembly component bytes, if available.
    pub wasm_bytes: Option<Vec<u8>>,
    /// Whether the processor is currently executing each tick.
    pub running: bool,
}

impl ScriptProcessorState {
    /// Convert the network script identifier into a runtime [`ProcessorId`].
    #[must_use]
    pub const fn runtime_id(&self) -> ProcessorId {
        ProcessorId(self.id.0)
    }

    /// Build a [`ProcessorInstance`] snapshot from the current processor state.
    #[must_use]
    pub fn as_instance(&self) -> ProcessorInstance {
        ProcessorInstance::new(
            self.runtime_id(),
            self.pos,
            self.chip,
            ScriptSource {
                processor_pos: self.pos,
                language: self.language,
                source_code: self.editor_buffer.clone().into_bytes(),
            },
            ScriptModule {
                processor_pos: self.pos,
                language: self.language,
                wasm_bytes: self.wasm_bytes.clone(),
            },
        )
    }
}

/// UI state for the script editor overlay bound to a processor block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptEditorState {
    /// World voxel coordinates of the edited processor.
    pub pos: WorldPos,
    /// Scripting language selected in the editor.
    pub language: ScriptLanguage,
    /// Editable source code text buffer.
    pub editor_buffer: String,
    /// Compute chip tier of the target processor.
    pub chip: ComputeChip,
    /// Whether the target processor is currently running.
    pub running: bool,
    /// Bounded ring of recent terminal output entries.
    pub terminal: VecDeque<ScriptTerminalEntry>,
}

impl ScriptEditorState {
    /// Create a new script editor state with an empty terminal history.
    #[must_use]
    pub const fn new(
        pos: WorldPos,
        language: ScriptLanguage,
        chip: ComputeChip,
        editor_buffer: String,
        running: bool,
    ) -> Self {
        Self {
            pos,
            language,
            editor_buffer,
            chip,
            running,
            terminal: VecDeque::new(),
        }
    }

    /// Append a message to the editor terminal, evicting the oldest entries past 128 items.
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

/// Compile WAT or WebAssembly source text in `editor_buffer` into a component binary.
///
/// # Errors
///
/// Returns an error if parsing or component compilation fails.
pub fn compile_wasm_program(editor_buffer: &str) -> anyhow::Result<Vec<u8>> {
    compile_wasm_component(editor_buffer)
}
