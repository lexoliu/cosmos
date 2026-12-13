use bitcode::{Decode, Encode};
use serde::{Deserialize, Serialize};

/// Per-tick deterministic execution limits for a programmable processor block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScriptQuota {
    /// Maximum deterministic instruction fuel consumed per simulation tick.
    pub fuel_per_tick: u64,
    /// Maximum linear or VM heap memory in bytes.
    pub max_memory_bytes: usize,
    /// Maximum Wasm table elements permitted for the instance.
    pub max_table_elements: u32,
}

impl Default for ScriptQuota {
    fn default() -> Self {
        ComputeChip::SiliconControl.quota()
    }
}

/// Supported processor scripting runtimes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub enum ScriptLanguage {
    /// Deterministic `RustPython` source program.
    Python,
    /// Sandboxed WebAssembly component program.
    Wasm,
}

impl ScriptLanguage {
    /// Returns the canonical lowercase identifier for this script language.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Wasm => "wasm",
        }
    }
}

/// Python script source payload stored for a processor block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct PythonSource {
    /// UTF-8 Python source code.
    pub source_text: String,
}

/// Compiled WebAssembly component payload stored for a processor block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct WasmComponent {
    /// Raw WebAssembly component binary bytes.
    pub component_bytes: Vec<u8>,
}

/// Program artifact loaded onto a processor block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub enum ScriptProgram {
    /// Python source program.
    Python(PythonSource),
    /// WebAssembly component binary program.
    Wasm(WasmComponent),
}

impl ScriptProgram {
    /// Returns the scripting language corresponding to this program variant.
    #[must_use]
    pub const fn language(&self) -> ScriptLanguage {
        match self {
            Self::Python(_) => ScriptLanguage::Python,
            Self::Wasm(_) => ScriptLanguage::Wasm,
        }
    }
}

/// Hardware tier of a programmable processor chip, determining its [`ScriptQuota`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub enum ComputeChip {
    /// Low-power mechanical/stone logic tier.
    StoneLogic,
    /// Standard silicon microcontroller tier.
    SiliconControl,
    /// Cryogenically cooled high-throughput compute tier.
    CryoCompute,
    /// Radiation-hardened autonomous AI compute tier.
    RadiationHardenedAi,
}

impl ComputeChip {
    /// Returns the fixed execution quota enforced for this chip tier.
    #[must_use]
    pub const fn quota(self) -> ScriptQuota {
        match self {
            Self::StoneLogic => ScriptQuota {
                fuel_per_tick: 1_000,
                max_memory_bytes: 2 * 1024 * 1024,
                max_table_elements: 128,
            },
            Self::SiliconControl => ScriptQuota {
                fuel_per_tick: 10_000,
                max_memory_bytes: 16 * 1024 * 1024,
                max_table_elements: 1_024,
            },
            Self::CryoCompute => ScriptQuota {
                fuel_per_tick: 50_000,
                max_memory_bytes: 64 * 1024 * 1024,
                max_table_elements: 4_096,
            },
            Self::RadiationHardenedAi => ScriptQuota {
                fuel_per_tick: 200_000,
                max_memory_bytes: 256 * 1024 * 1024,
                max_table_elements: 16_384,
            },
        }
    }

    /// Returns the canonical `snake_case` identifier for this chip tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StoneLogic => "stone_logic",
            Self::SiliconControl => "silicon_control",
            Self::CryoCompute => "cryo_compute",
            Self::RadiationHardenedAi => "radiation_hardened_ai",
        }
    }
}
