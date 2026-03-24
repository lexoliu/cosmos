use bitcode::{Decode, Encode};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScriptQuota {
    pub fuel_per_tick: u64,
    pub max_memory_bytes: usize,
    pub max_table_elements: u32,
}

impl Default for ScriptQuota {
    fn default() -> Self {
        ComputeChip::SiliconControl.quota()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub enum ScriptLanguage {
    Python,
    Wasm,
}

impl ScriptLanguage {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Wasm => "wasm",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct PythonSource {
    pub source_text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct WasmComponent {
    pub component_bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub enum ScriptProgram {
    Python(PythonSource),
    Wasm(WasmComponent),
}

impl ScriptProgram {
    #[must_use]
    pub const fn language(&self) -> ScriptLanguage {
        match self {
            Self::Python(_) => ScriptLanguage::Python,
            Self::Wasm(_) => ScriptLanguage::Wasm,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub enum ComputeChip {
    StoneLogic,
    SiliconControl,
    CryoCompute,
    RadiationHardenedAi,
}

impl ComputeChip {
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
