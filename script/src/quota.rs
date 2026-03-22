#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScriptQuota {
    pub fuel_per_tick: u64,
    pub max_memory_bytes: usize,
    pub max_table_elements: u32,
}

impl Default for ScriptQuota {
    fn default() -> Self {
        Self {
            fuel_per_tick: 10_000,
            max_memory_bytes: 16 * 1024 * 1024,
            max_table_elements: 1024,
        }
    }
}
