#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlobalScriptBudget {
    pub fuel_ceiling_per_tick: u64,
}

impl Default for GlobalScriptBudget {
    fn default() -> Self {
        Self {
            fuel_ceiling_per_tick: 1_000_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScriptRuntimeBudget {
    pub granted_fuel_per_tick: u64,
    pub throttled: bool,
}

#[must_use]
pub fn allocate_budget(
    requested: impl IntoIterator<Item = ScriptQuota>,
    global: GlobalScriptBudget,
) -> Vec<ScriptRuntimeBudget> {
    let requested = requested.into_iter().collect::<Vec<_>>();
    let total_requested = requested
        .iter()
        .map(|quota| quota.fuel_per_tick)
        .sum::<u64>();
    if total_requested <= global.fuel_ceiling_per_tick {
        return requested
            .into_iter()
            .map(|quota| ScriptRuntimeBudget {
                granted_fuel_per_tick: quota.fuel_per_tick,
                throttled: false,
            })
            .collect();
    }

    requested
        .into_iter()
        .map(|quota| {
            let scaled = (u128::from(quota.fuel_per_tick)
                * u128::from(global.fuel_ceiling_per_tick)
                / u128::from(total_requested)) as u64;
            ScriptRuntimeBudget {
                granted_fuel_per_tick: scaled.max(1),
                throttled: true,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{ComputeChip, GlobalScriptBudget, allocate_budget};

    #[test]
    fn stronger_chips_grant_more_fuel() {
        assert!(
            ComputeChip::StoneLogic.quota().fuel_per_tick
                < ComputeChip::SiliconControl.quota().fuel_per_tick
        );
        assert!(
            ComputeChip::SiliconControl.quota().fuel_per_tick
                < ComputeChip::CryoCompute.quota().fuel_per_tick
        );
        assert!(
            ComputeChip::CryoCompute.quota().fuel_per_tick
                < ComputeChip::RadiationHardenedAi.quota().fuel_per_tick
        );
    }

    #[test]
    fn global_budget_throttles_when_oversubscribed() {
        let budgets = allocate_budget(
            [
                ComputeChip::CryoCompute.quota(),
                ComputeChip::CryoCompute.quota(),
            ],
            GlobalScriptBudget {
                fuel_ceiling_per_tick: 10_000,
            },
        );
        assert!(budgets.iter().all(|budget| budget.throttled));
        assert_eq!(
            budgets
                .iter()
                .map(|budget| budget.granted_fuel_per_tick)
                .sum::<u64>(),
            10_000
        );
    }
}
