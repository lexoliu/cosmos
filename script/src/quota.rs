pub use cosmos_core::script::{ComputeChip, ScriptQuota};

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

    let mut grants = requested
        .into_iter()
        .map(|quota| {
            let scaled_numerator =
                u128::from(quota.fuel_per_tick) * u128::from(global.fuel_ceiling_per_tick);
            let granted = (scaled_numerator / u128::from(total_requested)) as u64;
            let remainder = (scaled_numerator % u128::from(total_requested)) as u64;
            (granted, remainder)
        })
        .collect::<Vec<_>>();

    let granted_total = grants.iter().map(|(granted, _)| *granted).sum::<u64>();
    let mut leftover = global
        .fuel_ceiling_per_tick
        .checked_sub(granted_total)
        .expect("scaled grants must never exceed global ceiling");
    let mut ranked = grants
        .iter()
        .enumerate()
        .map(|(index, (_, remainder))| (index, *remainder))
        .collect::<Vec<_>>();
    ranked.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    for (index, remainder) in ranked {
        if leftover == 0 {
            break;
        }
        if remainder == 0 {
            break;
        }
        grants[index].0 += 1;
        leftover -= 1;
    }
    grants
        .into_iter()
        .map(|(granted_fuel_per_tick, _)| ScriptRuntimeBudget {
            granted_fuel_per_tick,
            throttled: true,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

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

    proptest! {
        #[test]
        fn oversubscribed_allocation_never_exceeds_global_ceiling(
            requested in proptest::collection::vec(1u64..10_000, 1..64),
            fuel_ceiling_per_tick in 1u64..10_000,
        ) {
            let total_requested = requested.iter().sum::<u64>();
            prop_assume!(total_requested > fuel_ceiling_per_tick);
            let budgets = allocate_budget(
                requested.into_iter().map(|fuel_per_tick| super::ScriptQuota {
                    fuel_per_tick,
                    ..super::ScriptQuota::default()
                }),
                GlobalScriptBudget {
                    fuel_ceiling_per_tick,
                },
            );

            prop_assert!(budgets.iter().all(|budget| budget.throttled));
            prop_assert_eq!(
                budgets
                    .iter()
                    .map(|budget| budget.granted_fuel_per_tick)
                    .sum::<u64>(),
                fuel_ceiling_per_tick
            );
        }
    }
}
