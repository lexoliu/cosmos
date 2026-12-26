use std::collections::VecDeque;

pub use cosmos_core::script::{ComputeChip, ScriptQuota};

/// Number of ticks (10 seconds at 20 Hz) during which a processor that emitted state-changing
/// effects is classified as [`ScriptPriority::Active`].
pub const ACTIVE_EFFECT_WINDOW_TICKS: u64 = 200;

/// Sliding window in ticks (60 seconds at 20 Hz) for the 3-traps circuit breaker.
pub const CIRCUIT_BREAKER_WINDOW_TICKS: u64 = 1_200;

/// Number of traps within [`CIRCUIT_BREAKER_WINDOW_TICKS`] that trips the circuit breaker.
pub const CIRCUIT_BREAKER_MAX_TRAPS: usize = 3;

/// Maximum chunk radius considered "near a player" for full script budget (beyond this, 10%).
pub const PLAYER_PROXIMITY_CHUNKS: u32 = 128;

/// Power satisfaction threshold below which a processor starts at 50% nominal chip budget.
pub const POWER_BROWNOUT_THRESHOLD: f32 = 0.5;

/// Global deterministic script fuel/step ceiling per 20 Hz engine tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlobalScriptBudget {
    /// Total fuel/step units available across all active processors in a single tick.
    pub fuel_ceiling_per_tick: u64,
}

impl Default for GlobalScriptBudget {
    fn default() -> Self {
        Self {
            fuel_ceiling_per_tick: 1_000_000,
        }
    }
}

/// Priority class governing deterministic budget trimming when oversubscribed.
///
/// Ordered from lowest (`Idle`) to highest (`LifeSupport`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum ScriptPriority {
    /// Scripts polling without producing state-changing output in the last 200 ticks.
    #[default]
    Idle = 0,
    /// Scripts that produced actuator/signal/display effects within the last 200 ticks.
    Active = 1,
    /// Processors flagged as life-support critical (oxygen, pressurisation, thermal regulation).
    LifeSupport = 2,
}

/// Per-processor scheduling metadata used by priority-sorted [`allocate_prioritized_budgets`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProcessorBudgetRequest {
    /// Deterministic processor tie-breaker key.
    pub processor_id: u64,
    /// Installed compute chip tier.
    pub chip: ComputeChip,
    /// Nominal chip quota.
    pub quota: ScriptQuota,
    /// Priority class (`LifeSupport > Active > Idle`).
    pub priority: ScriptPriority,
    /// Whether the processor is currently running (`running == true`). Stopped processors get 0.
    pub running: bool,
    /// Local power network satisfaction (`0.0..=1.0`). Values `< 0.5` derate to 50%.
    pub power_satisfaction: f32,
    /// Processor temperature in kelvin; values outside the chip's thermal band derate to 50%.
    pub temperature_k: f32,
    /// Whether any player is within 128 chunks; `false` derates budget to 10%.
    pub player_within_128_chunks: bool,
}

impl ProcessorBudgetRequest {
    /// Constructs a nominal running request at room temperature with full power and nearby player.
    #[must_use]
    pub const fn nominal(processor_id: u64, chip: ComputeChip, priority: ScriptPriority) -> Self {
        Self {
            processor_id,
            chip,
            quota: chip.quota(),
            priority,
            running: true,
            power_satisfaction: 1.0,
            temperature_k: 293.15,
            player_within_128_chunks: true,
        }
    }

    /// Computes the pre-ceiling effective budget after power/thermal and proximity derating.
    #[must_use]
    pub fn effective_fuel_request(&self) -> (u64, bool) {
        if !self.running || self.quota.fuel_per_tick == 0 {
            return (0, false);
        }
        let mut effective = self.quota.fuel_per_tick;
        let mut derated = false;

        let power_brownout = !self.power_satisfaction.is_finite()
            || self.power_satisfaction < POWER_BROWNOUT_THRESHOLD;
        let thermal_fault = !is_temperature_in_band(self.chip, self.temperature_k);
        if power_brownout || thermal_fault {
            effective = (effective / 2).max(1);
            derated = true;
        }

        if !self.player_within_128_chunks {
            effective = (effective / 10).max(1);
            derated = true;
        }

        (effective, derated)
    }
}

/// Returns the `(min_k, max_k)` thermal operating band in kelvin for a compute chip tier.
#[must_use]
pub const fn chip_thermal_band_kelvin(chip: ComputeChip) -> (f32, f32) {
    match chip {
        ComputeChip::StoneLogic => (240.0, 360.0),
        ComputeChip::SiliconControl => (250.0, 350.0),
        ComputeChip::CryoCompute => (50.0, 273.15),
        ComputeChip::RadiationHardenedAi => (150.0, 450.0),
    }
}

/// Returns whether `temperature_k` lies within the compute chip's thermal operating band.
#[must_use]
pub fn is_temperature_in_band(chip: ComputeChip, temperature_k: f32) -> bool {
    if !temperature_k.is_finite() {
        return false;
    }
    let (min_k, max_k) = chip_thermal_band_kelvin(chip);
    temperature_k >= min_k && temperature_k <= max_k
}

/// Granted fuel/step budget for a single processor on a single tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScriptRuntimeBudget {
    /// Deterministic fuel (Wasm) or bytecode step (Python) allowance for this tick.
    pub granted_fuel_per_tick: u64,
    /// `true` when granted budget is below the chip's nominal `fuel_per_tick`.
    pub throttled: bool,
}

/// Allocates per-processor budgets using the spec 08 priority sort and bottom-up trimming:
///
/// 1. Stopped (`running == false`) processors receive `0` budget and do not consume global ceiling.
/// 2. Active processors apply power (`satisfaction < 0.5`) / thermal band (`50%`) and region
///    proximity (`!player_within_128_chunks` -> `10%`) derating.
/// 3. If `Σ effective > global.fuel_ceiling_per_tick`, processors are sorted highest-priority first
///    (`LifeSupport > Active > Idle`, non-derated before derated, ascending `processor_id`) and
///    excess is trimmed deterministically from the bottom of the sorted list until
///    `Σ granted <= global.fuel_ceiling_per_tick`.
#[must_use]
pub fn allocate_prioritized_budgets(
    requests: &[ProcessorBudgetRequest],
    global: GlobalScriptBudget,
) -> Vec<ScriptRuntimeBudget> {
    let mut grants = Vec::with_capacity(requests.len());
    let mut active_indices = Vec::new();
    let mut total_requested: u64 = 0;

    for (index, req) in requests.iter().enumerate() {
        let (effective, derated) = req.effective_fuel_request();
        grants.push(ScriptRuntimeBudget {
            granted_fuel_per_tick: effective,
            throttled: derated,
        });
        if req.running && effective > 0 {
            total_requested = total_requested.saturating_add(effective);
            active_indices.push((index, req.priority, !derated, req.processor_id));
        }
    }

    if total_requested <= global.fuel_ceiling_per_tick {
        return grants;
    }

    // Sort highest priority first: LifeSupport > Active > Idle, non-derated > derated, lowest id first.
    active_indices.sort_by(|left, right| {
        right
            .1
            .cmp(&left.1)
            .then_with(|| right.2.cmp(&left.2))
            .then_with(|| left.3.cmp(&right.3))
    });

    // Trim from the bottom of the sorted list until sum <= ceiling.
    let mut excess = total_requested - global.fuel_ceiling_per_tick;
    for &(index, _, _, _) in active_indices.iter().rev() {
        if excess == 0 {
            break;
        }
        let grant = &mut grants[index];
        let cut = excess.min(grant.granted_fuel_per_tick);
        grant.granted_fuel_per_tick -= cut;
        grant.throttled = true;
        excess -= cut;
    }

    grants
}

/// Simple proportional allocator retained for quota-only callers without priority metadata.
///
/// # Panics
/// Cannot panic; scaled grants are mathematically bounded by `global.fuel_ceiling_per_tick`.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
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
        if leftover == 0 || remainder == 0 {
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

/// Sliding-window circuit breaker: 3 traps within 1 200 ticks (60 s at 20 Hz) halts the processor.
#[derive(Debug, Clone, Default)]
pub struct CircuitBreaker {
    trap_ticks: VecDeque<u64>,
}

impl CircuitBreaker {
    /// Records a trap at `current_tick`, evicting entries older than 1 200 ticks.
    ///
    /// Returns `(recent_trap_count, tripped)`.
    pub fn record_trap(&mut self, current_tick: u64) -> (usize, bool) {
        let cutoff = current_tick.saturating_sub(CIRCUIT_BREAKER_WINDOW_TICKS);
        while let Some(&oldest) = self.trap_ticks.front() {
            if oldest < cutoff {
                self.trap_ticks.pop_front();
            } else {
                break;
            }
        }
        self.trap_ticks.push_back(current_tick);
        let count = self.trap_ticks.len();
        (count, count >= CIRCUIT_BREAKER_MAX_TRAPS)
    }

    /// Clears recorded traps (e.g., when the owner explicitly restarts a processor).
    pub fn reset(&mut self) {
        self.trap_ticks.clear();
    }

    /// Returns the number of traps currently inside the sliding window.
    #[must_use]
    pub const fn recent_traps(&self) -> usize {
        self.trap_ticks.len()
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::{
        CIRCUIT_BREAKER_WINDOW_TICKS, CircuitBreaker, ComputeChip, GlobalScriptBudget,
        ProcessorBudgetRequest, ScriptPriority, allocate_budget, allocate_prioritized_budgets,
        is_temperature_in_band,
    };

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
    fn priority_sort_preserves_life_support_and_trims_idle_first() {
        let requests = vec![
            ProcessorBudgetRequest::nominal(1, ComputeChip::SiliconControl, ScriptPriority::Idle),
            ProcessorBudgetRequest::nominal(
                2,
                ComputeChip::SiliconControl,
                ScriptPriority::LifeSupport,
            ),
            ProcessorBudgetRequest::nominal(3, ComputeChip::SiliconControl, ScriptPriority::Active),
            ProcessorBudgetRequest {
                running: false,
                ..ProcessorBudgetRequest::nominal(
                    4,
                    ComputeChip::RadiationHardenedAi,
                    ScriptPriority::LifeSupport,
                )
            },
        ];
        // Ceiling = 15_000: LifeSupport gets 10_000, Active gets 5_000, Idle gets 0, Stopped gets 0.
        let budgets = allocate_prioritized_budgets(
            &requests,
            GlobalScriptBudget {
                fuel_ceiling_per_tick: 15_000,
            },
        );
        assert_eq!(budgets[0].granted_fuel_per_tick, 0);
        assert!(budgets[0].throttled);
        assert_eq!(budgets[1].granted_fuel_per_tick, 10_000);
        assert!(!budgets[1].throttled);
        assert_eq!(budgets[2].granted_fuel_per_tick, 5_000);
        assert!(budgets[2].throttled);
        assert_eq!(budgets[3].granted_fuel_per_tick, 0);
        assert!(!budgets[3].throttled);
    }

    #[test]
    fn power_thermal_and_proximity_derating_match_spec() {
        let brownout = ProcessorBudgetRequest {
            power_satisfaction: 0.4,
            ..ProcessorBudgetRequest::nominal(
                1,
                ComputeChip::SiliconControl,
                ScriptPriority::Active,
            )
        };
        assert_eq!(brownout.effective_fuel_request(), (5_000, true));

        let cryo_hot = ProcessorBudgetRequest {
            temperature_k: 300.0,
            ..ProcessorBudgetRequest::nominal(2, ComputeChip::CryoCompute, ScriptPriority::Active)
        };
        assert!(!is_temperature_in_band(ComputeChip::CryoCompute, 300.0));
        assert!(is_temperature_in_band(ComputeChip::CryoCompute, 150.0));
        assert_eq!(cryo_hot.effective_fuel_request(), (25_000, true));

        let distant = ProcessorBudgetRequest {
            player_within_128_chunks: false,
            ..ProcessorBudgetRequest::nominal(3, ComputeChip::SiliconControl, ScriptPriority::Idle)
        };
        assert_eq!(distant.effective_fuel_request(), (1_000, true));
    }

    #[test]
    fn circuit_breaker_trips_on_third_trap_within_window_only() {
        let mut breaker = CircuitBreaker::default();
        assert_eq!(breaker.record_trap(100), (1, false));
        assert_eq!(breaker.record_trap(700), (2, false));
        // Trap 1 at tick 100 expires once tick > 1300.
        assert_eq!(
            breaker.record_trap(100 + CIRCUIT_BREAKER_WINDOW_TICKS + 1),
            (2, false)
        );
        // A third trap inside the new window trips the breaker.
        assert_eq!(
            breaker.record_trap(100 + CIRCUIT_BREAKER_WINDOW_TICKS + 5),
            (3, true)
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
        fn prioritized_allocation_never_exceeds_global_ceiling(
            fuels in proptest::collection::vec(1u64..20_000, 1..40),
            priorities in proptest::collection::vec(0u8..3, 1..40),
            ceiling in 0u64..100_000,
        ) {
            let count = fuels.len().min(priorities.len());
            let requests = (0..count)
                .map(|i| {
                    let priority = match priorities[i] {
                        0 => ScriptPriority::Idle,
                        1 => ScriptPriority::Active,
                        _ => ScriptPriority::LifeSupport,
                    };
                    ProcessorBudgetRequest {
                        processor_id: i as u64,
                        chip: ComputeChip::SiliconControl,
                        quota: super::ScriptQuota {
                            fuel_per_tick: fuels[i],
                            ..super::ScriptQuota::default()
                        },
                        priority,
                        running: true,
                        power_satisfaction: 1.0,
                        temperature_k: 293.15,
                        player_within_128_chunks: true,
                    }
                })
                .collect::<Vec<_>>();
            let grants = allocate_prioritized_budgets(
                &requests,
                GlobalScriptBudget {
                    fuel_ceiling_per_tick: ceiling,
                },
            );
            let sum: u64 = grants.iter().map(|g| g.granted_fuel_per_tick).sum();
            prop_assert!(sum <= ceiling);
        }
    }
}
