//! Dynamic acoustic ray-tracing and source budget controller.
//!
//! Mirrors the renderer's `DynamicResolutionController` (`cosmos-render`):
//! measures per-frame audio-thread CPU time with EMA smoothing and dynamically
//! scales `rays_per_source` (`8..=64`) and `source_limit` (`4..=16`) to hold
//! the audio worker under its frame-time budget.

use glam::DVec3;

use crate::system::AudioBus;

/// Minimum rays cast per source under maximum load.
pub const MIN_RAYS_PER_SOURCE: u8 = 8;

/// Maximum rays cast per source when headroom allows.
pub const MAX_RAYS_PER_SOURCE: u8 = 64;

/// Default ceiling for rays per source (spec 06).
pub const DEFAULT_RAYS_PER_SOURCE: u8 = 32;

/// Minimum tracked active world sources under load.
pub const MIN_SOURCE_LIMIT: u8 = 4;

/// Maximum tracked active world sources.
pub const MAX_SOURCE_LIMIT: u8 = 16;

/// Default ceiling for tracked active world sources (spec 06).
pub const DEFAULT_SOURCE_LIMIT: u8 = 16;

/// Minimum acoustic update interval in frames (amortized updates every 4-8 frames).
pub const MIN_UPDATE_INTERVAL_FRAMES: u8 = 4;

/// Maximum acoustic update interval in frames.
pub const MAX_UPDATE_INTERVAL_FRAMES: u8 = 8;

/// Candidate sound source evaluated for budget culling and prioritization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BudgetSourceCandidate {
    /// Mixer bus of the source.
    pub bus: AudioBus,
    /// Source world position in metres.
    pub position_m: DVec3,
    /// Base source emission gain.
    pub gain: f32,
    /// True for sounds explicitly triggered by the local player (never culled).
    pub player_triggered: bool,
}

impl BudgetSourceCandidate {
    /// Returns true if this source is exempt from budget culling (`AudioBus::Ui` or player-triggered).
    #[must_use]
    pub const fn is_cull_exempt(self) -> bool {
        matches!(self.bus, AudioBus::Ui) || self.player_triggered
    }

    /// Distance-attenuated power used for culling priority (`gain^2 / (1 + d^2)`).
    #[must_use]
    pub fn distance_attenuated_power(self, listener_pos: DVec3) -> f64 {
        let dist_sq = self.position_m.distance_squared(listener_pos);
        let g = f64::from(self.gain.max(0.0));
        (g * g) / (1.0 + dist_sq)
    }
}

/// Scales `rays_per_source` and `source_limit` to keep the audio worker within its frame budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioBudgetController {
    target_frame_ms: f32,
    ceiling_rays_per_source: u8,
    ceiling_source_limit: u8,
    current_rays_per_source: u8,
    current_source_limit: u8,
    update_interval_frames: u8,
    ema_frame_ms: f32,
    rays_used_this_frame: u32,
    frame_index: u64,
}

impl Default for AudioBudgetController {
    fn default() -> Self {
        Self::new(2.0, DEFAULT_RAYS_PER_SOURCE, DEFAULT_SOURCE_LIMIT)
    }
}

impl AudioBudgetController {
    const SMOOTHING: f32 = 0.1;
    const SLOWER_THAN_TARGET_MS: f32 = 0.25;
    const FASTER_THAN_TARGET_MS: f32 = 0.5;
    const RAY_STEP: u8 = 4;
    const SOURCE_STEP: u8 = 1;

    /// Creates a new `AudioBudgetController` with a target per-frame budget in milliseconds
    /// and user-configured ceilings for `rays_per_source` (`8..=64`) and `source_limit` (`4..=16`).
    ///
    /// # Panics
    ///
    /// Panics if `target_frame_ms` is not finite and strictly positive.
    #[must_use]
    pub fn new(target_frame_ms: f32, ceiling_rays: u8, ceiling_sources: u8) -> Self {
        assert!(
            target_frame_ms > 0.0 && target_frame_ms.is_finite(),
            "target frame time must be positive, got {target_frame_ms}"
        );
        let ceiling_rays_per_source = ceiling_rays.clamp(MIN_RAYS_PER_SOURCE, MAX_RAYS_PER_SOURCE);
        let ceiling_source_limit = ceiling_sources.clamp(MIN_SOURCE_LIMIT, MAX_SOURCE_LIMIT);
        Self {
            target_frame_ms,
            ceiling_rays_per_source,
            ceiling_source_limit,
            current_rays_per_source: ceiling_rays_per_source,
            current_source_limit: ceiling_source_limit,
            update_interval_frames: MIN_UPDATE_INTERVAL_FRAMES,
            ema_frame_ms: target_frame_ms,
            rays_used_this_frame: 0,
            frame_index: 0,
        }
    }

    /// Current rays-per-source budget (`8..=64`).
    #[must_use]
    pub const fn rays_per_source(self) -> u8 {
        self.current_rays_per_source
    }

    /// Current active world source limit (`4..=16`).
    #[must_use]
    pub const fn source_limit(self) -> u8 {
        self.current_source_limit
    }

    /// Current amortized acoustic update interval in frames (`4..=8`).
    #[must_use]
    pub const fn update_interval_frames(self) -> u8 {
        self.update_interval_frames
    }

    /// Exponential moving average of observed frame cost in milliseconds.
    #[must_use]
    pub const fn smoothed_frame_ms(self) -> f32 {
        self.ema_frame_ms
    }

    /// Hard ray budget for the current frame (`source_limit * rays_per_source`).
    #[must_use]
    pub const fn frame_ray_budget(self) -> u32 {
        (self.current_source_limit as u32) * (self.current_rays_per_source as u32)
    }

    /// Rays already consumed during the current frame.
    #[must_use]
    pub const fn rays_used_this_frame(self) -> u32 {
        self.rays_used_this_frame
    }

    /// Remaining ray allowance for the current frame.
    #[must_use]
    pub const fn remaining_frame_rays(self) -> u32 {
        self.frame_ray_budget()
            .saturating_sub(self.rays_used_this_frame)
    }

    /// Begins a new audio frame, resetting the per-frame ray counter.
    pub const fn begin_frame(&mut self) {
        self.rays_used_this_frame = 0;
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    /// Returns true if amortized acoustic ray tracing should update on the current frame.
    #[must_use]
    pub const fn should_trace_this_frame(self) -> bool {
        self.frame_index
            .saturating_sub(1)
            .is_multiple_of(self.update_interval_frames as u64)
    }

    /// Attempts to reserve up to `requested` rays against the hard frame budget.
    pub fn try_consume_rays(&mut self, requested: u8) -> u8 {
        let remaining = self.remaining_frame_rays();
        let granted = u32::from(requested).min(remaining);
        self.rays_used_this_frame += granted;
        u8::try_from(granted).unwrap_or(u8::MAX)
    }

    /// Updates the EMA frame cost and scales `rays_per_source`, `source_limit`, and
    /// `update_interval_frames` within their configured bounds.
    ///
    /// # Panics
    ///
    /// Panics if `frame_ms` is negative or non-finite.
    pub fn update_from_frame_time(&mut self, frame_ms: f32) {
        assert!(
            frame_ms >= 0.0 && frame_ms.is_finite(),
            "frame time must be finite, got {frame_ms}"
        );
        self.ema_frame_ms =
            frame_ms.mul_add(Self::SMOOTHING, self.ema_frame_ms * (1.0 - Self::SMOOTHING));
        let error = self.ema_frame_ms - self.target_frame_ms;

        if error > Self::SLOWER_THAN_TARGET_MS {
            if self.current_rays_per_source > MIN_RAYS_PER_SOURCE {
                self.current_rays_per_source = self
                    .current_rays_per_source
                    .saturating_sub(Self::RAY_STEP)
                    .max(MIN_RAYS_PER_SOURCE);
            } else if self.current_source_limit > MIN_SOURCE_LIMIT {
                self.current_source_limit = self
                    .current_source_limit
                    .saturating_sub(Self::SOURCE_STEP)
                    .max(MIN_SOURCE_LIMIT);
            } else if self.update_interval_frames < MAX_UPDATE_INTERVAL_FRAMES {
                self.update_interval_frames += 1;
            }
        } else if error < -Self::FASTER_THAN_TARGET_MS {
            if self.update_interval_frames > MIN_UPDATE_INTERVAL_FRAMES {
                self.update_interval_frames -= 1;
            } else if self.current_source_limit < self.ceiling_source_limit {
                self.current_source_limit =
                    (self.current_source_limit + Self::SOURCE_STEP).min(self.ceiling_source_limit);
            } else if self.current_rays_per_source < self.ceiling_rays_per_source {
                self.current_rays_per_source = (self.current_rays_per_source + Self::RAY_STEP)
                    .min(self.ceiling_rays_per_source);
            }
        }
    }

    /// Retargets the frame budget and ceilings, clamping current values under the new ceilings.
    ///
    /// # Panics
    ///
    /// Panics if `target_frame_ms` is not finite and strictly positive.
    pub fn retarget(&mut self, target_frame_ms: f32, ceiling_rays: u8, ceiling_sources: u8) {
        assert!(
            target_frame_ms > 0.0 && target_frame_ms.is_finite(),
            "target frame time must be positive, got {target_frame_ms}"
        );
        self.target_frame_ms = target_frame_ms;
        self.ceiling_rays_per_source = ceiling_rays.clamp(MIN_RAYS_PER_SOURCE, MAX_RAYS_PER_SOURCE);
        self.ceiling_source_limit = ceiling_sources.clamp(MIN_SOURCE_LIMIT, MAX_SOURCE_LIMIT);
        self.current_rays_per_source = self
            .current_rays_per_source
            .clamp(MIN_RAYS_PER_SOURCE, self.ceiling_rays_per_source);
        self.current_source_limit = self
            .current_source_limit
            .clamp(MIN_SOURCE_LIMIT, self.ceiling_source_limit);
    }

    /// Selects active source indices respecting `source_limit`.
    ///
    /// UI sounds and `player_triggered` sounds are never culled; remaining sources are
    /// sorted descending by distance-attenuated power so the weakest distant sources are
    /// dropped first.
    #[must_use]
    pub fn select_active_indices(
        &self,
        listener_pos: DVec3,
        candidates: &[BudgetSourceCandidate],
    ) -> Vec<usize> {
        let mut exempt = Vec::new();
        let mut cullable: Vec<(usize, f64)> = Vec::new();

        for (idx, candidate) in candidates.iter().enumerate() {
            if candidate.is_cull_exempt() {
                exempt.push(idx);
            } else {
                cullable.push((idx, candidate.distance_attenuated_power(listener_pos)));
            }
        }

        cullable.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        cullable.truncate(usize::from(self.current_source_limit));

        exempt.extend(cullable.into_iter().map(|(idx, _)| idx));
        exempt
    }
}

#[cfg(test)]
mod tests {
    use glam::DVec3;

    use crate::system::AudioBus;

    use super::{
        AudioBudgetController, BudgetSourceCandidate, MAX_UPDATE_INTERVAL_FRAMES,
        MIN_RAYS_PER_SOURCE, MIN_SOURCE_LIMIT,
    };

    #[test]
    fn budget_overload_throttles_down_to_floor_and_recovers() {
        let mut controller = AudioBudgetController::new(2.0, 32, 16);
        for _ in 0..200 {
            controller.update_from_frame_time(10.0);
        }
        assert_eq!(controller.rays_per_source(), MIN_RAYS_PER_SOURCE);
        assert_eq!(controller.source_limit(), MIN_SOURCE_LIMIT);
        assert_eq!(
            controller.update_interval_frames(),
            MAX_UPDATE_INTERVAL_FRAMES
        );

        for _ in 0..300 {
            controller.update_from_frame_time(0.2);
        }
        assert_eq!(controller.rays_per_source(), 32);
        assert_eq!(controller.source_limit(), 16);
    }

    #[test]
    fn hard_ray_budget_is_enforced_per_frame() {
        let mut controller = AudioBudgetController::new(2.0, 16, 4);
        controller.begin_frame();
        assert_eq!(controller.frame_ray_budget(), 64);

        let mut total = 0u32;
        for _ in 0..10 {
            total += u32::from(controller.try_consume_rays(16));
        }
        assert_eq!(total, 64);
        assert_eq!(controller.remaining_frame_rays(), 0);
        assert_eq!(controller.try_consume_rays(8), 0);
    }

    #[test]
    fn culling_drops_weakest_distant_sources_never_ui_or_player_sounds() {
        let mut controller = AudioBudgetController::new(2.0, 16, 4);
        for _ in 0..200 {
            controller.update_from_frame_time(10.0);
        }
        assert_eq!(controller.source_limit(), 4);

        let candidates = vec![
            BudgetSourceCandidate {
                bus: AudioBus::Effects,
                position_m: DVec3::new(100.0, 0.0, 0.0),
                gain: 0.5,
                player_triggered: false,
            },
            BudgetSourceCandidate {
                bus: AudioBus::Ui,
                position_m: DVec3::new(500.0, 0.0, 0.0),
                gain: 0.1,
                player_triggered: false,
            },
            BudgetSourceCandidate {
                bus: AudioBus::Effects,
                position_m: DVec3::new(2.0, 0.0, 0.0),
                gain: 1.0,
                player_triggered: false,
            },
            BudgetSourceCandidate {
                bus: AudioBus::Effects,
                position_m: DVec3::new(5.0, 0.0, 0.0),
                gain: 1.0,
                player_triggered: false,
            },
            BudgetSourceCandidate {
                bus: AudioBus::Effects,
                position_m: DVec3::new(10.0, 0.0, 0.0),
                gain: 1.0,
                player_triggered: false,
            },
            BudgetSourceCandidate {
                bus: AudioBus::Effects,
                position_m: DVec3::new(15.0, 0.0, 0.0),
                gain: 1.0,
                player_triggered: false,
            },
            BudgetSourceCandidate {
                bus: AudioBus::Effects,
                position_m: DVec3::new(300.0, 0.0, 0.0),
                gain: 0.2,
                player_triggered: true,
            },
        ];

        let selected = controller.select_active_indices(DVec3::ZERO, &candidates);
        assert!(selected.contains(&1), "UI sound must never be culled");
        assert!(
            selected.contains(&6),
            "player-triggered sound must never be culled"
        );
        assert!(
            !selected.contains(&0),
            "weakest distant non-exempt source must be culled"
        );
        assert_eq!(selected.len(), 6); // 2 exempt + 4 strongest cullable
    }
}
