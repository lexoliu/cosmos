//! Quality tiers, internal render scale, and dynamic resolution scaling (DRS).

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as DeError};

use crate::drs::{DrsFrameControl, TimingSource, halton_jitter, sharpen_for_scale};

/// Internal resolution multiplier. Settings start at 50%, adaptive scaling can go lower.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderScale(f32);

impl RenderScale {
    /// Minimum user-selected scale and default temporal reconstruction limit.
    pub const MIN: f32 = 0.5;
    /// Lowest adaptive scale for backends supporting threefold reconstruction.
    pub const ADAPTIVE_MIN: f32 = 1.0 / 3.0;

    /// Maximum supported supersampling factor (200%).
    ///
    /// Above 1.0 the graph renders more pixels than the window has and the
    /// present pass resolves them down — plain supersampling. It is the only
    /// anti-aliasing the renderer has: everything is one sample per pixel with
    /// hard voxel silhouettes, and without a previous-frame camera to
    /// reproject from there is no temporal resolve to lean on instead.
    pub const MAX: f32 = 2.0;

    /// Construct a validated [`RenderScale`] within `MIN..=MAX`.
    ///
    /// # Panics
    ///
    /// Panics if `value` is outside `MIN..=MAX` or NaN.
    #[must_use]
    pub fn new(value: f32) -> Self {
        assert!(
            (Self::MIN..=Self::MAX).contains(&value),
            "render scale {value} is outside {}..={}",
            Self::MIN,
            Self::MAX
        );
        Self(value)
    }

    /// Native resolution: one rendered pixel per window pixel.
    #[must_use]
    pub const fn full() -> Self {
        Self(1.0)
    }

    /// Clamp `value` into the valid `MIN..=MAX` range.
    #[must_use]
    pub const fn clamp(value: f32) -> Self {
        Self(value.clamp(Self::MIN, Self::MAX))
    }

    /// Return the underlying scale factor.
    #[must_use]
    pub const fn get(self) -> f32 {
        self.0
    }
}

impl Serialize for RenderScale {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_f32(self.0)
    }
}

impl<'de> Deserialize<'de> for RenderScale {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = f32::deserialize(deserializer)?;
        if !(Self::MIN..=Self::MAX).contains(&value) {
            return Err(D::Error::custom(format!(
                "render scale {value} is outside {}..={}",
                Self::MIN,
                Self::MAX
            )));
        }
        Ok(Self(value))
    }
}

/// The sampling budget one frame runs at.
///
/// Spec 05 is explicit that tiers never toggle features: every player gets the
/// same ray tracing, GI, reflections and atmosphere, and the tiers differ only
/// in how many samples those passes take. So this is a set of counts, not a
/// set of switches -- there is deliberately no variant here that turns
/// anything off, and dynamic resolution rather than this is what absorbs a
/// machine that cannot hold the frame budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QualityTier {
    /// Rays cast toward the sun's disc per pixel. One gives a binary,
    /// aliased shadow edge; more resolve the penumbra.
    pub shadow_taps: u32,
    /// A-trous iterations over the half-resolution GI buffer. Each doubles
    /// the filter's reach for the same 25 taps.
    pub denoise_passes: u32,
    /// Number of mip levels in the 13-tap bloom downsample/upsample pyramid
    /// (`4` on Standard, `6` on High per spec 05).
    pub bloom_mips: u32,
    /// Ray-march steps through the spherical volumetric cloud shell (`32` on
    /// Standard, `64` on High per spec 05).
    pub cloud_steps: u32,
    /// Specular reflection bounce chain depth (spec 05: 1 on Standard, 2 on High).
    pub reflection_bounces: u32,
}

impl QualityTier {
    /// Spec 05: 4-tap shadows, 3-pass spatial denoise, 4-mip bloom, 32 cloud steps,
    /// single-bounce reflections.
    pub const STANDARD: Self = Self {
        shadow_taps: 4,
        denoise_passes: 3,
        bloom_mips: 4,
        cloud_steps: 32,
        reflection_bounces: 1,
    };

    /// Spec 05: 16-tap shadows, 5-pass spatial denoise, 6-mip bloom, 64 cloud steps,
    /// 2-bounce specular reflections. The default -- the spec names High as the default
    /// and leaves DRS to give resolution back if the frame budget slips.
    pub const HIGH: Self = Self {
        shadow_taps: 16,
        denoise_passes: 5,
        bloom_mips: 6,
        cloud_steps: 64,
        reflection_bounces: 2,
    };
}

impl Default for QualityTier {
    fn default() -> Self {
        Self::HIGH
    }
}

/// Scales the internal render resolution to hold a frame-time budget.
///
/// The player's configured render scale is the *ceiling*, not a fixed value —
/// the controller only ever gives back resolution it has taken away.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicResolutionController {
    target_frame_ms: f32,
    ceiling: RenderScale,
    current: RenderScale,
    floor: f32,
    ema_frame_ms: f32,
    previous_gpu_overrun_ms: Option<f32>,
    sampling_budget_scale: f32,
    last_timing_source: TimingSource,
}

impl DynamicResolutionController {
    /// How much of the scale one frame may move, so the resolution drifts
    /// rather than visibly stepping.
    const ADJUST_STEP: f32 = 0.02;
    // Limit a single correction to four normal steps, even on a camera cut.
    const MAX_DOWN_STEP: f32 = 4.0 * Self::ADJUST_STEP;
    /// Lowest sampling density once resolution can no longer decrease.
    pub(crate) const MIN_SAMPLING: f32 = 0.5;
    // Ten steps span the lower half of the sample budget.
    const SAMPLING_STEP: f32 = 0.05;
    /// Weight of the newest frame in the smoothed frame time. A single long
    /// frame — a chunk upload, a window drag — must not drop the resolution.
    const SMOOTHING: f32 = 0.1;
    /// Dead band around the target, in milliseconds, so the controller settles
    /// instead of oscillating around the budget.
    const SLOWER_THAN_TARGET_MS: f32 = 0.5;
    const FASTER_THAN_TARGET_MS: f32 = 1.5;

    /// Construct a DRS controller targeting `target_frame_ms` with upper bound `ceiling`.
    ///
    /// # Panics
    ///
    /// Panics if `target_frame_ms` is non-positive or non-finite.
    #[must_use]
    pub fn new(target_frame_ms: f32, ceiling: RenderScale) -> Self {
        Self::with_initial_scale(target_frame_ms, ceiling, ceiling)
    }

    /// Construct a DRS controller targeting `target_frame_ms` with upper bound `ceiling`
    /// and an explicit starting scale clamped into `MIN..=ceiling`.
    ///
    /// # Panics
    ///
    /// Panics if `target_frame_ms` is non-positive or non-finite.
    #[must_use]
    pub fn with_initial_scale(
        target_frame_ms: f32,
        ceiling: RenderScale,
        initial: RenderScale,
    ) -> Self {
        assert!(
            target_frame_ms > 0.0 && target_frame_ms.is_finite(),
            "target frame time must be positive, got {target_frame_ms}"
        );
        Self {
            target_frame_ms,
            ceiling,
            current: RenderScale::clamp(initial.get().min(ceiling.get())),
            floor: RenderScale::MIN,
            ema_frame_ms: target_frame_ms,
            previous_gpu_overrun_ms: None,
            sampling_budget_scale: 1.0,
            last_timing_source: TimingSource::CpuFallback,
        }
    }

    pub(crate) const fn set_reconstruction_limit(&mut self, minimum: f32) {
        let floor = minimum.clamp(RenderScale::ADAPTIVE_MIN, RenderScale::MIN);
        if floor.to_bits() != self.floor.to_bits() {
            self.floor = floor;
            // A wider reconstruction range leaves room to reduce resolution
            // before spending fewer rays per pixel.
            if self.current.get() > floor {
                self.sampling_budget_scale = 1.0;
            }
            self.reset_feedback();
        }
        // A replacement upscaler can have a smaller reconstruction range.
        // Its limit applies even when no new GPU timing is ready this frame.
        self.current = RenderScale(self.current.get().max(self.floor));
    }

    /// Current active internal render scale.
    #[must_use]
    pub const fn render_scale(self) -> RenderScale {
        self.current
    }

    /// Exponential moving average of observed frame times in milliseconds.
    #[must_use]
    pub const fn smoothed_frame_ms(self) -> f32 {
        self.ema_frame_ms
    }

    /// Current sampling budget multiplier (`0.5..=1.0`).
    #[must_use]
    pub const fn sampling_budget_scale(self) -> f32 {
        self.sampling_budget_scale
    }

    /// Timing source that drove the most recent DRS update.
    #[must_use]
    pub const fn last_timing_source(self) -> TimingSource {
        self.last_timing_source
    }

    /// Re-aim at a new budget and ceiling, keeping the current resolution if it
    /// still fits under the ceiling.
    ///
    /// # Panics
    ///
    /// Panics if `target_frame_ms` is non-positive or non-finite.
    pub fn retarget(&mut self, target_frame_ms: f32, ceiling: RenderScale) {
        assert!(
            target_frame_ms > 0.0 && target_frame_ms.is_finite(),
            "target frame time must be positive, got {target_frame_ms}"
        );
        if self.target_frame_ms.to_bits() != target_frame_ms.to_bits() || self.ceiling != ceiling {
            self.target_frame_ms = target_frame_ms;
            self.ceiling = ceiling;
            self.reset_feedback();
        }
        self.current = RenderScale(self.current.get().clamp(self.floor, ceiling.get()));
    }

    /// Feed a new measured frame duration in milliseconds into the controller.
    ///
    /// # Panics
    ///
    /// Panics if `frame_ms` is negative or non-finite.
    pub fn update_from_frame_time(&mut self, frame_ms: f32) {
        self.update_cost(frame_ms, TimingSource::CpuFallback);
    }

    const fn reset_feedback(&mut self) {
        self.ema_frame_ms = self.target_frame_ms;
        self.previous_gpu_overrun_ms = None;
    }

    fn update_cost(&mut self, measured_ms: f32, source: TimingSource) {
        self.last_timing_source = source;
        let gpu = source == TimingSource::GpuTimestamp;
        // On M2 Max the scene query excludes encoding, atmosphere preparation
        // and presentation. Reserve a fifth of the budget (3.33 ms at 60 Hz).
        let reserve_ms = if gpu && self.floor < RenderScale::MIN {
            self.target_frame_ms * 0.2
        } else {
            0.0
        };
        let frame_ms = measured_ms + reserve_ms;
        assert!(
            frame_ms >= 0.0 && frame_ms.is_finite(),
            "frame time must be finite, got {frame_ms}"
        );
        self.ema_frame_ms =
            frame_ms.mul_add(Self::SMOOTHING, self.ema_frame_ms * (1.0 - Self::SMOOTHING));
        let error = self.ema_frame_ms - self.target_frame_ms;
        let scale = self.current.get();
        // A camera turn can cost several extra milliseconds before the
        // average catches up. Only accelerate after two GPU queries exceed
        // the entire frame budget, even without the presentation reserve.
        // Use the cheaper of the two so one outlier cannot size the cut.
        let overrun = (gpu && measured_ms > self.target_frame_ms).then_some(measured_ms);
        let sustained = self.previous_gpu_overrun_ms.zip(overrun);
        self.previous_gpu_overrun_ms = overrun;
        let slow = error > Self::SLOWER_THAN_TARGET_MS && frame_ms > self.target_frame_ms;
        if slow || sustained.is_some() {
            let fraction = sustained.map_or(1.0, |(prior, latest)| {
                (self.target_frame_ms - reserve_ms) / prior.min(latest)
            });
            // Sampling cost scales with the count, pixel cost with the area.
            if scale <= self.floor {
                self.sampling_budget_scale = (self.sampling_budget_scale * fraction)
                    .min(self.sampling_budget_scale - Self::SAMPLING_STEP)
                    .max(Self::MIN_SAMPLING);
                return;
            }
            let overload_ratio = (error / self.target_frame_ms).max(0.0);
            let down_step = overload_ratio
                .mul_add(0.04, Self::ADJUST_STEP)
                .max(scale * (1.0 - fraction.sqrt()))
                .min(Self::MAX_DOWN_STEP);
            // A fresh measurement at either floor must stand on its own.
            // Larger frames must not trigger a cut in sampling at the new size.
            let boundary = if scale > RenderScale::MIN {
                RenderScale::MIN
            } else {
                self.floor
            };
            let requested = scale - down_step;
            self.current = RenderScale(requested.max(boundary));
            if requested <= boundary {
                self.reset_feedback();
            }
            return;
        }

        // Cheap frames can leave the average low as a more expensive view
        // comes into sight. Keep the recovery margin after the *next* step,
        // charging for its sample count or pixel area, never both at once.
        // Time outside the scene query does not scale with the sample count.
        let cost = (self.ema_frame_ms - reserve_ms).max(measured_ms);
        let budget = self.target_frame_ms - reserve_ms - Self::FASTER_THAN_TARGET_MS;
        if self.sampling_budget_scale < 1.0 {
            let next = (self.sampling_budget_scale + Self::SAMPLING_STEP).min(1.0);
            if cost * next < budget * self.sampling_budget_scale {
                self.sampling_budget_scale = next;
            }
        } else {
            // Recover a quarter as fast as the normal downward step.
            let next = f32::mul_add(Self::ADJUST_STEP, 0.25, scale).min(self.ceiling.get());
            if cost * next * next < budget * scale * scale {
                self.current = RenderScale(next);
            }
        }
    }

    /// Drive DRS from real GPU timestamp timing when available, falling back to
    /// CPU frame duration only when the adapter lacks `TIMESTAMP_QUERY`.
    /// Returns the unified frame control bundle (scale, Halton jitter, sharpen
    /// strength, history reset, sampling budget, and timing source).
    pub fn update_from_gpu_or_cpu_ms(
        &mut self,
        gpu_frame_ms: Option<f32>,
        cpu_frame_ms: f32,
        frame_index: u32,
    ) -> DrsFrameControl {
        let prev_scale = self.current.get();
        let (timing_source, measured_ms) = match gpu_frame_ms {
            Some(ms) if ms.is_finite() && ms > 0.0 => (TimingSource::GpuTimestamp, ms),
            _ => (TimingSource::CpuFallback, cpu_frame_ms),
        };
        self.update_cost(measured_ms, timing_source);
        self.frame_control(frame_index, (self.current.get() - prev_scale).abs() > 0.25)
    }

    pub(crate) fn frame_control(&self, frame_index: u32, reset_history: bool) -> DrsFrameControl {
        DrsFrameControl {
            render_scale: self.current,
            jitter_offset: halton_jitter(frame_index, self.current),
            sharpen_strength: sharpen_for_scale(self.current),
            reset_history,
            sampling_budget_scale: self.sampling_budget_scale,
            timing_source: self.last_timing_source,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DynamicResolutionController, QualityTier, RenderScale};

    /// Spec 05's tier table, pinned. The numbers are the whole content of the
    /// tier -- if they drift the setting stops meaning what the spec says it
    /// means, and nothing else would notice.
    #[test]
    fn the_tiers_match_the_sampling_counts_spec_05_lists() {
        assert_eq!(QualityTier::STANDARD.shadow_taps, 4);
        assert_eq!(QualityTier::STANDARD.denoise_passes, 3);
        assert_eq!(QualityTier::STANDARD.bloom_mips, 4);
        assert_eq!(QualityTier::STANDARD.cloud_steps, 32);
        assert_eq!(QualityTier::STANDARD.reflection_bounces, 1);
        assert_eq!(QualityTier::HIGH.shadow_taps, 16);
        assert_eq!(QualityTier::HIGH.denoise_passes, 5);
        assert_eq!(QualityTier::HIGH.bloom_mips, 6);
        assert_eq!(QualityTier::HIGH.cloud_steps, 64);
        assert_eq!(QualityTier::HIGH.reflection_bounces, 2);
        assert_eq!(
            QualityTier::default(),
            QualityTier::HIGH,
            "spec 05 names High as the default"
        );
    }

    /// Every tier runs the whole pipeline; the only difference is how many
    /// samples it takes. A tier that reached zero would be a feature toggle,
    /// which the spec rules out.
    #[test]
    fn no_tier_can_switch_a_pass_off() {
        for tier in [QualityTier::STANDARD, QualityTier::HIGH] {
            assert!(tier.shadow_taps >= 1, "{tier:?} disables shadow tracing");
            assert!(tier.denoise_passes >= 1, "{tier:?} disables denoising");
            assert!(tier.bloom_mips >= 4, "{tier:?} disables bloom pyramid");
            assert!(
                tier.cloud_steps >= 16,
                "{tier:?} disables volumetric clouds"
            );
            assert!(
                tier.reflection_bounces >= 1,
                "{tier:?} disables specular reflections"
            );
        }
    }

    fn run(controller: &mut DynamicResolutionController, frame_ms: f32, frames: usize) {
        for _ in 0..frames {
            controller.update_from_frame_time(frame_ms);
        }
    }

    #[test]
    fn a_frame_budget_miss_lowers_the_resolution() {
        let mut controller = DynamicResolutionController::new(16.6, RenderScale::full());
        run(&mut controller, 33.0, 60);
        assert!(controller.render_scale().get() < RenderScale::full().get());
    }

    /// The point of the controller: it must actually reach the floor under
    /// sustained load rather than creeping.
    #[test]
    fn extended_range_only_engages_under_load_and_recovers() {
        let ceiling = RenderScale::full();
        let mut drs =
            DynamicResolutionController::with_initial_scale(16.0, ceiling, RenderScale::new(0.5));
        drs.set_reconstruction_limit(RenderScale::ADAPTIVE_MIN);
        run(&mut drs, 16.0, 20);
        assert_eq!(drs.render_scale(), RenderScale::new(0.5));
        run(&mut drs, 30.0, 60);
        drs.retarget(16.0, ceiling);
        assert_eq!(drs.render_scale().get(), RenderScale::ADAPTIVE_MIN);
        let mut portable = drs;
        portable.set_reconstruction_limit(RenderScale::MIN);
        assert_eq!(
            portable.frame_control(0, false).render_scale.get(),
            RenderScale::MIN
        );
        run(&mut drs, 5.0, 160);
        assert_eq!(drs.render_scale(), ceiling);
        assert_eq!(drs.sampling_budget_scale(), 1.0);
    }

    #[test]
    fn recovery_waits_for_headroom_and_restores_one_cost_at_a_time() {
        let mut control = DynamicResolutionController::new(16.0, RenderScale::full());
        control.set_reconstruction_limit(RenderScale::ADAPTIVE_MIN);
        run(&mut control, 30.0, 60);
        assert_eq!(control.sampling_budget_scale(), 0.5);
        let mut restored = false;
        for _ in 0..80 {
            let before = control;
            control.update_from_frame_time(5.0);
            if control.sampling_budget_scale() > before.sampling_budget_scale() {
                assert_eq!(control.render_scale().get(), RenderScale::ADAPTIVE_MIN);
                restored = true;
            }
            if control.render_scale() != before.render_scale() {
                assert_eq!(before.sampling_budget_scale(), 1.0);
                break;
            }
        }
        assert!(restored && control.render_scale().get() > RenderScale::ADAPTIVE_MIN);
        let recovered = control.render_scale();
        // Leaving the water makes the latest frame expensive while the
        // smoothed cost still says it is safe to raise resolution.
        control.update_from_frame_time(18.0);
        assert!(control.smoothed_frame_ms() < 14.5);
        assert_eq!(control.render_scale(), recovered);
        run(&mut control, 18.0, 60);
        assert_eq!(control.render_scale().get(), RenderScale::ADAPTIVE_MIN);
        run(&mut control, 5.0, 180);
        assert_eq!(control.render_scale(), RenderScale::full());
    }

    #[test]
    fn the_first_on_budget_frame_at_the_extended_floor_keeps_full_sampling() {
        let mut control = DynamicResolutionController::with_initial_scale(
            16.0,
            RenderScale::full(),
            RenderScale::new(0.5),
        );
        control.set_reconstruction_limit(RenderScale::ADAPTIVE_MIN);
        for i in 0..20 {
            control.update_from_gpu_or_cpu_ms(Some(28.0), 0.0, i);
            if control.render_scale().get() == RenderScale::ADAPTIVE_MIN {
                break;
            }
        }
        assert_eq!(control.render_scale().get(), RenderScale::ADAPTIVE_MIN);
        // The scene now meets its share of the frame at this size.
        for i in 20..40 {
            let frame = control.update_from_gpu_or_cpu_ms(Some(12.0), 0.0, i);
            assert_eq!(frame.sampling_budget_scale, 1.0);
            assert_eq!(frame.render_scale.get(), RenderScale::ADAPTIVE_MIN);
        }
        run(&mut control, 24.0, 40);
        assert_eq!(control.sampling_budget_scale(), 0.5);
    }

    #[test]
    fn a_fresh_in_budget_sample_stops_reductions_before_the_average_recovers() {
        let mut control = DynamicResolutionController::with_initial_scale(
            16.0,
            RenderScale::full(),
            RenderScale::new(0.5),
        );
        control.set_reconstruction_limit(RenderScale::ADAPTIVE_MIN);
        let first = control.update_from_gpu_or_cpu_ms(Some(32.0), 0.0, 0);
        assert!(first.render_scale.get() < 0.5);
        let next = control.update_from_gpu_or_cpu_ms(Some(12.0), 0.0, 1);
        assert!(control.smoothed_frame_ms() > 16.5);
        assert_eq!(first.render_scale, next.render_scale);
        let late = control.update_from_gpu_or_cpu_ms(Some(14.0), 0.0, 2);
        assert!(late.render_scale.get() < next.render_scale.get());
    }

    #[test]
    fn a_walk_into_expensive_terrain_responds_before_the_average_catches_up() {
        let target = 1000.0 / 60.0;
        let ceiling = RenderScale::new(0.5);
        let mut control = DynamicResolutionController::new(target, ceiling);
        control.set_reconstruction_limit(RenderScale::ADAPTIVE_MIN);
        for i in 0..40 {
            control.update_from_gpu_or_cpu_ms(Some(10.0), 0.0, i);
        }
        // A pair of consecutive scene queries on the 1440p walking track.
        let first = control.update_from_gpu_or_cpu_ms(Some(19.02), 0.0, 40);
        assert_eq!(first.render_scale, ceiling);
        // The runtime reapplies both settings every frame.
        control.retarget(target, ceiling);
        control.set_reconstruction_limit(RenderScale::ADAPTIVE_MIN);
        let second = control.update_from_gpu_or_cpu_ms(Some(22.78), 0.0, 41);
        assert!(control.smoothed_frame_ms() < target);
        assert_eq!(
            second.render_scale.get(),
            ceiling.get() - DynamicResolutionController::MAX_DOWN_STEP
        );
        assert_eq!(second.sampling_budget_scale, 1.0);
        let third = control.update_from_gpu_or_cpu_ms(Some(12.0), 0.0, 42);
        assert_eq!(third.render_scale, second.render_scale);
    }

    #[test]
    fn isolated_or_unrelated_overruns_do_not_compound() {
        let half = RenderScale::new(0.5);
        let mut control = DynamicResolutionController::new(16.0, half);
        control.update_from_gpu_or_cpu_ms(Some(24.0), 0.0, 0);
        let check = |mut drs: DynamicResolutionController| {
            let before = drs;
            let next = drs.update_from_gpu_or_cpu_ms(Some(24.0), 0.0, 2);
            assert!(
                next.sampling_budget_scale
                    >= before.sampling_budget_scale() - DynamicResolutionController::SAMPLING_STEP
            );
            assert!(
                before.render_scale().get() - next.render_scale.get()
                    < DynamicResolutionController::MAX_DOWN_STEP
            );
        };

        let mut recovered = control;
        recovered.update_from_gpu_or_cpu_ms(Some(12.0), 0.0, 1);
        check(recovered);

        let mut fallback = control;
        fallback.update_from_frame_time(24.0);
        assert_eq!(
            fallback.last_timing_source(),
            super::TimingSource::CpuFallback
        );
        check(fallback);

        let mut retargeted = control;
        retargeted.retarget(17.0, half);
        check(retargeted);

        assert!(control.sampling_budget_scale() < 1.0);
        control.set_reconstruction_limit(RenderScale::ADAPTIVE_MIN);
        assert_eq!(control.sampling_budget_scale(), 1.0);
        check(control);
    }

    #[test]
    fn each_floor_needs_its_own_gpu_cost_before_cutting_samples() {
        let mut control = DynamicResolutionController::new(16.0, RenderScale::new(0.51));
        control.set_reconstruction_limit(RenderScale::ADAPTIVE_MIN);
        let half = control.update_from_gpu_or_cpu_ms(Some(24.0), 0.0, 0);
        assert_eq!(half.render_scale.get(), RenderScale::MIN);
        let fresh = control.update_from_gpu_or_cpu_ms(Some(12.0), 0.0, 1);
        assert_eq!(fresh.render_scale, half.render_scale);
        for i in 2..10 {
            let frame = control.update_from_gpu_or_cpu_ms(Some(24.0), 0.0, i);
            assert_eq!(frame.sampling_budget_scale, 1.0);
            if frame.render_scale.get() == RenderScale::ADAPTIVE_MIN {
                break;
            }
        }
        assert_eq!(control.render_scale().get(), RenderScale::ADAPTIVE_MIN);
        let first = control.update_from_gpu_or_cpu_ms(Some(20.0), 0.0, 10);
        assert_eq!(
            first.sampling_budget_scale,
            1.0 - DynamicResolutionController::SAMPLING_STEP
        );
        let second = control.update_from_gpu_or_cpu_ms(Some(24.0), 0.0, 11);
        // 12.8 ms of scene time fits 64% of the cheaper sample's work.
        assert!(
            first
                .sampling_budget_scale
                .mul_add(-0.64, second.sampling_budget_scale)
                .abs()
                < 1e-5
        );
        for i in 12..160 {
            control.update_from_gpu_or_cpu_ms(Some(5.0), 0.0, i);
        }
        assert_eq!(control.sampling_budget_scale(), 1.0);
        assert_eq!(control.render_scale(), RenderScale::new(0.51));
    }

    #[test]
    fn resolution_recovery_charges_fixed_work_once() {
        let half = RenderScale::new(0.5);
        let mut control =
            DynamicResolutionController::with_initial_scale(16.0, RenderScale::full(), half);
        control.set_reconstruction_limit(RenderScale::ADAPTIVE_MIN);
        // Adding 1% to each axis at 11.05 ms costs 0.22 ms. With 3.2 ms
        // of fixed work that leaves the 1.5 ms margin. At 11.2 ms it would not.
        for i in 0..80 {
            control.update_from_gpu_or_cpu_ms(Some(11.2), 0.0, i);
        }
        assert_eq!(control.render_scale(), half);
        for i in 80..100 {
            control.update_from_gpu_or_cpu_ms(Some(11.05), 0.0, i);
        }
        assert!(control.render_scale().get() > half.get());
    }

    #[test]
    fn recovery_keeps_the_margin_after_adding_pixels() {
        let half = RenderScale::new(0.5);
        let mut control =
            DynamicResolutionController::with_initial_scale(16.0, RenderScale::full(), half);
        // 14.4 fits below 14.5 ms but the next 1% increase on both axes does not.
        run(&mut control, 14.4, 100);
        assert_eq!(control.render_scale(), half);
        run(&mut control, 14.0, 20);
        assert!(control.render_scale().get() > half.get());
    }

    #[test]
    fn sustained_overload_settles_at_the_floor() {
        let mut controller = DynamicResolutionController::new(16.6, RenderScale::full());
        run(&mut controller, 100.0, 400);
        assert_eq!(controller.render_scale().get(), RenderScale::MIN);
    }

    #[test]
    fn headroom_gives_resolution_back_up_to_the_ceiling() {
        let mut controller = DynamicResolutionController::new(16.6, RenderScale::new(0.8));
        run(&mut controller, 100.0, 400);
        assert_eq!(controller.render_scale().get(), RenderScale::MIN);
        run(&mut controller, 2.0, 400);
        assert_eq!(
            controller.render_scale().get(),
            0.8,
            "ceiling not respected"
        );
    }

    /// A frame time inside the dead band must not move the resolution, or the
    /// image would shimmer as the controller hunted.
    #[test]
    fn a_frame_time_on_budget_holds_steady() {
        let mut controller = DynamicResolutionController::new(16.6, RenderScale::full());
        run(&mut controller, 16.6, 120);
        assert_eq!(controller.render_scale(), RenderScale::full());
    }

    #[test]
    fn retargeting_clamps_the_current_scale_under_the_new_ceiling() {
        let mut controller = DynamicResolutionController::new(16.6, RenderScale::full());
        controller.retarget(16.6, RenderScale::new(0.6));
        assert_eq!(controller.render_scale().get(), 0.6);
    }
}
