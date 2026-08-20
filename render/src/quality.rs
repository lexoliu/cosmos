use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as DeError};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderScale(f32);

impl RenderScale {
    pub const MIN: f32 = 0.5;
    pub const MAX: f32 = 1.0;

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

    #[must_use]
    pub const fn full() -> Self {
        Self(Self::MAX)
    }

    #[must_use]
    pub fn clamp(value: f32) -> Self {
        Self(value.clamp(Self::MIN, Self::MAX))
    }

    #[must_use]
    pub fn get(self) -> f32 {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityPreset {
    Low,
    Medium,
    High,
    Ultra,
}

impl QualityPreset {
    #[must_use]
    pub const fn default_render_scale(self) -> RenderScale {
        match self {
            Self::Low => RenderScale(0.5),
            Self::Medium => RenderScale(0.67),
            Self::High | Self::Ultra => RenderScale(1.0),
        }
    }
}

/// Scales the internal render resolution to hold a frame-time budget.
///
/// This has existed and been unit-tested since the phase-5 work and was wired
/// to nothing: the runtime set the internal resolution from a static setting,
/// so a machine that could not hold the target simply ran slow. Spec 05 lists
/// DRS settling under load as an acceptance criterion.
///
/// The player's configured render scale is the *ceiling*, not a fixed value —
/// the controller only ever gives back resolution it has taken away.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicResolutionController {
    target_frame_ms: f32,
    ceiling: RenderScale,
    current: RenderScale,
    ema_frame_ms: f32,
}

impl DynamicResolutionController {
    /// How much of the scale one frame may move, so the resolution drifts
    /// rather than visibly stepping.
    const ADJUST_STEP: f32 = 0.02;
    /// Weight of the newest frame in the smoothed frame time. A single long
    /// frame — a chunk upload, a window drag — must not drop the resolution.
    const SMOOTHING: f32 = 0.1;
    /// Dead band around the target, in milliseconds, so the controller settles
    /// instead of oscillating around the budget.
    const SLOWER_THAN_TARGET_MS: f32 = 0.5;
    const FASTER_THAN_TARGET_MS: f32 = 1.5;

    #[must_use]
    pub fn new(target_frame_ms: f32, ceiling: RenderScale) -> Self {
        assert!(
            target_frame_ms > 0.0 && target_frame_ms.is_finite(),
            "target frame time must be positive, got {target_frame_ms}"
        );
        Self {
            target_frame_ms,
            ceiling,
            current: ceiling,
            ema_frame_ms: target_frame_ms,
        }
    }

    #[must_use]
    pub fn render_scale(self) -> RenderScale {
        self.current
    }

    #[must_use]
    pub fn smoothed_frame_ms(self) -> f32 {
        self.ema_frame_ms
    }

    /// Re-aim at a new budget and ceiling, keeping the current resolution if it
    /// still fits under the ceiling.
    pub fn retarget(&mut self, target_frame_ms: f32, ceiling: RenderScale) {
        assert!(
            target_frame_ms > 0.0 && target_frame_ms.is_finite(),
            "target frame time must be positive, got {target_frame_ms}"
        );
        self.target_frame_ms = target_frame_ms;
        self.ceiling = ceiling;
        self.current = RenderScale::clamp(self.current.get().min(ceiling.get()));
    }

    pub fn update_from_frame_time(&mut self, frame_ms: f32) {
        assert!(
            frame_ms >= 0.0 && frame_ms.is_finite(),
            "frame time must be finite, got {frame_ms}"
        );
        self.ema_frame_ms =
            self.ema_frame_ms * (1.0 - Self::SMOOTHING) + frame_ms * Self::SMOOTHING;
        let error = self.ema_frame_ms - self.target_frame_ms;
        let next = if error > Self::SLOWER_THAN_TARGET_MS {
            self.current.get() - Self::ADJUST_STEP
        } else if error < -Self::FASTER_THAN_TARGET_MS {
            self.current.get() + Self::ADJUST_STEP
        } else {
            self.current.get()
        };
        self.current = RenderScale::clamp(next.min(self.ceiling.get()));
    }
}

#[cfg(test)]
mod tests {
    use super::{DynamicResolutionController, QualityPreset, RenderScale};

    #[test]
    fn preset_defaults_match_plan() {
        assert_eq!(QualityPreset::Low.default_render_scale().get(), 0.5);
        assert_eq!(QualityPreset::Medium.default_render_scale().get(), 0.67);
        assert_eq!(QualityPreset::High.default_render_scale().get(), 1.0);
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
        assert!(controller.render_scale().get() < RenderScale::MAX);
    }

    /// The point of the controller: it must actually reach the floor under
    /// sustained load rather than creeping.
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
        assert_eq!(controller.render_scale().get(), RenderScale::MAX);
    }

    #[test]
    fn retargeting_clamps_the_current_scale_under_the_new_ceiling() {
        let mut controller = DynamicResolutionController::new(16.6, RenderScale::full());
        controller.retarget(16.6, RenderScale::new(0.6));
        assert_eq!(controller.render_scale().get(), 0.6);
    }
}
