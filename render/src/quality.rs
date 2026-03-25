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

    #[must_use]
    pub const fn gi_enabled(self) -> bool {
        !matches!(self, Self::Low)
    }

    #[must_use]
    pub const fn reflections_enabled(self) -> bool {
        !matches!(self, Self::Low)
    }

    #[must_use]
    pub const fn clouds_enabled(self) -> bool {
        !matches!(self, Self::Low)
    }

    #[must_use]
    pub const fn half_res_effects(self) -> bool {
        matches!(self, Self::Medium | Self::High | Self::Ultra)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicResolutionController {
    target_frame_ms: f32,
    current: RenderScale,
    ema_frame_ms: f32,
    preset: QualityPreset,
}

impl DynamicResolutionController {
    #[must_use]
    pub fn new(target_frame_ms: f32) -> Self {
        Self::with_preset(target_frame_ms, QualityPreset::Ultra)
    }

    #[must_use]
    pub fn with_preset(target_frame_ms: f32, preset: QualityPreset) -> Self {
        Self {
            target_frame_ms,
            current: preset.default_render_scale(),
            ema_frame_ms: target_frame_ms,
            preset,
        }
    }

    #[must_use]
    pub fn render_scale(self) -> RenderScale {
        self.current
    }

    #[must_use]
    pub fn preset(self) -> QualityPreset {
        self.preset
    }

    pub fn set_preset(&mut self, preset: QualityPreset) {
        self.preset = preset;
        self.current = preset.default_render_scale();
        self.ema_frame_ms = self.target_frame_ms;
    }

    pub fn update_from_frame_time(&mut self, frame_ms: f32) {
        self.ema_frame_ms = self.ema_frame_ms * 0.8 + frame_ms * 0.2;
        let error = self.ema_frame_ms - self.target_frame_ms;
        let next = if error > 0.5 {
            self.current.get() - 0.05
        } else if error < -1.0 {
            self.current.get() + 0.05
        } else {
            self.current.get()
        };
        self.current = RenderScale::clamp(next);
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
        assert!(QualityPreset::Ultra.gi_enabled());
        assert!(!QualityPreset::Low.gi_enabled());
    }

    #[test]
    fn dynamic_resolution_reacts_to_budget_pressure() {
        let mut controller = DynamicResolutionController::with_preset(16.6, QualityPreset::Ultra);
        controller.update_from_frame_time(25.0);
        assert!(controller.render_scale().get() < RenderScale::MAX);
    }
}
