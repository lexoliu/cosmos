#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderScale(f32);

impl RenderScale {
    pub const MIN: f32 = 0.5;
    pub const MAX: f32 = 1.0;

    #[must_use]
    pub fn new(value: f32) -> Self {
        Self(value.clamp(Self::MIN, Self::MAX))
    }

    #[must_use]
    pub fn get(self) -> f32 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicResolutionController {
    target_frame_ms: f32,
    current: RenderScale,
}

impl DynamicResolutionController {
    #[must_use]
    pub fn new(target_frame_ms: f32) -> Self {
        Self {
            target_frame_ms,
            current: RenderScale::new(RenderScale::MAX),
        }
    }

    #[must_use]
    pub fn render_scale(self) -> RenderScale {
        self.current
    }

    pub fn update_from_frame_time(&mut self, frame_ms: f32) {
        let error = frame_ms - self.target_frame_ms;
        let next = if error > 0.5 {
            self.current.get() - 0.05
        } else if error < -1.0 {
            self.current.get() + 0.05
        } else {
            self.current.get()
        };
        self.current = RenderScale::new(next);
    }
}
